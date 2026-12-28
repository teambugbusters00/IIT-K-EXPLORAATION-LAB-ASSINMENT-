// Explicit encrypted seed through Neon's HTTPS SQL endpoint; no private matters.
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import process from 'node:process';
const CHUNK=1024*1024;
const FILES=['index.sqlite','embeddings.npy','manifest.json'];
const LIMITS={'index.sqlite':64*CHUNK,'embeddings.npy':16*CHUNK,'manifest.json':65536};
const modelHashes={'tokenizer.json':'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037','model.onnx':'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'};
const args=process.argv.slice(2);
if(args.length!==3||args[0]!=='--bundle'||args[2]!=='--confirm-public-only')throw Error('Usage: node seed_http.mjs --bundle PATH --confirm-public-only');
const root=args[1];
if(!process.env.DATABASE_URL||!process.env.VAIDH_RETRIEVAL_BLOB_KEY)throw Error('Database URL and blob key required');
const dsn=new URL(process.env.DATABASE_URL);
if(!['postgres:','postgresql:'].includes(dsn.protocol)||!dsn.hostname.endsWith('.neon.tech')||dsn.port&&dsn.port!=='5432')throw Error('Expected a verified Neon hostname');
const key=Buffer.from(process.env.VAIDH_RETRIEVAL_BLOB_KEY,'base64');
if(key.length!==32||key.toString('base64')!==process.env.VAIDH_RETRIEVAL_BLOB_KEY)throw Error('Invalid AES key');
async function sql(query,params=[]){
  const response=await fetch('https://'+dsn.hostname+'/sql',{method:'POST',headers:{'Content-Type':'application/json','Neon-Connection-String':process.env.DATABASE_URL},body:JSON.stringify({query,params}),signal:AbortSignal.timeout(90000)});
  if(!response.ok)throw Error('Neon HTTPS SQL failed: HTTP '+response.status);
  const result=await response.json();
  if(result.message)throw Error('Neon SQL failed');
  return result;
}
async function hashFile(filename){
 const hash=crypto.createHash('sha256');
 for await(const data of fs.createReadStream(filename,{highWaterMark:CHUNK}))hash.update(data);
 return hash.digest('hex');
}
const meta={};
for(const name of FILES){
 const f=path.join(root,name),st=await fsp.lstat(f);
 if(!st.isFile()||st.isSymbolicLink()||st.size<=0||st.size>LIMITS[name])throw Error('Invalid bundle file: '+name);
 meta[name]={size:st.size,sha:await hashFile(f),nchunks:Math.ceil(st.size/CHUNK)};
}
const manifest=JSON.parse(await fsp.readFile(path.join(root,'manifest.json'),'utf8'));
if(manifest.scope!=='public_legal_only'||manifest.format!==1||manifest.coverage.records!==244||manifest.coverage.passages!==6452||manifest.coverage.words!==1000000)throw Error('Wrong public legal bundle coverage');
for(const name of FILES.slice(0,2))if(manifest.bundle_hashes[name]!==meta[name].sha)throw Error('Bundle hash mismatch');
for(const name of Object.keys(modelHashes))if(manifest.model_hashes[name]!==modelHashes[name])throw Error('Model hash mismatch');
const generation=crypto.randomUUID().replaceAll('-','');
await sql('CREATE SCHEMA IF NOT EXISTS vaidh_retrieval_blobs');
await sql('CREATE TABLE IF NOT EXISTS vaidh_retrieval_blobs.files_v2(name TEXT NOT NULL,generation TEXT NOT NULL,size_bytes BIGINT NOT NULL,sha256 TEXT NOT NULL,nchunks INT NOT NULL,PRIMARY KEY(name,generation))');
await sql('CREATE TABLE IF NOT EXISTS vaidh_retrieval_blobs.chunks_v2(name TEXT NOT NULL,generation TEXT NOT NULL,seq INT NOT NULL,nonce BYTEA NOT NULL,ciphertext BYTEA NOT NULL,PRIMARY KEY(name,generation,seq),FOREIGN KEY(name,generation) REFERENCES vaidh_retrieval_blobs.files_v2(name,generation) ON DELETE CASCADE)');
await sql('CREATE TABLE IF NOT EXISTS vaidh_retrieval_blobs.active_v2(id INT PRIMARY KEY CHECK(id=1),generation TEXT NOT NULL)');
for(const name of FILES){
 const {size,sha,nchunks}=meta[name];
 await sql('INSERT INTO vaidh_retrieval_blobs.files_v2 VALUES ($1,$2,$3,$4,$5)',[name,generation,size,sha,nchunks]);
 let seq=0,seenBytes=0,hash=crypto.createHash('sha256');
 for await(const plain of fs.createReadStream(path.join(root,name),{highWaterMark:CHUNK})){
  const nonce=crypto.randomBytes(12);
  const cipher=crypto.createCipheriv('aes-256-gcm',key,nonce);
  cipher.setAAD(Buffer.from('vaidh-retrieval/v1|'+generation+'|'+name+'|'+seq+'|'+size+'|'+sha,'ascii'));
  const data=Buffer.concat([cipher.update(plain),cipher.final(),cipher.getAuthTag()]);
  await sql('INSERT INTO vaidh_retrieval_blobs.chunks_v2 VALUES($1,$2,$3,$4::bytea,$5::bytea)',[name,generation,seq,'\\x'+nonce.toString('hex'),'\\x'+data.toString('hex')]);
  seq++;seenBytes+=plain.length;hash.update(plain);
 }
 if(seq!==nchunks||seenBytes!==size||hash.digest('hex')!==sha)throw Error('Bundle changed during seed; inactive generation not activated');
}
// Atomic activation only after all rows have been written and verified.
const check=await sql('SELECT count(*)::int AS n FROM vaidh_retrieval_blobs.chunks_v2 WHERE generation=$1',[generation]);
const count=Number(check.rows?.[0]?.n);
if(count!==Object.values(meta).reduce((n,m)=>n+m.nchunks,0))throw Error('Incomplete staged generation');
await sql('INSERT INTO vaidh_retrieval_blobs.active_v2 VALUES(1,$1) ON CONFLICT(id) DO UPDATE SET generation=EXCLUDED.generation',[generation]);
console.log('Encrypted public bundle activated:',generation,'chunks:',count);
