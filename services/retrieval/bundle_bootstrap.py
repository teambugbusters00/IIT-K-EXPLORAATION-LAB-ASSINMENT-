"""Explicit offline seed and authenticated, encrypted Neon restore of public-only index files."""
import argparse
import base64
import hashlib
import json
import os
import shutil
import tempfile
import uuid
import urllib.request
import urllib.parse
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

FILES=('index.sqlite','embeddings.npy','manifest.json')
LIMITS={'index.sqlite':64*1024*1024,'embeddings.npy':16*1024*1024,'manifest.json':65536}
CHUNK=1024*1024
MODEL_HASHES={'tokenizer.json':'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
              'model.onnx':'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21'}

DDL_FILES='''CREATE TABLE IF NOT EXISTS vaidh_retrieval_blobs.files_v2(
 name TEXT NOT NULL,generation TEXT NOT NULL,size_bytes BIGINT NOT NULL,sha256 TEXT NOT NULL,nchunks INT NOT NULL,
 PRIMARY KEY(name,generation))'''
DDL_CHUNKS='''CREATE TABLE IF NOT EXISTS vaidh_retrieval_blobs.chunks_v2(
 name TEXT NOT NULL,generation TEXT NOT NULL,seq INT NOT NULL,nonce BYTEA NOT NULL,ciphertext BYTEA NOT NULL,
 PRIMARY KEY(name,generation,seq),FOREIGN KEY(name,generation) REFERENCES vaidh_retrieval_blobs.files_v2(name,generation) ON DELETE CASCADE)'''
DDL_ACTIVE='''CREATE TABLE IF NOT EXISTS vaidh_retrieval_blobs.active_v2(
 id INT PRIMARY KEY CHECK(id=1),generation TEXT NOT NULL)'''

def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
    return h.hexdigest()

def get_key():
    try: key=base64.b64decode(os.environ['VAIDH_RETRIEVAL_BLOB_KEY'],validate=True)
    except Exception:raise RuntimeError('Missing or invalid base64 retrieval blob key') from None
    if len(key)!=32:raise RuntimeError('Retrieval blob key must decode to 32 bytes')
    return key

def connect():
    import psycopg
    from psycopg.conninfo import conninfo_to_dict
    try:
        d=conninfo_to_dict(os.environ['DATABASE_URL'])
        if not d.get('host') or ',' in d['host']:raise ValueError('Single TLS hostname required')
        d.update(sslmode='verify-full',sslrootcert='system',connect_timeout=15)
        return psycopg.connect(**d)
    except Exception:
        raise RuntimeError('Neon connection failed (verified TLS required)') from None

def aad(generation,name,seq,size,digest):
    return f'vaidh-retrieval/v1|{generation}|{name}|{seq}|{size}|{digest}'.encode('ascii')

def validate_bundle(bundle):
    bundle=Path(bundle)
    for name in FILES:
        p=bundle/name
        if not p.is_file() or p.is_symlink() or not 0<p.stat().st_size<=LIMITS[name]:
            raise ValueError('Missing, unsafe or oversized bundle file: '+name)
    manifest=json.loads((bundle/'manifest.json').read_text())
    if manifest.get('format')!=1 or manifest.get('scope')!='public_legal_only':
        raise ValueError('Not a public legal index bundle')
    cov=manifest.get('coverage',{})
    if cov.get('records')!=244 or cov.get('passages')!=6452 or cov.get('words')!=1000000:
        raise ValueError('Unexpected real corpus coverage')
    if manifest.get('model_hashes')!=MODEL_HASHES:raise ValueError('Model checksum mismatch')
    for name in FILES[:2]:
        if digest_file(bundle/name)!=manifest['bundle_hashes'][name]:raise ValueError('Bundle checksum mismatch: '+name)
    return manifest

def encrypt_chunks(path,generation,name,key):
    size=path.stat().st_size; digest=digest_file(path); aes=AESGCM(key)
    with path.open('rb') as f:
        seq=0
        while plain:=f.read(CHUNK):
            nonce=os.urandom(12)
            yield seq,nonce,aes.encrypt(nonce,plain,aad(generation,name,seq,size,digest))
            seq+=1

def decrypt_chunks(path,generation,name,size,digest,rows,key):
    if name not in FILES or not 0<size<=LIMITS[name]:raise ValueError('Invalid file metadata')
    aes=AESGCM(key); h=hashlib.sha256(); received=0; expected=0
    with path.open('xb') as f:
        os.chmod(path,0o600)
        for seq,nonce,cipher in rows:
            if seq!=expected or len(nonce)!=12 or len(cipher)>CHUNK+16:raise ValueError('Invalid chunk sequence')
            plain=aes.decrypt(bytes(nonce),bytes(cipher),aad(generation,name,seq,size,digest))
            if len(plain)!=min(CHUNK,size-received):raise ValueError('Invalid chunk size')
            received+=len(plain);h.update(plain);f.write(plain);expected+=1
        if received!=size or h.hexdigest()!=digest:raise ValueError('File checksum or length mismatch')
    return expected

def seed(bundle):
    bundle=Path(bundle);validate_bundle(bundle)
    key=get_key(); generation=uuid.uuid4().hex
    # Generation-staged writes; pointer switch is atomic and previous generation stays readable.
    with connect() as conn,conn.cursor() as cur:
        cur.execute('CREATE SCHEMA IF NOT EXISTS vaidh_retrieval_blobs')
        cur.execute(DDL_FILES)
        cur.execute(DDL_CHUNKS)
        cur.execute(DDL_ACTIVE)
        for name in FILES:
            path=bundle/name;size=path.stat().st_size;digest=digest_file(path);nchunks=(size+CHUNK-1)//CHUNK
            cur.execute('INSERT INTO vaidh_retrieval_blobs.files_v2 VALUES (%s,%s,%s,%s,%s)',(name,generation,size,digest,nchunks))
            for seq,nonce,cipher in encrypt_chunks(path,generation,name,key):
                cur.execute('INSERT INTO vaidh_retrieval_blobs.chunks_v2 VALUES(%s,%s,%s,%s,%s)',(name,generation,seq,nonce,cipher))
        cur.execute('INSERT INTO vaidh_retrieval_blobs.active_v2 VALUES (1,%s) ON CONFLICT(id) DO UPDATE SET generation=EXCLUDED.generation',(generation,))
    print('Seeded encrypted public legal bundle. Generation:',generation)

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError('Neon SQL redirect blocked')

def http_sql(query,params):
    dsn=os.environ.get('DATABASE_URL',''); parsed=urllib.parse.urlsplit(dsn)
    if parsed.scheme not in ('postgres','postgresql') or not parsed.hostname or not parsed.hostname.endswith('.neon.tech'):
        raise RuntimeError('Expected verified Neon HTTPS hostname')
    req=urllib.request.Request('https://'+parsed.hostname+'/sql',
        data=json.dumps({'query':query,'params':params}).encode(),
        headers={'Content-Type':'application/json','Neon-Connection-String':dsn},method='POST')
    try:
        with urllib.request.build_opener(_NoRedirect).open(req,timeout=90) as res:
            raw=res.read(5*CHUNK+1)
        if len(raw)>5*CHUNK:raise ValueError('Oversized Neon response')
        result=json.loads(raw)
        if 'rows' not in result:raise ValueError('Unexpected Neon response')
        return result['rows']
    except Exception:
        raise RuntimeError('Neon HTTPS SQL request failed') from None

def http_rows(name,generation,nchunks):
    for seq in range(nchunks):
        rows=http_sql("SELECT seq,encode(nonce,'base64') AS nonce,encode(ciphertext,'base64') AS ciphertext FROM vaidh_retrieval_blobs.chunks_v2 WHERE name=$1 AND generation=$2 AND seq=$3",[name,generation,seq])
        if len(rows)!=1:raise ValueError('Missing encrypted chunk')
        row=rows[0]
        yield int(row['seq']),base64.b64decode(''.join(row['nonce'].split()),validate=True),base64.b64decode(''.join(row['ciphertext'].split()),validate=True)

def restore_http(target,key):
    raw=http_sql('SELECT name,f.generation,size_bytes,sha256,nchunks FROM vaidh_retrieval_blobs.files_v2 f JOIN vaidh_retrieval_blobs.active_v2 a ON f.generation=a.generation WHERE a.id=1 ORDER BY name',[])
    rows=[(r['name'],r['generation'],int(r['size_bytes']),r['sha256'],int(r['nchunks'])) for r in raw]
    if {r[0] for r in rows}!=set(FILES) or len(rows)!=len(FILES) or len({r[1] for r in rows})!=1:
        raise ValueError('Unexpected files or inconsistent generation')
    for name,generation,size,digest,nchunks in rows:
        if not 0<size<=LIMITS[name] or nchunks!=(size+CHUNK-1)//CHUNK or len(digest)!=64:
            raise ValueError('Malformed bundle metadata')
        n=decrypt_chunks(target/name,generation,name,size,digest,http_rows(name,generation,nchunks),key)
        if n!=nchunks:raise ValueError('Wrong chunk count')

def restore():
    key=get_key()
    target=Path(tempfile.mkdtemp(prefix='vaidh-retrieval-'))
    os.chmod(target,0o700)
    try:
        transport=os.environ.get('VAIDH_RETRIEVAL_DB_TRANSPORT',os.environ.get('VAIDH_NEON_TRANSPORT','tcp'))
        if transport=='http':
            restore_http(target,key)
            validate_bundle(target)
            return target
        if transport!='tcp':
            raise ValueError('Unknown retrieval database transport')
        with connect() as conn:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            rows=conn.execute('SELECT name,f.generation,size_bytes,sha256,nchunks FROM vaidh_retrieval_blobs.files_v2 f JOIN vaidh_retrieval_blobs.active_v2 a ON f.generation=a.generation WHERE a.id=1 ORDER BY name').fetchall()
            if {r[0] for r in rows}!=set(FILES) or len(rows)!=len(FILES) or len({r[1] for r in rows})!=1:
                raise ValueError('Unexpected files or inconsistent generation')
            for name,generation,size,digest,nchunks in rows:
                if not 0<size<=LIMITS[name] or nchunks!=(size+CHUNK-1)//CHUNK or len(digest)!=64:
                    raise ValueError('Malformed bundle metadata')
                with conn.cursor(name='vaidh_stream_'+name.split('.')[0]) as stream:
                    stream.execute('SELECT seq,nonce,ciphertext FROM vaidh_retrieval_blobs.chunks_v2 WHERE name=%s AND generation=%s ORDER BY seq',(name,generation))
                    stream.itersize=1
                    n=decrypt_chunks(target/name,generation,name,size,digest,stream,key)
                    if n!=nchunks:raise ValueError('Wrong chunk count')
        validate_bundle(target)
        return target
    except BaseException:
        shutil.rmtree(target,ignore_errors=True)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['seed']);p.add_argument('--bundle',required=True)
    p.add_argument('--confirm-public-only',action='store_true')
    args=p.parse_args()
    if not args.confirm_public_only:p.error('--confirm-public-only is required after reviewing bundle')
    seed(args.bundle)
