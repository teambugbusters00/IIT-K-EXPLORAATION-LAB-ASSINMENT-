import {normalizeEmail,strongPassword,accountOps} from "../lib/account.js";
import {createHash,createHmac,timingSafeEqual} from "node:crypto";
const digest=x=>createHash("sha256").update(x).digest("hex");
const equal=(a,b)=>typeof a==="string"&&typeof b==="string"&&a.length===b.length&&timingSafeEqual(Buffer.from(a),Buffer.from(b));
const sign=x=>createHmac("sha256",process.env.VAIDH_SESSION_SECRET).update(x).digest("base64url");
const configured=()=>/^[a-f0-9]{64}$/.test(process.env.VAIDH_ACCESS_A_HASH||"")&&/^[a-f0-9]{64}$/.test(process.env.VAIDH_ACCESS_B_HASH||"")&&(process.env.VAIDH_SESSION_SECRET||"").length>=32&&process.env.VAIDH_ACCESS_A_HASH!==process.env.VAIDH_ACCESS_B_HASH;
function session(req){try{const raw=(req.headers.cookie||"").match(/(?:^|; )vaidh_session=([^;]+)/)?.[1];const [payload,sig]=raw.split(".");if(!equal(sig,sign(payload)))return null;const s=JSON.parse(Buffer.from(payload,"base64url").toString());return ["matter-a","matter-b"].includes(s.m)&&s.exp>Date.now()?s:null}catch{return null}}
function cookie(res,value,max){res.setHeader("Set-Cookie",`vaidh_session=${value}; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age=${max}`)}
function endpoint(base){const u=new URL(base);if(u.protocol!=="https:"||!u.hostname.endsWith(".onrender.com")||u.pathname!=="/"||u.search||u.hash||u.username||u.password)throw Error("Invalid service");return u.origin}
function filters(b){const f={};for(const k of ["court","document_type","decision_date_from","decision_date_to"]){const v=b.filters?.[k];if(v===undefined||v==="")continue;if(typeof v!=="string"||v.length>160||(k.startsWith("decision_date")&&!/^\d{4}-\d{2}-\d{2}$/.test(v)))throw Error("Invalid filter");f[k]=v}return f}
const id=x=>typeof x==="string"&&/^[A-Za-z0-9._@-]{1,160}$/.test(x)&&x!=="."&&x!=="..";
export function route(action,m,b){
 const pre="/v1/"+m, version=b.version===undefined?"":b.version;
 if(version&&(!id(version)||version.includes("@")))throw Error("Invalid version");
 const v=version?"?version="+encodeURIComponent(version):"";
 if(["documents","reviews","duplicates","diagnostics"].includes(action))return {path:pre+"/"+action};
 if(["document","page","pdf"].includes(action)&&id(b.id))return {path:pre+"/documents/"+encodeURIComponent(b.id)+(action==="document"?"":"/"+action)+v,binary:action==="page"||action==="pdf"};
 if(action==="compare"&&(!version||["v1","v2"].includes(version)))return {path:pre+"/compare",body:{version:version||"v1"}};
 if(action==="claim"&&typeof b.claim==="string"&&b.claim.length>0&&b.claim.length<=2000&&id(b.id))return {path:pre+"/claims/check",body:{claim:b.claim,source:{doc_id:b.id,...(version?{version_id:version}:{})}}};
 if(action==="ack"&&id(b.id))return {path:pre+"/reviews/"+encodeURIComponent(b.id)+"/ack",body:{}};
 if(action==="minutes"&&m==="matter-a")return {path:pre+"/meeting-minutes",body:{}};
 if(action==="coverage")return {path:"/v1/coverage",retrieval:true};
 if(action==="source"&&id(b.id))return {path:"/v1/source/"+encodeURIComponent(b.id),retrieval:true};
 if(["search","answer","graph","rerank-word","rerank-char"].includes(action)&&typeof b.query==="string"&&b.query.trim()&&b.query.length<=2000&&["sparse","dense","hybrid"].includes(b.method)&&Number.isInteger(b.k)&&b.k>=1&&b.k<=20)return {path:"/v1/"+({"rerank-word":"rerank/word_only","rerank-char":"rerank/word_char"}[action]||action),retrieval:true,body:{query:b.query,method:b.method,k:b.k,filters:filters(b)}};
 throw Error("Invalid action");
}
export default async function handler(req,res){return handle(req,res,accountOps())}
export async function handle(req,res,accounts){
 res.setHeader("Cache-Control","no-store, private");res.setHeader("X-Content-Type-Options","nosniff");
 const send=(status,payload)=>{res.statusCode=status;res.setHeader("Content-Type","application/json");res.end(JSON.stringify(payload))};
 if(req.method!=="POST")return send(405,{error:"POST required"});
 if(!configured())return send(503,{error:"Workspace access is not configured"});
 if(req.headers["sec-fetch-site"]&&req.headers["sec-fetch-site"]!=="same-origin")return send(403,{error:"Request origin denied"});
 if(req.headers.origin){try{if(new URL(req.headers.origin).host!==req.headers.host)return send(403,{error:"Request origin denied"})}catch{return send(403,{error:"Request origin denied"})}}
 let b;try{b=typeof req.body==="string"?JSON.parse(req.body):req.body;if(!b||typeof b!=="object"||JSON.stringify(b).length>10000)throw Error()}catch{return send(400,{error:"Invalid request"})}
 if(["login","register"].includes(b.action)){
  if(!process.env.VAIDH_AUTH_DATABASE_URL)return send(503,{error:"Account authentication is not configured"});
  const email=normalizeEmail(b.email);
  if(!email||typeof b.password!=="string"||b.password.length>128||b.password.length<1)return send(400,{error:"Enter a valid email and password"});
  try{
   const client=String(req.headers["x-vercel-forwarded-for"]||"unknown").slice(0,128);
   if(!await accounts.limit("ip:"+client,50)||!await accounts.limit("email:"+email,10))return send(429,{error:"Too many attempts. Try again in ten minutes."});
   let m;
   if(b.action==="register"){
    if(!strongPassword(b.password,email))return send(400,{error:"Password must be 14–128 characters with upper/lowercase, number and special character; avoid common patterns and your email name."});
    if(b.password!==b.confirm)return send(400,{error:"Passwords do not match"});
    if(typeof b.code!=="string"||b.code.length<24||b.code.length>512)return send(401,{error:"Registration unavailable or invalid invitation"});
    const hashed=digest(b.code),a=equal(hashed,process.env.VAIDH_ACCESS_A_HASH),c=equal(hashed,process.env.VAIDH_ACCESS_B_HASH);
    if(!a&&!c)return send(401,{error:"Registration unavailable or invalid invitation"});
    m=await accounts.register(email,b.password,a?"matter-a":"matter-b");
    if(!m)return send(409,{error:"Registration unavailable or already enrolled"});
   }else{m=await accounts.login(email,b.password);if(!m)return send(401,{error:"Email or password incorrect"})}
   const p=Buffer.from(JSON.stringify({m,exp:Date.now()+8*3600*1000})).toString("base64url");cookie(res,p+"."+sign(p),28800);return send(200,{matter:m});
  }catch{return send(503,{error:"Account service unavailable. Retry later."})}
 }
 if(b.action==="logout"){cookie(res,"",0);return send(200,{ok:true})}
 const s=session(req);if(!s)return send(401,{error:"Sign in required"});
 if(b.action==="session")return send(200,{matter:s.m});
 let r;try{r=route(b.action,s.m,b)}catch{return send(400,{error:"Action unavailable for this workspace"})}
 try{
 const base=r.retrieval?process.env.VAIDH_RETRIEVAL_URL:(process.env.VAIDH_CORE_URL||"https://vaidh-core-vijay.onrender.com");
 const key=r.retrieval?process.env.VAIDH_RETRIEVAL_KEY:process.env[s.m==="matter-a"?"VAIDH_CORE_TOKEN_A":"VAIDH_CORE_TOKEN_B"];
 if(!key||key.length<24)throw Error();
 const headers={Authorization:"Bearer "+key};if(r.body)headers["Content-Type"]="application/json";
 const response=await fetch(endpoint(base)+r.path,{method:r.body?"POST":"GET",headers,body:r.body?JSON.stringify(r.body):undefined,redirect:"error",signal:AbortSignal.timeout(55000)});
 if(!response.ok)return send(response.status>=500?503:response.status,{error:response.status>=500?"Upstream unavailable":"Source or operation unavailable for this workspace"});
 if(r.binary){const mime=response.headers.get("content-type")?.split(";")[0];if(!["image/png","application/pdf"].includes(mime))throw Error();res.setHeader("Content-Type",mime);res.end(Buffer.from(await response.arrayBuffer()));return}
 return send(200,await response.json());
 }catch{return send(503,{error:"Service unavailable. Retry later; no substitute data is shown."})}
}
