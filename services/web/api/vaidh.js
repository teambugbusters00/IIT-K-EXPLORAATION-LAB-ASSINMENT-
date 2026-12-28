import {adaptiveRoute} from "../lib/adaptive.js";
import {authBase,verifiedMatter} from "../lib/identity.js";
import {normalizeEmail,strongPassword} from "../lib/policy.js";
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
 if(["search","answer","graph","rerank-word","rerank-char"].includes(action)&&typeof b.query==="string"&&b.query.trim()&&b.query.length<=2000&&["sparse","dense","hybrid","adaptive"].includes(b.method)&&Number.isInteger(b.k)&&b.k>=1&&b.k<=20){const selected=b.method==="adaptive"?adaptiveRoute(b.query,action):null;return {path:selected?.path||"/v1/"+({"rerank-word":"rerank/word_only","rerank-char":"rerank/word_char"}[action]||action),retrieval:true,body:{query:b.query,method:selected?.method||b.method,k:b.k,filters:filters(b)},adaptive:selected}}
 throw Error("Invalid action");
}
export default async function handler(req,res){return handle(req,res,verifiedMatter)}
export async function handle(req,res,verify){
 res.setHeader("Cache-Control","no-store, private");res.setHeader("X-Content-Type-Options","nosniff");
 const send=(status,payload)=>{res.statusCode=status;res.setHeader("Content-Type","application/json");res.end(JSON.stringify(payload))};
 if(req.method!=="POST")return send(405,{error:"POST required"});

 if(req.headers["sec-fetch-site"]&&req.headers["sec-fetch-site"]!=="same-origin")return send(403,{error:"Request origin denied"});
 if(req.headers.origin){try{if(new URL(req.headers.origin).host!==req.headers.host)return send(403,{error:"Request origin denied"})}catch{return send(403,{error:"Request origin denied"})}}
 let b;try{b=typeof req.body==="string"?JSON.parse(req.body):req.body;if(!b||typeof b!=="object"||JSON.stringify(b).length>10000)throw Error()}catch{return send(400,{error:"Invalid request"})}
 if(b.action==="auth-config"){try{return send(200,{authUrl:authBase()})}catch{return send(503,{error:"Authentication unavailable"})}}
 if(b.action==="register"){
 const email=normalizeEmail(b.email);
 if(!email||!strongPassword(b.password,email)||b.password!==b.confirm)return send(400,{error:"Use a valid email and matching 14–128 character strong passwords."});
 try{
 const origin=req.headers.origin;if(!origin)return send(403,{error:"Request origin denied"});
 const upstream=await fetch(authBase()+"/sign-up/email",{method:"POST",headers:{"Content-Type":"application/json","Origin":origin},body:JSON.stringify({email,password:b.password,name:email.split("@")[0]}),redirect:"error",signal:AbortSignal.timeout(15000)});
 if(!upstream.ok){const payload=await upstream.json().catch(()=>({}));const code=typeof payload.code==="string"?payload.code:"";const messages={USER_ALREADY_EXISTS:"An account already exists. Select Sign in or Verify email.",USER_ALREADY_EXISTS_USE_ANOTHER_EMAIL:"An account already exists. Select Sign in or Verify email.",INVALID_EMAIL:"Enter a valid email address.",PASSWORD_TOO_SHORT:"Password does not meet the secure password requirement.",PASSWORD_TOO_LONG:"Password exceeds the maximum length.",EMAIL_PASSWORD_DISABLED:"Email registration is disabled in the authentication provider.",TOO_MANY_REQUESTS:"Too many attempts. Please wait before trying again.",INVALID_ORIGIN:"Registration origin is not authorized."};return send(upstream.status===429?429:upstream.status>=500?503:400,{error:messages[code]||(upstream.status>=500?"Email registration service is temporarily unavailable.":"Registration rejected. Check the email and password, or verify an existing account.")})}
 return send(200,{verificationRequired:true});
 }catch{return send(503,{error:"Registration service unavailable. Retry later."})}
 }
 let m;try{m=await verify(req.headers.authorization)}catch{return send(401,{error:"Sign in with a verified email"})}
 if(!m)return send(403,{error:"Email is not verified or no matter has been authorized for this account."});
 const s={m};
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
 const payload=await response.json();if(r.adaptive)return send(200,{...payload,adaptive:{requested:"adaptive",...r.adaptive,graph_added:typeof payload.graph_added==="number"?payload.graph_added:null}});return send(200,payload);
 }catch{return send(503,{error:"Service unavailable. Retry later; no substitute data is shown."})}
}
