import { Browser } from '@capacitor/browser';
import { Capacitor } from '@capacitor/core';
import './style.css';
document.querySelector('#app').innerHTML = `<main><div class="eyebrow">VAIDH / EVIDENCE WORKSPACE</div><h1>Legal research,<br>with the source.</h1><p>A local companion for the Python VAIDH assessment. Open the running local workspace on a trusted computer. No client documents are stored or uploaded by this shell.</p><label for="url">Local workspace address</label><input id="url" type="url" value="http://127.0.0.1:8501" placeholder="http://192.168.1.10:8501"><button id="launch">Open workspace</button><p id="notice" role="status"></p><footer>On Android, launch Python on your trusted LAN computer and enter its LAN address. Do not expose this demo to the public Internet. Local backend is required.</footer></main>`;
const privateHost = h => h==='localhost'||h==='127.0.0.1'|| /^10\.\d+\.\d+\.\d+$/.test(h)||/^192\.168\.\d+\.\d+$/.test(h)||/^172\.(1[6-9]|2\d|3[01])\.\d+\.\d+$/.test(h);
document.querySelector('#launch').addEventListener('click', async()=>{
 const notice=document.querySelector('#notice');
 try{
  const url=new URL(document.querySelector('#url').value.trim());
  if(!['http:','https:'].includes(url.protocol)||!privateHost(url.hostname)||url.username||url.password)throw new Error('Enter a local/private-network HTTP(S) address.');
  notice.textContent='Opening your local workspace…';
  if(Capacitor.isNativePlatform())await Browser.open({url:url.href});else window.location.assign(url.href);
 }catch(e){notice.textContent=e.message}
});
