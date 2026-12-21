/* PyScript runs the Python interpreter. Standard Worker messages carry JSON.
 * Avoid synchronous proxy calls, which can fail across hosting/browser contexts.
 */
export function withTimeout(promise,milliseconds,message) {
 let timer;
 return Promise.race([promise,new Promise((_,reject)=>{
  timer=setTimeout(()=>reject(new Error(message)),milliseconds);
 })]).finally(()=>clearTimeout(timer));
}

export function createMessageClient(worker,{requestTimeoutMs=120000}={}) {
 let serial=0,closed=false;
 const pending=new Map();
 const receive=event=>{
  let message;
  try {message=JSON.parse(event.data);}catch{return;}
  if(message?.channel!=='esl-v3')return;
  const task=pending.get(message.id);
  if(!task)return;
  pending.delete(message.id);clearTimeout(task.timer);task.resolve(message.payload);
 };
 worker.addEventListener('message',receive);
 return {
  request(payload) {
   if(closed)return Promise.reject(new Error('The Python worker has been closed.'));
   const id=++serial;
   return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{pending.delete(id);reject(new Error('The Python operation timed out.'));},requestTimeoutMs);
    pending.set(id,{resolve,reject,timer});
    try {worker.postMessage(JSON.stringify({channel:'esl-v3',id,payload}));}
    catch(error){pending.delete(id);clearTimeout(timer);reject(error);}
   });
  },
  terminate() {
   closed=true;worker.removeEventListener('message',receive);worker.terminate();
   for(const task of pending.values()){clearTimeout(task.timer);task.reject(new Error('The Python worker has been closed.'));}
   pending.clear();
  }
 };
}

export async function waitForModel(client,{timeoutMs=15000}={}) {
 const reply=JSON.parse(await withTimeout(client.request(JSON.stringify({command:'init'})),
  timeoutMs,'The Python model did not respond during startup. Select Retry loading.'));
 if(!reply.ok)throw new Error(reply.error||'Python model initialization failed.');
 return reply.result;
}
