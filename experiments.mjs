/* Shared experiment identities, parameter studies and honest comparison plots. */
export const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const fmt=(n,d=2)=>Number(n).toFixed(d);
export const savingText=e=>e.mean_idle>1e-12?fmt(100*(1-e.mean_cost/e.mean_idle),1)+'%':'Not applicable';
export const methodName=m=>({hourly:'Hourly optimization',full:'Full-day optimization',mpc:'MPC',dqn:'DQN',sac:'Continuous SAC'})[m]||m;
export const colors=['#008d78','#487fc4','#ce7c43','#8b6cb4','#be9b39','#31556c','#c25c77','#659f61'];
export const scenarioKey=s=>JSON.stringify(Object.keys(s||{}).sort().map(k=>[k,s[k]]));
export function testKey(r){return r.evaluation?scenarioKey(r.evaluation.settings)+'|'+JSON.stringify(r.evaluation.seeds):null;}
export function compatibleTests(runs){const tested=runs.filter(r=>r.evaluation);return tested.length<2||new Set(tested.map(testKey)).size===1;}
export function studyOptions(base,param,text){
 const allowed=['gamma','learning_rate','episodes','width','batch_size','seed'];
 if(!allowed.includes(param))throw new Error('Unsupported study parameter.');
 const parts=text.split(',').map(s=>s.trim());
 if(parts.length<2||parts.length>8||parts.some(s=>!s))throw new Error('Enter 2–8 comma-separated parameter values.');
 const values=parts.map(Number);
 if(values.some(v=>!Number.isFinite(v))||new Set(values).size!==values.length)throw new Error('Study values must be finite and distinct.');
 if(param==='gamma'&&values.some(v=>v<0||v>1))throw new Error('Gamma values must be between 0 and 1.');
 return values.map(v=>({...base,[param]:v}));
}
export function movingMean(values,window){return values.map((_,i)=>{const a=values.slice(Math.max(0,i-window+1),i+1);return a.reduce((s,v)=>s+v,0)/a.length;});}
export function trainingPoints(run,metric='validation',axis='episode',window=1){
 const h=run.training?.history||[];
 if(metric==='reward'&&run.training?.episode_rewards?.length){
  const y=movingMean(run.training.episode_rewards,window),times=run.training.episode_times;
  return y.map((v,i)=>[axis==='seconds'?(times?.[i]??(run.training.seconds*(i+1)/y.length)):i+1,v]);
 }
 const y=movingMean(h.map(p=>metric==='reward'?p.exploratory_saving:p.validation_cost),window);
 return h.map((p,i)=>[axis==='seconds'?p.seconds:p.episode,y[i]]);
}
export function linePlot(el,series,{xlabel='',ylabel='',min,max,through=Infinity}={}){
 const prepared=series.map(s=>({...s,points:s.points.filter(p=>p.every(Number.isFinite))}));
 const all=prepared.flatMap(s=>s.points);
 if(!all.length){el.innerHTML='<div class="plot-empty">Run an experiment to generate this plot.</div>';return;}
 const w=680,h=310,l=64,r=662,t=22,b=266;
 const xmax=Math.max(1,...all.map(p=>p[0]));let low=min??Math.min(...all.map(p=>p[1])),high=max??Math.max(...all.map(p=>p[1]));
 if(high-low<1e-8)high=low+1;
 const pad=(high-low)*.08;if(min===undefined)low-=pad;if(max===undefined)high+=pad;
 const X=x=>l+(r-l)*x/xmax,Y=y=>b-(b-t)*(y-low)/(high-low);
 let body='';for(let i=0;i<5;i++){const v=low+(high-low)*i/4,y=Y(v);body+=`<path d="M${l} ${y}H${r}" stroke="#e1e9e7"/><text x="${l-10}" y="${y+4}" text-anchor="end" fill="#71838a" font-size="12">${fmt(v,Math.abs(high)<10?2:Math.abs(high)<100?1:0)}</text>`;}
 for(let i=0;i<5;i++)body+=`<text x="${X(xmax*i/4)}" y="${b+20}" text-anchor="middle" fill="#71838a" font-size="12">${fmt(xmax*i/4,xmax<10?1:0)}</text>`;
 prepared.forEach(s=>{const points=s.points.filter(p=>p[0]<=through);if(!points.length)return;body+=`<path d="${points.map((p,i)=>(i?'L':'M')+X(p[0])+','+Y(p[1])).join(' ')}" fill="none" stroke="${s.color}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>`;const last=points.at(-1);body+=`<circle cx="${X(last[0])}" cy="${Y(last[1])}" r="3.5" fill="${s.color}"><title>${esc(s.label)}: ${fmt(last[1],4)}</title></circle>`;});
 body+=`<text x="${l}" y="14" fill="#506870" font-size="12">${esc(ylabel)}</text><text x="${r}" y="305" text-anchor="end" fill="#506870" font-size="12">${esc(xlabel)}</text>`;
 el.innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(ylabel)} by ${esc(xlabel)}">${body}</svg>`;
}
export function barPlot(el,runs,value,{label='',log=false}={}){
 if(!runs.length){el.innerHTML='<div class="plot-empty">Select completed experiments.</div>';return;}
 const values=runs.map(value);const high=Math.max(1e-8,...values);const h=60+runs.length*52,w=680,l=220,r=650;
 const body=runs.map((run,i)=>{const v=values[i],y=25+i*52;return `<text x="${l-12}" y="${y+15}" text-anchor="end" fill="#506870" font-size="12">${esc(run.label.length>30?run.label.slice(0,29)+'…':run.label)}</text><rect x="${l}" y="${y}" width="${Math.max(1,(r-l)*v/high)}" height="25" rx="4" fill="${colors[i%colors.length]}" opacity=".8"/><text x="${l+6}" y="${y+18}" fill="${v/high>.12?'white':'#294852'}" font-size="12">${fmt(v,v<10?3:1)}</text>`;}).join('');
 el.innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}"><text x="${l}" y="14" fill="#506870" font-size="12">${esc(label)}</text>${body}</svg>`;
}
