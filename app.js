import {chart,heroChart,flowDiagram} from './charts.js';
import {withTimeout,createMessageClient,waitForModel} from './runtime.mjs';
import {mountLessons,methods} from './modules.js';
import {esc,fmt,savingText,methodName,colors,scenarioKey,compatibleTests,studyOptions,trainingPoints,linePlot,barPlot} from './experiments.mjs';

const $=id=>document.getElementById(id);
mountLessons();
const defaults={capacity:20,power:4,efficiency:.95,initial_soc:.1,wear:.003,noise:.05,seed:2000000,load_scale:1,wind_scale:1,solar_scale:1,price_scale:1};
const scenarioFields=Object.keys(defaults);
let python,ready=false,busy=false,training=false,stopRequested=false,study=false;
let settings={...defaults},day=[],records=[],selected=new Set(),compared=[],liveModels=new Set();
let dispatchId='',hour=0,dispatchTimer=null,comparisonTimer=null,compareHour=24,comparisonView='training';
let route='overview',activeTraining=null,formMethod='mpc',presets={};
const trainingFields=['episodes','gamma','learning_rate','width','batch_size','training-seed','update_every','alpha','adaptive_alpha','target_entropy','tau'];
try{const saved=JSON.parse(localStorage.getItem('iesl-unified-experiments-v1')||'[]');if(Array.isArray(saved))records=saved.filter(r=>r.id&&r.label&&r.settings).slice(-40);}catch{}

function showError(error){$('error').hidden=false;$('error').textContent=String(error.message||error);}
function clearError(){$('error').hidden=true;$('error').textContent='';}
function engine(label,detail,kind='ready'){$('engine-status').className='engine-status '+kind;$('engine-label').textContent=label;$('engine-detail').textContent=detail;}
function typeset(){if(!globalThis.katex)return;for(const el of document.querySelectorAll('[data-tex]'))if(!el.dataset.rendered){katex.render(el.dataset.tex,el,{displayMode:true,throwOnError:false});el.dataset.rendered='true';}}
function download(name,data,type='application/json'){const url=URL.createObjectURL(new Blob([data],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);}
function exportJson(name,data){download(name,JSON.stringify(data,null,2));}
function exportCsv(name,rows){if(!rows.length)return;const keys=Object.keys(rows[0]).filter(k=>!Array.isArray(rows[0][k])&&typeof rows[0][k]!=='object');download(name,'\uFEFF'+[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\r\n'),'text/csv;charset=utf-8');}
async function rpc(data){const reply=JSON.parse(await python.request(JSON.stringify(data)));if(!reply.ok)throw new Error(reply.error);return reply.result;}
function readScenario(){const cfg=Object.fromEntries(scenarioFields.map(k=>[k,Number($(k).value)]));cfg.noise/=100;return cfg;}
function fillScenario(cfg){for(const k of scenarioFields)$(k).value=k==='noise'?100*cfg[k]:cfg[k];}
function dirty(){return scenarioKey(readScenario())!==scenarioKey(settings);}
function checkApplied(){if(dirty())throw new Error('Apply the shared scenario before running, training or testing.');}
function saveRecords(){try{localStorage.setItem('iesl-unified-experiments-v1',JSON.stringify(records.slice(-40)));}catch{$('library-note').textContent='Browser storage is full. Export the comparison to keep the current experiment evidence.';}}
function recordById(id){return records.find(r=>r.id===id);}
function chosen(){return compared.map(recordById).filter(Boolean);}
function labelFor(method,options,horizon){if(!options)return method==='mpc'?`MPC · H=${horizon} h`:methodName(method);return `${methodName(method)} · γ=${options.gamma} · ${options.episodes} ep · seed ${options.seed}`;}
function testStatus(r){if(r.status==='training')return 'Training';if(r.evaluation)return `Tested · ${r.evaluation.count} scenario${r.evaluation.count===1?'':'s'}`;return r.model_id?'Trained · awaiting test':r.status==='failed'?'Interrupted':'No test result';}

function lockControls(){
 const locked=!ready||busy||training;
 $('scenario-fields').disabled=locked;$('controller-fields').disabled=locked;
 for(const id of ['reset-scenario','load-model','model-select','test-count'])$(id).disabled=locked;
 $('stop').disabled=!training||stopRequested;
 const model=recordById($('model-select').value),available=model&&liveModels.has(model.model_id);
 $('test-model').disabled=locked||!available;$('save-model').disabled=locked||!available;
 $('test-selected').disabled=locked||!records.some(r=>selected.has(r.id)&&liveModels.has(r.model_id));
 for(const id of ['play','step','hour','dispatch-run','export-csv'])$(id).disabled=!records.some(r=>r.evaluation);
 $('compare-selected').disabled=!selected.size;$('export-comparison').disabled=!chosen().length;
 $('selection-count').textContent=`${selected.size} selected`;
}
function scenarioNote(){if(!ready)return;$('scenario-note').textContent=dirty()?'Unapplied changes. Select Apply scenario.':`Applied · seed ${settings.seed} · ${settings.capacity} kWh / ${settings.power} kW · variation ±${fmt(settings.noise*100,0)}%`;$('scenario-note').classList.toggle('dirty',dirty());}
async function applyScenario(){
 if(!ready||busy||training||!$('scenario-form').reportValidity())return;
 clearError();busy=true;lockControls();
 try{const d=await rpc({command:'scenario',settings:readScenario()});settings=d.settings;day=d.profiles;scenarioNote();renderTeachingData();}
 catch(e){showError(e);}finally{busy=false;lockControls();}
}
function renderTeachingData(){
 if(!day.length)return;
 heroChart($('hero-price'),day.map(r=>r[0]*1000));
 const price=$('data-quantity').value==='price';
 chart($('input-chart'),price?[{y:day.map(r=>r[0]*1000),color:'#8b6cb4'}]:[{y:day.map(r=>r[1]),color:'#213e56'},{y:day.map(r=>r[2]),color:'#8b6cb4'},{y:day.map(r=>r[3]),color:'#d6a54a'}],{through:24,step:true,min:0});
 $('input-table').innerHTML=day.map((r,h)=>`<tr><td>${h}:00</td>${[r[0]*1000,...r.slice(1)].map(v=>`<td>${fmt(v,3)}</td>`).join('')}</tr>`).join('');
 renderSystemFlow();renderDispatch();
}
function baselineRow(h){const [p,l,w,s]=day[h];return {hour:h,price_eur_kwh:p,load_kw:l,wind_kw:w,solar_kw:s,battery_kw:0,grid_kw:Math.max(l-w-s,0),soc:settings.initial_soc};}
function renderSystemFlow(){if(!day.length)return;const h=Number($('system-hour').value);$('system-clock').textContent=String(h).padStart(2,'0')+':00';const run=recordById(dispatchId);flowDiagram($('system-flow'),run?.evaluation?.result.rows[h]||baselineRow(h));}
function updateMethod(){
 if(['dqn','sac'].includes(formMethod))presets[formMethod]=Object.fromEntries(trainingFields.map(id=>[id,$(id).value]));
 const m=$('controller').value,rl=['dqn','sac'].includes(m);
 $('rl-controls').hidden=!rl;$('optimization-controls').hidden=rl;$('horizon-field').hidden=m!=='mpc';$('sac-settings').hidden=m!=='sac';$('model-stage').hidden=!rl;$('stop').hidden=!rl;
 $('controller-note').textContent=({hourly:'Minimize immediate hourly cost using five power requests.',full:'Plan the realized full day with five actions and perfect foresight.',mpc:'Replan every hour using the current measurement and a nominal future outlook.',dqn:'Train a six-input Q network to choose one of five powers.',sac:'Train a continuous Gaussian actor and twin Q critics.'})[m];
 if(rl){const preset=presets[m]||{episodes:m==='sac'?'3000':'1500',gamma:'1',learning_rate:m==='sac'?'0.0003':'0.0005',width:'64',batch_size:'64','training-seed':'7',update_every:'4',alpha:'0.2',adaptive_alpha:'true',target_entropy:'-1',tau:'0.005'};for(const [id,value]of Object.entries(preset))$(id).value=value;$('episodes').max=m==='sac'?'5000':'3000';}
 formMethod=m;lockControls();
}
function setStudy(value){study=value;$('study-controls').hidden=!value;$('single-mode').classList.toggle('active',!value);$('study-mode').classList.toggle('active',value);$('train').textContent=value?'Train parameter study':'Train model';}
function trainingOptions(){const o={episodes:Number($('episodes').value),gamma:Number($('gamma').value),learning_rate:Number($('learning_rate').value),width:Number($('width').value),batch_size:Number($('batch_size').value),seed:Number($('training-seed').value),update_every:Number($('update_every').value)};if($('controller').value==='sac')Object.assign(o,{alpha:Number($('alpha').value),adaptive_alpha:$('adaptive_alpha').value==='true',target_entropy:Number($('target_entropy').value),tau:Number($('tau').value)});return o;}
function upsertRun(run){const i=records.findIndex(r=>r.id===run.id);if(i<0){records.push(run);selected.add(run.id);compared=[...selected];}else records[i]=run;if(records.length>40){const removed=records.shift();selected.delete(removed.id);compared=compared.filter(x=>x!==removed.id);}refreshLibrary();}
function refreshLibrary(){
 $('experiment-table').innerHTML=records.length?records.map(r=>{const e=r.evaluation,saving=e?100*(1-e.mean_cost/e.mean_idle):null;return `<tr class="${selected.has(r.id)?'selected':''}"><td><input type="checkbox" data-select-run="${esc(r.id)}" aria-label="Select ${esc(r.label)}" ${selected.has(r.id)?'checked':''}></td><td><b>${esc(r.label)}</b><small>${r.settings.capacity} kWh / ${r.settings.power} kW · ${e?'test seed '+e.settings.seed:'training plant'}</small></td><td>${r.training?`${r.training.episode} episodes<br>${fmt(r.training.seconds,1)} s`:'Not applicable'}</td><td>${esc(testStatus(r))}${r.model_id&&!liveModels.has(r.model_id)?'<small>Import model to test again</small>':''}</td><td>${e?'€'+fmt(e.mean_cost,4):'—'}</td><td>${e?savingText(e):'—'}</td><td>${e?`<button data-view-run="${esc(r.id)}">View</button>`:'—'}</td></tr>`;}).join(''):'<tr><td colspan="7">Your experiments will appear here. Train neural models, or run an optimization.</td></tr>';
 const previous=$('model-select').value,models=records.filter(r=>r.model_id&&liveModels.has(r.model_id));
 $('model-select').innerHTML=models.length?models.map(r=>`<option value="${esc(r.id)}">${esc(r.label)}</option>`).join(''):'<option value="">Train or import a model</option>';
 if(models.some(r=>r.id===previous))$('model-select').value=previous;else if(models.length)$('model-select').value=models.at(-1).id;
 const old=dispatchId,tested=records.filter(r=>r.evaluation);$('dispatch-run').innerHTML=tested.map(r=>`<option value="${esc(r.id)}">${esc(r.label)}</option>`).join('');
 if(tested.some(r=>r.id===old))$('dispatch-run').value=old;else if(tested.length){dispatchId=tested.at(-1).id;$('dispatch-run').value=dispatchId;}
 lockControls();renderComparisons();
}
function liveProgress(run,queueIndex,total){
 const d=run.training;activeTraining=run.id;
 $('training-live').hidden=false;$('activity-title').textContent=`${methodName(run.method)} training`;$('activity-state').textContent=d.status.toUpperCase();
 $('activity-message').textContent=`${total>1?`Study ${queueIndex+1} of ${total} · `:''}${run.label}. ${d.status==='running'?'Learning and validating; test data are not evaluated.':'Best validation checkpoint kept. Use Test model or Test selected models.'}`;
 $('live-episode').textContent=`${d.episode} / ${d.episodes}`;$('live-updates').textContent=d.updates.toLocaleString();$('live-time').textContent=fmt(d.seconds,1)+' s';$('live-best').textContent=d.best_validation===null?'—':'€'+fmt(d.best_validation,3);$('training-progress').max=d.episodes;$('training-progress').value=d.episode;
 linePlot($('live-learning'),[{points:trainingPoints(run),label:run.label,color:'#008d78'}],{xlabel:'Episode',ylabel:'Validation daily cost [EUR]'});
 $('live-audit').textContent=`${d.transitions.toLocaleString()} real transitions · ${d.updates.toLocaleString()} updates · parameter change L2 ${fmt(d.parameter_change_l2,4)}${d.alpha!==undefined?' · entropy α '+fmt(d.alpha,4):''}. Checkpoint selection uses eight fixed validation scenarios.`;
}
async function train(event){
 event.preventDefault();if(!ready||busy||training)return;clearError();
 let queue,method=$('controller').value,current=null;
 try{checkApplied();if(!$('train-form').reportValidity())return;const base=trainingOptions();queue=await rpc({command:'validate_training',algorithm:method,options:study?studyOptions(base,$('study-param').value,$('study-values').value):[base]});}
 catch(e){showError(e);return;}
 training=true;stopRequested=false;stopDispatch();lockControls();engine('Training in your browser','Validation selects checkpoints. Test models explicitly after training.');
 try{
  for(let i=0;i<queue.length;i++){
   if(stopRequested)break;
   const data=await rpc({command:'train_start',algorithm:method,settings,options:queue[i],defer_test:true});
   current={id:crypto.randomUUID(),created:Date.now(),method,label:labelFor(method,queue[i])+(study&&!['gamma','episodes','seed'].includes($('study-param').value)?' · '+$('study-param').value+'='+queue[i][$('study-param').value]:''),settings:{...settings},options:queue[i],status:'training',training:data,evaluation:null,model_id:null};
   upsertRun(current);comparisonView='training';updateComparisonTabs();liveProgress(current,i,queue.length);
   let d=data;
   while(d.status==='running'){
    d=await rpc({command:stopRequested?'train_stop':'train_chunk',episodes:method==='sac'?2:5});current.training=d;liveProgress(current,i,queue.length);
    if(d.episode%10===0||d.status!=='running')refreshLibrary();
    await new Promise(resolve=>setTimeout(resolve,0));
   }
   current.status=d.status;current.model_id=d.model_id;current.training=d;liveModels.add(d.model_id);saveRecords();refreshLibrary();$('model-select').value=current.id;
  }
 }catch(e){showError(e);if(current){try{const d=await rpc({command:'train_stop'});current.training=d;current.model_id=d.model_id;current.status=d.status;if(d.model_id)liveModels.add(d.model_id);}catch{current.status='failed';}saveRecords();refreshLibrary();}}
 finally{training=false;stopRequested=false;lockControls();engine('Python ready · running in your browser','Train and test are separate. Saved model snapshots remain available in this tab.');}
}
async function runOptimization(){
 if(!ready||busy||training)return;clearError();try{checkApplied();}catch(e){showError(e);return;}
 const method=$('controller').value,horizon=Number($('horizon').value);busy=true;lockControls();$('activity-title').textContent=methodName(method);$('activity-state').textContent='SOLVING';$('activity-message').textContent='Computing a real schedule using the applied scenario…';
 try{const e=await rpc({command:'run_optimization',method,settings,horizon,count:Number($('test-count').value)});const run={id:crypto.randomUUID(),created:Date.now(),method,label:labelFor(method,null,horizon),settings:{...settings},horizon,status:'complete',training:null,model_id:null,evaluation:e};upsertRun(run);saveRecords();dispatchId=run.id;hour=0;refreshLibrary();renderDispatch();comparisonView='dispatch';updateComparisonTabs();$('activity-state').textContent='COMPLETE';$('activity-message').textContent=`${run.label}: mean daily cost €${fmt(e.mean_cost,4)} over ${e.count} scenario(s).`;$('training-live').hidden=true;}
 catch(e){showError(e);$('activity-state').textContent='FAILED';}finally{busy=false;lockControls();}
}
async function testRuns(runs){
 if(!ready||busy||training||!runs.length)return;clearError();try{checkApplied();}catch(e){showError(e);return;}
 busy=true;lockControls();stopDispatch();$('activity-title').textContent='Independent model testing';$('activity-state').textContent='TESTING';
 try{for(let i=0;i<runs.length;i++){
  const run=runs[i];$('activity-message').textContent=`Testing ${i+1} of ${runs.length}: ${run.label}`;
  run.evaluation=await rpc({command:'test_model',model_id:run.model_id,settings,count:Number($('test-count').value)});dispatchId=run.id;hour=0;saveRecords();refreshLibrary();renderDispatch();
 }$('activity-state').textContent='COMPLETE';$('activity-message').textContent=`Tested ${runs.length} saved model(s) on the same ${$('test-count').value} scenario(s), starting at seed ${settings.seed}.`;comparisonView='dispatch';updateComparisonTabs();}
 catch(e){showError(e);$('activity-state').textContent='FAILED';}finally{busy=false;lockControls();}
}
function stopDispatch(){clearInterval(dispatchTimer);dispatchTimer=null;$('play').textContent='Play day';}
function renderDispatch(){
 const run=recordById(dispatchId),e=run?.evaluation,r=e?.result.rows[hour]||(day.length?baselineRow(hour):null);if(!r)return;
 $('dispatch-run').value=dispatchId;$('hour').value=hour;$('clock').innerHTML=String(hour).padStart(2,'0')+'<span>:00</span>';
 $('scene-title').textContent=r.battery_kw>1e-6?'Battery charging':r.battery_kw< -1e-6?'Battery discharging':'Battery idle';
 $('scene-caption').textContent=e?`${run.label} · test seed ${e.settings.seed} · ${fmt(r.battery_kw,2)} kW · SOC ${fmt(r.soc*100,1)}% · day cost €${fmt(e.result.cost,4)}`:'Applied input profiles · run or test a method to inspect its decisions.';
 flowDiagram($('flow-diagram'),r);
 $('battery-strip').innerHTML=e?e.result.rows.map((v,i)=>`<button data-hour="${i%4===0?String(i).padStart(2,'0'):''}" data-jump="${i}" class="${v.battery_kw>1e-6?'charge':v.battery_kw< -1e-6?'discharge':'idle'} ${i===hour?'current':''}" aria-label="Hour ${i}, battery ${fmt(v.battery_kw)} kW"></button>`).join(''):'';
}
function updateComparisonTabs(){for(const b of document.querySelectorAll('[data-comparison]'))b.classList.toggle('active',b.dataset.comparison===comparisonView);for(const v of ['training','dispatch','cost','time'])$('compare-'+v).hidden=v!==comparisonView;renderComparisons();}
function renderComparisons(){
 const runs=chosen(),tested=runs.filter(r=>r.evaluation),same=compatibleTests(runs),rl=runs.filter(r=>r.training);
 $('comparison-note').textContent=!runs.length?'Select experiments and choose Compare selected.':`${runs.length} experiment(s) displayed. ${!same?'Test settings or seed sets differ. Test selected models on one shared scenario before comparing dispatch and costs.':tested.length?`${tested.length} tested result(s); matching settings and seeds. No-battery mean €${fmt(tested[0].evaluation.mean_idle,4)}.`:'Models are trained; run independent tests to compare dispatch and cost.'}`;
 $('comparison-note').classList.toggle('dirty',!same);
 $('comparison-legend').innerHTML=runs.map((r,i)=>`<span style="--c:${colors[i%colors.length]}">${esc(r.label)}</span>`).join('');
 if(comparisonView==='training'){
  const metric=$('training-metric').value,axis=$('training-axis').value,window=Number($('training-window').value);
  linePlot($('training-comparison'),runs.filter(r=>r.training).map(r=>({label:r.label,color:colors[runs.indexOf(r)%colors.length],points:trainingPoints(r,metric,axis,window)})),{xlabel:axis==='seconds'?'Training time [s]':'Episode',ylabel:metric==='validation'?'Validation daily cost [EUR]':'Training savings [EUR / episode]'});
 }
 if(comparisonView==='dispatch'){
  const matched=same?tested:[];
  for(const [id,key,min,max]of [['compare-power','requested_kw',undefined,undefined],['compare-soc','soc',0,100],['compare-grid','grid_kw',0,undefined]]){
   if(!matched.length){$(id).innerHTML='<div class="plot-empty">Test matching experiments to compare dispatch.</div>';continue;}
   chart($(id),matched.map(r=>({color:colors[runs.indexOf(r)%colors.length],y:key==='soc'?[r.evaluation.settings.initial_soc*100,...r.evaluation.result.rows.map(x=>x.soc*100)]:r.evaluation.result.rows.map(x=>x[key])})),{through:compareHour+(key==='soc'?1:0),step:key!=='soc',min,max,references:key==='soc'?[10,90]:[],zero:true});
  }
  if(matched.length)chart($('comparison-cumulative'),matched.map(r=>{let c=0;return{color:colors[runs.indexOf(r)%colors.length],y:[0,...r.evaluation.result.rows.map(x=>(c+=x.cost_eur))]};}),{through:compareHour+1,min:0});else $('comparison-cumulative').innerHTML='<div class="plot-empty">No matching tested schedules selected.</div>';
 }
 if(comparisonView==='cost'){
  barPlot($('cost-bars'),same?tested:[],r=>r.evaluation.mean_cost,{label:'Mean daily operating cost [EUR]'});
  $('performance-table').innerHTML=tested.map(r=>{const e=r.evaluation;return `<tr><td>${esc(r.label)}</td><td>€${fmt(e.mean_cost,4)}</td><td>€${fmt(e.std_cost,4)}</td><td>${savingText(e)}</td><td>${e.count}</td><td>${fmt(e.result.rows.at(-1).soc*100,1)}%</td></tr>`;}).join('');
 }
 if(comparisonView==='time'){barPlot($('training-time-bars'),rl,r=>r.training.seconds,{label:'Training time, including validation [s]'});barPlot($('online-time-bars'),tested,r=>r.evaluation.mean_online_ms,{label:'Online 24-hour rollout [ms]'});}
 $('comparison-clock').textContent=String(compareHour).padStart(2,'0')+':00';$('comparison-hour').value=compareHour;
}
async function saveModel(){const run=recordById($('model-select').value);if(!run)return;try{const model=await rpc({command:'export',model_id:run.model_id});exportJson(`iesl-${run.method}-gamma-${run.options?.gamma??'imported'}-model.json`,model);}catch(e){showError(e);}}
async function importModel(){const file=$('model-file').files[0];if(!file)return;try{if(file.size>10_000_000)throw new Error('Model JSON must be smaller than 10 MB.');const model=JSON.parse(await file.text());const imported=await rpc({command:'import',model});const t=model.training||{},method=imported.algorithm;liveModels.add(imported.model_id);const run={id:crypto.randomUUID(),created:Date.now(),method,label:labelFor(method,t.options)+' · imported',settings:imported.settings,options:t.options||{},training:t.episode!==undefined?t:null,model_id:imported.model_id,status:'complete',evaluation:null};upsertRun(run);saveRecords();$('model-select').value=run.id;$('model-note').textContent='Imported model ready. Choose Test model to evaluate it on the applied scenario.';}catch(e){showError(e);}finally{$('model-file').value='';lockControls();}}
async function openSource(){const file=$('source-file').value;try{const response=await fetch('./'+file);if(!response.ok)throw new Error('Source file could not be loaded.');$('source-viewer').textContent=await response.text();}catch(e){showError(e);}}
function navigate(){const alias={dispatch:'lab',training:'lab',runs:'lab',manual:'lab',model:'system',algorithms:'methods',materials:'resources',practice:'resources',source:'resources'};const hash=location.hash.slice(1);route=alias[hash]||hash||'overview';if(!['overview','system','methods','lab','resources'].includes(route))route='overview';for(const el of document.querySelectorAll('.page-view'))el.hidden=el.id!==route;const titles={overview:'Overview',system:'System & Environment',methods:'Methods',lab:'Interactive Lab',resources:'Resources'};$('page-title').textContent=titles[route];for(const a of document.querySelectorAll('.course-sidebar nav a')){const active=a.hash==='#'+route;a.classList.toggle('active',active);if(active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');}document.body.classList.remove('menu-open');$('menu-toggle').setAttribute('aria-expanded','false');if(route!=='lab'){stopDispatch();clearInterval(comparisonTimer);comparisonTimer=null;$('play-comparison').textContent='Play comparison';}if(route==='system')renderTeachingData();typeset();window.scrollTo({top:0,behavior:'instant'});}

$('scenario-form').onsubmit=e=>{e.preventDefault();applyScenario();};$('scenario-form').oninput=scenarioNote;
$('reset-scenario').onclick=()=>{fillScenario(defaults);applyScenario();};$('controller').onchange=updateMethod;
$('single-mode').onclick=()=>setStudy(false);$('study-mode').onclick=()=>setStudy(true);
$('train-form').onsubmit=train;$('stop').onclick=()=>{stopRequested=true;$('activity-message').textContent='Stopping the current work chunk and keeping its best checkpoint. Remaining study configurations will be skipped.';lockControls();};
$('run-optimization').onclick=runOptimization;$('model-select').onchange=lockControls;
$('test-model').onclick=()=>{const r=recordById($('model-select').value);if(r)testRuns([r]);};
$('test-selected').onclick=()=>testRuns(records.filter(r=>selected.has(r.id)&&liveModels.has(r.model_id)));
$('save-model').onclick=saveModel;$('load-model').onclick=()=>$('model-file').click();$('model-file').onchange=importModel;
$('experiment-table').onchange=e=>{const id=e.target.dataset.selectRun;if(!id)return;if(e.target.checked)selected.add(id);else selected.delete(id);lockControls();};
$('experiment-table').onclick=e=>{const id=e.target.closest('[data-view-run]')?.dataset.viewRun;if(id){dispatchId=id;hour=0;renderDispatch();$('flow-diagram').scrollIntoView({behavior:'smooth',block:'center'});}};
$('select-all').onclick=()=>{selected=new Set(records.map(r=>r.id));refreshLibrary();};$('clear-selection').onclick=()=>{selected.clear();compared=[];refreshLibrary();};
$('compare-selected').onclick=()=>{compared=[...selected];renderComparisons();lockControls();};
$('export-comparison').onclick=()=>exportJson('iesl-selected-experiments.json',{format:'iesl-comparison-v2',exported:new Date().toISOString(),experiments:chosen()});
for(const b of document.querySelectorAll('[data-comparison]'))b.onclick=()=>{comparisonView=b.dataset.comparison;updateComparisonTabs();};
for(const id of ['training-metric','training-axis','training-window'])$(id).onchange=renderComparisons;
$('comparison-hour').oninput=()=>{compareHour=Number($('comparison-hour').value);renderComparisons();};
$('play-comparison').onclick=()=>{if(comparisonTimer){clearInterval(comparisonTimer);comparisonTimer=null;$('play-comparison').textContent='Play comparison';}else{compareHour=1;renderComparisons();$('play-comparison').textContent='Pause comparison';comparisonTimer=setInterval(()=>{compareHour=compareHour%24+1;renderComparisons();},800);}};
$('dispatch-run').onchange=()=>{stopDispatch();dispatchId=$('dispatch-run').value;hour=0;renderDispatch();};
$('hour').oninput=()=>{stopDispatch();hour=Number($('hour').value);renderDispatch();};$('step').onclick=()=>{stopDispatch();hour=(hour+1)%24;renderDispatch();};
function playDay(){if(dispatchTimer){stopDispatch();return;}$('play').textContent='Pause day';dispatchTimer=setInterval(()=>{hour=(hour+1)%24;renderDispatch();},Number($('speed').value));}
$('play').onclick=playDay;$('speed').onchange=()=>{if(dispatchTimer){stopDispatch();playDay();}};
$('battery-strip').onclick=e=>{const v=e.target.closest('[data-jump]');if(v){stopDispatch();hour=Number(v.dataset.jump);renderDispatch();}};
$('export-csv').onclick=()=>{const run=recordById(dispatchId);if(run?.evaluation)exportCsv(`iesl-${run.method}-dispatch.csv`,run.evaluation.result.rows);};
$('system-hour').oninput=renderSystemFlow;$('data-quantity').onchange=renderTeachingData;$('export-inputs').onclick=()=>exportCsv('iesl-inputs.csv',day.map((r,h)=>({hour:h,price_eur_kwh:r[0],load_kw:r[1],wind_kw:r[2],solar_kw:r[3]})));
for(const b of document.querySelectorAll('[data-method-tab]'))b.onclick=()=>{for(const x of document.querySelectorAll('[data-method-tab]'))x.classList.toggle('active',x===b);$('method-detail').innerHTML=methods[b.dataset.methodTab];typeset();};
$('open-source').onclick=openSource;$('download-source').onclick=async()=>{await openSource();download($('source-file').value,$('source-viewer').textContent,'text/plain;charset=utf-8');};
$('menu-toggle').onclick=()=>{document.body.classList.toggle('menu-open');$('menu-toggle').setAttribute('aria-expanded',String(document.body.classList.contains('menu-open')));};
$('larger-text').onclick=()=>document.body.classList.toggle('larger-text');$('presentation').onclick=()=>{document.body.classList.add('presenting');document.querySelector('.presentation-controls').hidden=false;};
function exitPresentation(){document.body.classList.remove('presenting');document.querySelector('.presentation-controls').hidden=true;}$('exit-presentation').onclick=exitPresentation;
window.addEventListener('keydown',e=>{if(e.key==='Escape'){exitPresentation();document.body.classList.remove('menu-open');}});window.addEventListener('hashchange',navigate);window.addEventListener('load',typeset);$('retry').onclick=()=>location.reload();
async function boot(){try{
 const {PyWorker}=await import('https://pyscript.net/releases/2026.7.3/core.js');engine('Loading CPython + NumPy…','First-time setup downloads the pinned browser runtime.','');
 const config=await(await fetch('./pyscript.json')).json();const worker=await withTimeout(PyWorker('./worker.py?v=6',{version:config.interpreter,config}),90000,'Python downloads timed out. Check the connection and retry.');python=createMessageClient(worker);const info=await waitForModel(python);if(!info.browser)throw new Error('Expected Python in WebAssembly.');ready=true;settings=info.settings;day=info.profiles;fillScenario(settings);scenarioNote();renderTeachingData();engine('Python ready · running in your browser',info.engine+' · all calculations stay on your device.');lockControls();
 }catch(e){showError(e);engine('Python could not load','Select Retry loading to start a new worker.','failed');$('retry').hidden=false;}}
fillScenario(defaults);updateMethod();refreshLibrary();navigate();typeset();boot();
