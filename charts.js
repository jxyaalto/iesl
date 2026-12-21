let serial=0;
const f=(v,d=1)=>Number(v).toFixed(d);
const svg=(body,w=520,h=240,extra='')=>`<svg viewBox="0 0 ${w} ${h}" role="img" ${extra}>${body}</svg>`;
const linePath=(points)=>points.map((p,i)=>(i?'L':'M')+p.map(n=>f(n,2)).join(' ')).join('');

// Monotone cubic interpolation avoids inventing peaks between hourly samples.
function smoothPath(points){
 if(points.length<3)return linePath(points);
 const n=points.length,delta=[],slope=[];
 for(let i=0;i<n-1;i++)delta.push((points[i+1][1]-points[i][1])/(points[i+1][0]-points[i][0]));
 slope[0]=delta[0];slope[n-1]=delta[n-2];
 for(let i=1;i<n-1;i++)slope[i]=delta[i-1]*delta[i]<=0?0:2/(1/delta[i-1]+1/delta[i]);
 let d=`M${points[0].join(' ')}`;
 for(let i=0;i<n-1;i++){
  const [x,y]=points[i],[xx,yy]=points[i+1],h=(xx-x)/3;
  d+=`C${x+h} ${y+slope[i]*h} ${xx-h} ${yy-slope[i+1]*h} ${xx} ${yy}`;
 }
 return d;
}

export function heroChart(el,values){
 const id='hero-'+(++serial),w=520,h=205,l=9,r=511,t=21,b=174,max=Math.max(...values)*1.12;
 const pts=values.map((v,i)=>[l+(r-l)*i/23,b-(b-t)*v/max]);
 const path=smoothPath(pts),area=`${path}L${r} ${b}H${l}Z`;
 const peak=values.indexOf(Math.max(...values)),low=values.indexOf(Math.min(...values));
 let content=`<defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8edbc0" stop-opacity=".2"/><stop offset="1" stop-color="#8edbc0" stop-opacity="0"/></linearGradient></defs>`;
 for(let i=0;i<4;i++){const y=t+i*(b-t)/3;content+=`<path d="M${l} ${y}H${r}" stroke="#d7f0e2" stroke-opacity=".08" stroke-width=".8"/>`;}
 content+=`<path d="${area}" fill="url(#${id})"/><path d="${path}" fill="none" stroke="#8dd7bb" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>`;
 for(const [index,name]of[[peak,'High'],[low,'Low']]){
  const [x,y]=pts[index];content+=`<circle cx="${x}" cy="${y}" r="3" fill="#b5e7d0"/><text x="${x}" y="${y-11}" text-anchor="middle" fill="#b3dacc" font-size="9">${name} ${f(values[index],1)}</text>`;
 }
 for(let i=0;i<=24;i+=6)content+=`<text x="${l+(r-l)*i/24}" y="197" fill="#7da5a5" font-size="9" text-anchor="${i===0?'start':i===24?'end':'middle'}">${String(i).padStart(2,'0')}:00</text>`;
 el.innerHTML=svg(content,w,h,'aria-label="Hourly electricity price, smoothed without overshoot"');
}

export function chart(el,series,options={}){
 const W=520,H=240,L=43,R=508,T=14,B=208;
 const all=series.flatMap(s=>s.y);
 let low=options.min??Math.min(0,...all),high=options.max??Math.max(...all);
 if(high-low<1e-8)high=low+1;
 if(options.max===undefined)high+=(high-low)*.1;
 if(options.min===undefined&&low<0)low-=(high-low)*.05;
 const X=x=>L+(R-L)*x/24,Y=y=>B-(B-T)*(y-low)/(high-low),id='area-'+(++serial);
 let content=`<defs><clipPath id="${id}-clip"><rect x="${L}" y="${T}" width="${R-L}" height="${B-T}"/></clipPath><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#69bca0" stop-opacity=".14"/><stop offset="1" stop-color="#69bca0" stop-opacity=".01"/></linearGradient></defs>`;
 for(let i=0;i<=4;i++){
  const v=low+(high-low)*i/4,y=Y(v);
  content+=`<path d="M${L} ${y}H${R}" stroke="#e9efeb" stroke-width=".8"/><text x="${L-10}" y="${y+3}" text-anchor="end" font-size="9" fill="#a1b0a7">${f(v,high<=5?2:high<=12?1:0)}</text>`;
 }
 for(let i=0;i<=24;i+=6)content+=`<text x="${X(i)}" y="229" font-size="9" text-anchor="middle" fill="#a1b0a7">${i===0?'00':String(i).padStart(2,'0')}</text>`;
 for(const value of options.references||[])content+=`<path d="M${L} ${Y(value)}H${R}" stroke="#b6cbbd" stroke-width="1" stroke-dasharray="3 4"/>`;
 if(options.zero&&low<0)content+=`<path d="M${L} ${Y(0)}H${R}" stroke="#c6d6cc" stroke-width="1"/>`;
 const through=options.through??24;
 for(const s of series){
  let pts=[];
  if(options.step){
   const end=Math.min(s.y.length,through);
   for(let i=0;i<end;i++){if(i===0)pts.push([X(i),Y(s.y[i])]);else pts.push([X(i),Y(s.y[i])]);pts.push([X(i+1),Y(s.y[i])]);}
  }else{
   pts=s.y.slice(0,through).map((v,i)=>[X(i),Y(v)]);
  }
  if(!pts.length)continue;
  const d=linePath(pts);
  if(s.fill)content+=`<path d="${d}L${pts.at(-1)[0]} ${Y(Math.max(low,0))}H${pts[0][0]}Z" fill="url(#${id})" clip-path="url(#${id}-clip)"/>`;
  content+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" clip-path="url(#${id}-clip)"/>`;
  const last=pts.at(-1);content+=`<circle cx="${last[0]}" cy="${last[1]}" r="3" fill="${s.color}" stroke="white" stroke-width="1.5"/>`;
 }
 const cursor=X(Math.min(24,options.step?through:through-1));
 content+=`<path d="M${cursor} ${T}V${B}" stroke="#789d87" stroke-width=".8" stroke-dasharray="2 4" opacity=".55"/>`;
 el.innerHTML=svg(content,W,H,'aria-label="Progressive hourly plot through selected dispatch hour"');
}

export function learningChart(el,data){
 const W=900,H=320,L=57,R=880,T=22,B=274;
 const history=data.history,values=[data.initial_validation,...history.map(p=>p.validation_cost)];
 let low=Math.min(...values),high=Math.max(...values),gap=Math.max(.08,(high-low)*.12);low-=gap;high+=gap;
 const X=x=>L+(R-L)*x/data.episodes,Y=y=>B-(B-T)*(y-low)/(high-low);
 let body='';
 for(let i=0;i<=4;i++){
  const v=low+(high-low)*i/4,y=Y(v);
  body+=`<path d="M${L} ${y}H${R}" stroke="#e7efe8" stroke-width="1"/><text x="${L-10}" y="${y+4}" text-anchor="end" font-size="11" fill="#98aa9b">€${f(v,2)}</text>`;
 }
 for(let i=0;i<=4;i++){
  const episode=Math.round(data.episodes*i/4);
  body+=`<text x="${X(episode)}" y="299" font-size="10" fill="#98aa9b" text-anchor="middle">${episode}</text>`;
 }
 const initialY=Y(data.initial_validation);
 body+=`<path d="M${L} ${initialY}H${R}" stroke="#b3c2b5" stroke-width="1.3" stroke-dasharray="5 5"/>`;
 const pts=history.map(p=>[X(p.episode),Y(p.validation_cost)]);
 body+=`<path d="${linePath(pts)}" fill="none" stroke="#008d78" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>`;
 for(let i=0;i<pts.length;i++){const [x,y]=pts[i],p=history[i];body+=`<circle cx="${x}" cy="${y}" r="${p.episode===data.best_episode?4:2}" fill="${p.episode===data.best_episode?'#00705d':'#62baa3'}"><title>Episode ${p.episode}: €${f(p.validation_cost,4)}</title></circle>`;}
 body+=`<text x="${R}" y="317" text-anchor="end" font-size="10" fill="#91a298">Episode</text>`;
 el.innerHTML=svg(body,W,H,'aria-label="Actual neural policy validation costs measured during this training run"');
}

export function flowDiagram(el,r){
 const mode=r.battery_kw>1e-6?'charge':r.battery_kw< -1e-6?'discharge':'idle';
 const id='flow-'+(++serial),colors={wind:'#8b6cb4',solar:'#caa14c',grid:'#a494b4',load:'#6d8190',charge:'#008d78',discharge:'#487fc4'};
 const crop={wind:[78,0,330,553],solar:[0,770,400,316],load:[998,100,450,402],grid:[1120,590,310,496],battery:[390,300,640,642]};
 const art=(kind,x,y,w,h)=>`<svg x="${x}" y="${y}" width="${w}" height="${h}" viewBox="${crop[kind].join(' ')}" preserveAspectRatio="xMidYMid meet">${kind==='battery'?`<defs><clipPath id="${id}-battery-clip"><path d="M402 842L452 818V420L468 396V370L508 362V390L817 325V312L858 302L878 330L937 367L947 359L967 374L977 399L965 798L1028 816V940H402Z"/></clipPath></defs>`:''}<image href="assets/ppt_microgrid.png" width="1448" height="1086" ${kind==='battery'?`clip-path="url(#${id}-battery-clip)"`:''}/></svg>`;
 const channel=(key,d,active)=>`<g class="${active?'':'flow-inactive'}" data-flow="${key}" data-active="${active}"><path d="${d}" class="flow-rail" stroke="${colors[key]}"/><path d="${d}" class="flow-line" stroke="${colors[key]}" marker-end="url(#${id}-${key})"/>${active?[0,.65,1.3].map(offset=>`<circle r="3" fill="${colors[key]}" stroke="white" stroke-width="1"><animateMotion dur="2s" begin="-${offset}s" repeatCount="indefinite" path="${d}"/></circle>`).join(''):''}</g>`;
 const label=(x,y,name,value)=>`<text x="${x}" y="${y}" class="flow-title" text-anchor="middle">${name}</text><text x="${x}" y="${y+23}" class="flow-value" text-anchor="middle">${f(value,2)}<tspan dx="4" class="flow-unit">kW</tspan></text>`;
 let body=`<defs>${Object.entries(colors).map(([k,c])=>`<marker id="${id}-${k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M1 1L9 5L1 9" stroke="${c}" fill="none" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>`).join('')}</defs>`;
 body+=channel('wind','M150 140H220Q235 140 235 125V109H266',r.wind_kw>1e-6);
 body+=channel('solar','M180 319H214Q228 319 228 305V178Q228 164 242 164H320Q335 164 335 150V110',r.solar_kw>1e-6);
 body+=channel('grid','M760 190H706Q692 190 692 176V135Q692 121 678 121H615V110',r.grid_kw>1e-6);
 body+=channel('load','M650 105H675Q689 105 689 119V282Q689 296 703 296H736',r.load_kw>1e-6);
 body+=`<rect x="265" y="100" width="386" height="9" rx="4.5" fill="#a09cb1"/><text x="456" y="81" text-anchor="middle" class="flow-small" style="letter-spacing:1.6px">AC MICROGRID BUS</text>`;
 body+=`<path class="bidirectional" d="M449 119V168M442 126L449 119L456 126M442 161L449 168L456 161"/><text x="431" y="146" text-anchor="end" class="flow-small">Charge</text><text x="468" y="146" class="flow-small">Discharge</text>`;
 body+=channel('charge','M449 119V169',mode==='charge');body+=channel('discharge','M449 169V119',mode==='discharge');
 body+=art('wind',28,8,145,222)+art('solar',25,264,165,122)+art('grid',722,10,118,182)+art('load',729,249,150,122)+art('battery',342,166,218,216);
 body+=label(110,229,'Wind power',r.wind_kw)+label(112,399,'Solar PV',r.solar_kw)+label(785,207,'Utility grid',r.grid_kw)+label(803,388,'Electric demand',r.load_kw);
 body+=`<text x="450" y="393" text-anchor="middle" class="flow-title">Battery storage ↔ AC bus</text><text x="450" y="416" text-anchor="middle" class="flow-value" fill="${colors[mode]||'#7c9388'}">${r.battery_kw>0?'+':''}${f(r.battery_kw,2)}<tspan dx="4" class="flow-unit">kW</tspan><tspan dx="15" class="flow-small">SOC ${f(r.soc*100,1)}%</tspan></text>`;
 el.innerHTML=svg(body,900,435,`aria-label="Microgrid flow at hour ${r.hour}; battery ${mode}; solar ${f(r.solar_kw)} kilowatts" data-battery-mode="${mode}"`);
}
