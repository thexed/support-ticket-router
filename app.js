'use strict';
const el=id=>document.getElementById(id), pct=(x)=>x===null?'—':(100*x).toFixed(1)+'%';
let serial=0, editedThreshold=false;
function node(tag,text){const item=document.createElement(tag);if(text!==undefined)item.textContent=text;return item;}
async function api(path,body){
  const r=await fetch(path,body===undefined?undefined:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data=await r.json();
  if(!r.ok)throw Error(data.error||(typeof data.detail==='string'?data.detail:'Invalid request.'));
  return data;
}
function slider(){el('thresholdValue').textContent=pct(Number(el('threshold').value)/100);}
function evaluate(metrics){
  const held=metrics.test_policy;
  el('evaluation').textContent='Macro-F1 '+pct(metrics.baseline.macro_f1)+' · Default threshold '+pct(held.threshold)+' · Coverage '+pct(held.coverage)+' · Accuracy among routed tickets '+pct(held.routed_accuracy)+'.';
  const table=node('table'), head=node('thead'), headings=node('tr'), body=node('tbody');
  for(const label of ['Threshold','Auto-routed','Review','Coverage','Routed accuracy']){
    const th=node('th',label);th.scope='col';headings.append(th);
  }
  head.append(headings);table.append(head,body);
  for(const item of metrics.test_threshold_sweep){
    const row=node('tr');
    for(const value of [pct(item.threshold),item.auto_routed,item.reviewed,pct(item.coverage),pct(item.routed_accuracy)])row.append(node('td',value));
    body.append(row);
  }
  el('sweep').replaceChildren(table);
}
el('threshold').oninput=()=>{editedThreshold=true;slider();};
el('threshold').onchange=()=>{if(el('text').value.trim())el('form').requestSubmit();};
el('form').onsubmit=async event=>{
  event.preventDefault();const request=++serial;
  el('submit').disabled=true;
  el('status').textContent='Scoring…';el('scores').replaceChildren();
  try{
    const result=await api('/api/route',{text:el('text').value,threshold:Number(el('threshold').value)/100});
    if(request!==serial)return;
    const decision=result.decision==='auto_route'?'Auto-route':'Manual review';
    el('status').textContent=decision+(result.label?' · '+result.label:'')+' · '+result.reason;
    for(const item of result.probabilities.sort((a,b)=>b.score-a.score)){
      const line=node('div'),track=node('div'),fill=node('div');
      line.className='score';track.className='track';fill.style.width=pct(item.score);
      track.append(fill);line.append(node('span',item.label),node('strong',pct(item.score)),track);
      el('scores').append(line);
    }
  }catch(error){if(request===serial)el('status').textContent=error.message;}
  finally{if(request===serial)el('submit').disabled=false;}
};
slider();
api('/api/meta').then(data=>{
  if(!editedThreshold){el('threshold').value=Math.round(data.threshold*100);slider();}
  for(const example of data.examples){
    const button=node('button',example);button.type='button';
    button.onclick=()=>{el('text').value=example;el('form').requestSubmit();};
    el('examples').append(button);
  }
  evaluate(data.metrics);
}).catch(error=>{el('evaluation').textContent=error.message;});
