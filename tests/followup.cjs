const vm=require('vm'),fs=require('fs'),assert=require('assert');
const src=fs.readFileSync('followup/explorer.html','utf8').split('<script>')[1].split('</script>')[0];
const current=JSON.parse(fs.readFileSync('out/followup/results/data.json','utf8'));
for(const data of [current]){
 const E={};
 function element(id){return E[id]??={innerHTML:'',textContent:'',querySelectorAll(){return []},querySelector(){return {focus(){}}}}}
 const ctx=vm.createContext({document:{getElementById:element}});
 const run=s=>vm.runInContext(s,ctx);
 run(src.replace('__DATA__',()=>JSON.stringify(data)));
 let i=0;
 function check(){
 for(const [id,x] of Object.entries(E)){
  for (const k of ['innerHTML','textContent'])assert.doesNotMatch(x[k],/undefined|NaN|Infinity|null/);
 }
 i++;
 }
 const click=(target,k,v)=>element(target).onclick({target:{closest(){return {dataset:{[k]:v}}}}});
 check();
 for(const s of run('Object.keys(specs)')){
  click('nav','k',s);
  for(const p of ['all','nominal','mixed']){
   click('profiles','p',p);
   if(element('content').hidden){check();continue}
   for(const k of run('Object.keys(metrics)')){
    element('metric').onchange({target:{value:k}});
    for (const method of run('unique(subset.map(r=>r.method))').slice(0,4).concat(['Astra Direct','Astra Forecast'])){
      element('methodA').onchange({target:{value:method}});check();
      for(const key of run('meta().keys')){
        click('chart','c',key);check();
      }
    }
   }
  }
 }
 for(const s of ['history','forecast']){
  click('nav','k',s);
  click('profiles','p','all');
  for (const level of run('meta().keys')){
   const method=run('a');
   const hit=data.windows.find(x=>x.study===s&&x.profile==='all'&&String(x.seconds)===level&&x.method===method);
   if(!hit)continue;
   element('more').onclick({target:{closest(){return {dataset:{seconds:level,path:hit.worst_path,group:hit.worst_condition}}}}});
   check();
   assert.equal(run('caseIndex'), Number(hit.worst_path));
   assert.equal(run('localProfile'),hit.worst_condition);
   assert.equal(run('key'),level);
   assert.ok(element('caseDetail').innerHTML.includes(run('word('+hit.max_m+',"position")')));
   for(const prof of ['nominal','mixed']){
    element('pathProfile').onchange({target:{value:prof}});
    for(let m=0;m<16;m++){
      element('pathChoice').onchange({target:{value:m}});check();
      assert.equal(run('caseIndex'),m);assert.ok(element('caseDetail').innerHTML.includes(data.pathData.labels[m]));
    }
   }
  }
 }
 console.log(i+' checks passed');
}
