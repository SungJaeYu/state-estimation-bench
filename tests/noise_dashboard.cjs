const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const src=fs.readFileSync(process.argv[2]||'out/noise/index.html','utf8').split('<script>')[1].split('</script>')[0];
const elements={};
function element(id){
  return elements[id]??={
    options:[], add(value){this.options.push(value);if(this.options.length===1)this.value=value.v},clientWidth:320,clientHeight:200,
    setAttribute(key,value){this[key]=value}, classList:{toggle(){}},dataset:{},
    firstElementChild:{},rows:[],children:[],querySelector(){return {focus(){},scrollIntoView(){}}},
    scrollIntoView(){}
  }
}
const ctx=vm.createContext({Option:class{constructor(label,v){this.label=label;this.v=v}},
  document:{getElementById:element,addEventListener(){},querySelector:element},ResizeObserver:class{observe(){}},clearInterval,setInterval});
const evaluate=s=>vm.runInContext(s,ctx);
const press=(key,index)=>elements[key].onclick({target:{closest:()=>({dataset:{id:index}})}});
const count=(key,token)=>elements[key].innerHTML.split(token).length-1;
evaluate(src);
for(const pool of ['shape','bounded']){
 elements[pool].onclick(); assert.equal(count('gallery','<svg'),16);
 for (const metric of ['position','velocity']){
  elements[metric].onclick();
  for(const w of [120,330]){
   elements.track.clientWidth=w; elements.delta.clientWidth=w;
   for(let m=0;m<16;m++){
    press('gallery',m);
    const pp=evaluate('byPath[m].map(a=>a.p)');
    assert.equal(pp.length,pool==='shape'?6:2);
    for(const p of pp){
      press('noiseList',p);
      for(let step=0;step<=50;step+=25)elements.time.oninput({target:{value:step}});
      elements.end.onclick();
      for(let k of [1,4,11,17]){elements.compare.onchange({target:{value:k}});for(const key of ['track','delta','vectors','ranking','conditions','common']){
         assert.doesNotMatch(elements[key].innerHTML,/NaN|undefined|Infinity/);
         assert.ok(elements[key].innerHTML.length>40);
      }}
      assert.equal(count('ranking','<button'),18);
    }
   }
  }
  elements.cpu.onclick();
  for(let i=0;i<16;i++){
    elements.heatMethod.onchange({target:{value:i}});press('heat',i*18+3);press('noiseKey',17);
    assert.equal(count('heat','<button'),288);assert.equal(count('conditions','<tr'),16);
    for(const value of ['path','profile','all']){elements.basis.value=value;elements.basis.onchange();
      assert.equal(count('ranking','<button'),16);
      for(const key of ['heat','ranking','conditions'])assert.doesNotMatch(elements[key].innerHTML,/NaN|undefined|Infinity|Astra/);
    }
  }
  elements.paired.onclick();
 }
}
console.log('Verified both pools, 2 metrics, all paired paths & noises, 120+330px SVG, all heatmap selectors and ranking subgroups');
const csv = fs.readFileSync('results/noise/summary.csv','utf8').trim().split('\n').slice(1).map(row=>row.split(','));
for(const pool of ['shape','bounded']){
  elements[pool].onclick();
  const filename=pool==='shape'?'grid_summary.csv':'bounded_grid_summary.csv';
  const cpuRows=fs.readFileSync('results/noise/'+filename,'utf8').trim().split('\n').slice(1).map(s=>s.split(',')).filter(r=>r[0]==='all');
  for(const [idx,key] of ['position','velocity'].entries()){
    elements[key].onclick();
    const paired=evaluate('pairedScore(cases).map(r=>[methods[r.k],r.v])');
    const classical=evaluate('cpuScore(matrix).map(r=>[names[r.k],r.v])');
    for(const [name,err] of paired){
      const row=csv.find(r=>r[0]===pool&&r[1]==='all'&&r[3]===name);
      assert(Math.abs(err-Number(row[5+idx]))<1e-6);
    }
    for(const [name,err] of classical){
      const row=cpuRows.find(r=>r[2]===name);
      assert(Math.abs(err-Number(row[4+idx]))<1e-6);
    }
  }
}
console.log('Verified RMSE in all four independently computed leaderboards against archived CSV.');
