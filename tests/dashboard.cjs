// Optional Node smoke test of the data, event handlers and SVG paths without a browser.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const src=fs.readFileSync('out/index.html','utf8').split('<script>')[1].split('</script>')[0];
const elements={};
function element(id){
  return elements[id]??={
    options:[], add(value){this.options.push(value)}, clientWidth:300,clientHeight:221,
    setAttribute(key,value){this[key]=value}, classList:{toggle(){}},
    firstElementChild:{},rows:[],children:[],querySelector(){return {focus(){}}},
    scrollIntoView(){}
  }
}
const ctx=vm.createContext({Option:class{constructor(label,v){this.label=label;this.v=v}},
  document:{getElementById:element,querySelector:element},ResizeObserver:class{observe(){}}});
vm.runInContext(src,ctx);
const sets=['all','presets','stress','without_burst'];
const csv=fs.readFileSync('results/summary.csv','utf8').trim().split('\n').slice(1).map(r=>r.split(','));
for(let j=0;j<sets.length;j++){
  const button={dataset:{set:String(j)}};
  elements.scope.onclick({target:{closest:()=>button}});
  assert.equal(elements.scenario.options.length,[32,20,12,30][j]);
  for(const [metric,col] of [['position',3],['velocity',4]]){
    elements[metric].onclick();
    for(const row of csv.filter(r=>r[0]===sets[j])){
      const v=vm.runInContext('rmse('+JSON.stringify(row[1])+')',ctx);
      assert.ok(Math.abs(v-Number(row[col]))<1e-6);
      if(row[1]==='Astra Direct')continue;
      elements.compare.onchange({target:{value:row[1]}});
      for(const w of [136,360]){
        elements.track.clientWidth=w; elements.delta.clientWidth=w;
        for(let i=0;i<elements.scenario.options.length;i++){
          elements.scenario.onchange({target:{value:i}});
          for(const key of ['track','delta']){
            assert.match(elements[key].innerHTML,/circle/);
            assert.doesNotMatch(elements[key].innerHTML,/NaN|Infinity|undefined/);
          }
        }
      }
    }
  }
}
console.log('Dashboard matches 4 groups × 18 estimators × 2 metrics. SVG checks passed.');
