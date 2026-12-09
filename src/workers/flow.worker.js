import {compileVelocity,makeVelocityTable,simulateFlow,flowTimeEnd,STEPS} from '../lib/flowSimulation.js';
let cachedKey='',cachedTables=null;
self.onmessage=({data})=>{
  const {id,raw,condition,seed}=data;
  try {
    const models=raw.map(m=>compileVelocity(m,condition));
    const key=JSON.stringify([models[0].c,raw.map(m=>m.sha256)]);
    if(key!==cachedKey){
      const tables=models.map(()=>[]),total=models.length*(STEPS+1);
      for(let k=0;k<models.length;k++)for(let i=0;i<=STEPS;i++){
        tables[k].push(makeVelocityTable(models[k],flowTimeEnd(models)*i/STEPS));
        if(i%40===0)self.postMessage({id,progress:Math.round(100*(k*(STEPS+1)+i)/total)});
      }
      cachedTables=tables;cachedKey=key;
    }
    const result=simulateFlow(cachedTables,models,seed);
    self.postMessage({id,result},[result.states.buffer,result.times.buffer]);
  }catch(error){self.postMessage({id,error:error.message});}
};
