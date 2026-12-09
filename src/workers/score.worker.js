import {compileModel,makeTable,simulate,STEPS} from '../lib/scoreSimulation.js';
let cachedKey='',cachedTables=null;
self.onmessage=async({data})=>{
  const {id,raw,condition,seed,eta=.5}=data;
  try {
    const models=raw.map(m=>compileModel(m,condition)),key=JSON.stringify(models[0].c);
    if(key!==cachedKey){
      const tables=[[],[]];
      for(let k=0;k<2;k++)for(let i=0;i<=STEPS;i++){
        const tau=1-(1-Math.max(...raw.map(m=>m.epsilon)))*i/STEPS;
        tables[k].push(makeTable(models[k],tau));
        if(i%40===0)self.postMessage({id,progress:Math.round(100*(k*(STEPS+1)+i)/(2*(STEPS+1)))});
      }
      cachedTables=tables;cachedKey=key;
    }
    const result=simulate(cachedTables,models,seed,undefined,undefined,eta);
    self.postMessage({id,result},[result.states.buffer,result.times.buffer]);
  }catch(e){self.postMessage({id,error:e.message});}
};
