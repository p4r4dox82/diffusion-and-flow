// Browser inference for exported learned velocity fields; no analytic velocity substitution.
import { canonical, random, normal, lookup, PARTICLES, STEPS, schedule as noiseSchedule } from './scoreSimulation.js';
export { STEPS };
export const FLOW_GRID=385;

export function compileVelocity(raw, condition) {
  const c = canonical(condition);
  if (c.length !== 5 || !c.every(Number.isFinite) || c[2] <= 0 || c[3] <= 0 || c[4] <= 0 || c[4] >= 1) throw Error('유효한 혼합 분포를 지정해 주세요.');
  if (raw.conditioned) {
    const d = raw.domain;
    if (c.slice(0,2).some(x=>x<d.mean_min-1e-6||x>d.mean_max+1e-6) || c.slice(2,4).some(x=>x<d.variance_min-1e-6||x>d.variance_max+1e-6) || c[4]<d.weight_min-1e-6||c[4]>d.weight_max+1e-6) throw Error('학습 범위 안의 분포를 지정해 주세요.');
  } else if (c.some((v,i)=>Math.abs(v-canonical(raw.condition)[i])>1e-5)) throw Error('이 Reflow 체크포인트는 저장된 목표 분포에서만 사용할 수 있습니다.');
  const features = raw.conditioned ? [c[0],c[1],Math.log(c[2]),Math.log(c[3]),c[4]].map((v,i)=>2*(v-raw.low[i])/(raw.high[i]-raw.low[i])-1) : [];
  const layers = raw.layers.map(l=>({rows:l.weight.length,cols:l.weight[0].length,w:Float64Array.from(l.weight.flat()),b:Float64Array.from(l.bias)}));
  return {raw,c,features,layers};
}

export function flowClock(model,time) {
  const cosine=model.raw.timeProgression==='cosine';
  const progress=cosine?Math.sin(Math.PI*time/2)**2:time;
  const derivative=cosine?Math.PI/2*Math.sin(Math.PI*time):1;
  return {time:progress*(model.raw.generationEnd??1),rate:derivative*(model.raw.generationEnd??1)};
}
export function flowKernel(model,time) {
  return model.raw.pathFamily ? noiseSchedule(model,1-flowClock(model,time).time) : null;
}
export function flowTimeEnd(models) {
  return 1-Math.max(0,...models.map(m=>m.raw.epsilon||0));
}

export function velocityEvaluator(model, time) {
  const clock=flowClock(model,time),kernel=flowKernel(model,time);
  const inputScale=kernel?Math.sqrt(kernel.alpha**2+kernel.sigma**2):(model.raw.inputScale??1);
  const outputScale=kernel?(model.raw.pathFamily==='vp'?.5*kernel.beta/kernel.sigma:.5*kernel.g2/kernel.sigma):(model.raw.outputScale??1);
  const offsetScale=model.raw.pathFamily==='vp'?.5*kernel.beta:0;
  const phases=model.raw.frequencies.map(f=>2*Math.PI*clock.time*f);
  const features=[0,clock.time,...phases.map(Math.sin),...phases.map(Math.cos),...model.features];
  const layers=model.layers, first=layers[0], constant=new Float64Array(first.rows), buffers=layers.map(l=>new Float64Array(l.rows));
  for(let j=0;j<first.rows;j++){let v=first.b[j];for(let k=1;k<first.cols;k++)v+=first.w[j*first.cols+k]*features[k];constant[j]=v;}
  return x=>{
    let values=buffers[0];
    for(let j=0;j<first.rows;j++){const v=constant[j]+first.w[j*first.cols]*x/inputScale;values[j]=v/(1+Math.exp(-v));}
    for(let li=1;li<layers.length;li++){const l=layers[li],out=buffers[li];for(let j=0;j<l.rows;j++){let v=l.b[j],off=j*l.cols;for(let k=0;k<l.cols;k++)v+=l.w[off+k]*values[k];out[j]=li===layers.length-1?v:v/(1+Math.exp(-v));}values=out;}
    return clock.rate*(offsetScale*x+outputScale*values[0]);
  };
}

export function makeVelocityTable(model, time, grid=FLOW_GRID) {
  const c=model.c,kernel=flowKernel(model,time);
  if(model.raw.inputScale){
    const progress=flowClock(model,time).time;
    const spread=8*Math.sqrt(((1-progress)*(model.raw.priorStd??1))**2+progress**2*Math.max(c[2],c[3]));
    const lo=Math.min(0,progress*c[0],progress*c[1])-spread,hi=Math.max(0,progress*c[0],progress*c[1])+spread;
    const evaluate=velocityEvaluator(model,time),values=Float32Array.from({length:grid},(_,i)=>evaluate(lo+(hi-lo)*i/(grid-1)));
    return {lo,hi,values};
  }
  const spread=kernel?8*Math.sqrt(kernel.alpha**2*Math.max(c[2],c[3])+kernel.sigma**2):8*Math.max(model.raw.priorStd??1,Math.sqrt(c[2]),Math.sqrt(c[3]));
  const lo=kernel?Math.min(kernel.alpha*c[0],kernel.alpha*c[1])-spread:Math.min(0,c[0],c[1])-spread;
  const hi=kernel?Math.max(kernel.alpha*c[0],kernel.alpha*c[1])+spread:Math.max(0,c[0],c[1])+spread;
  const evaluate=velocityEvaluator(model,time), values=new Float32Array(grid);
  for(let i=0;i<grid;i++)values[i]=evaluate(lo+(hi-lo)*i/(grid-1));
  return {lo,hi,values};
}

const colors=['#477c60','#a47940','#4277ac','#9563a4','#bf526a'];
export function simulateFlow(tables, models, seed, particles=PARTICLES, steps=STEPS) {
  const frames=steps+1, states=new Float32Array(models.length*frames*particles), times=Float64Array.from({length:frames},(_,i)=>flowTimeEnd(models)*i/steps);
  const rng=random(seed), z=Float64Array.from({length:particles},()=>normal(rng)), dt=flowTimeEnd(models)/steps;
  for(let method=0;method<models.length;method++){
    const x=Float64Array.from(z,v=>v*(models[method].raw.priorStd??1));states.set(x,method*frames*particles);
    for(let f=0;f<steps;f++){
      for(let j=0;j<particles;j++){
        const v=lookup(tables[method][f],x[j]), proposed=x[j]+dt*v;
        x[j]+=dt*.5*(v+lookup(tables[method][f+1],proposed));
        if(!Number.isFinite(x[j])||Math.abs(x[j])>1e6)throw Error('수치 적분이 불안정합니다. 목표 분포 설정을 확인해 주세요.');
      }
      states.set(x,(method*frames+f+1)*particles);
    }
  }
  const sorted=Array.from(z,(_,i)=>i).sort((a,b)=>z[a]-z[b]);
  const traces=Array.from({length:64},(_,i)=>sorted[Math.round(i*(particles-1)/63)]);
  return {states,times,particles,frames,traces,seed,condition:models[0].c,timeSymbol:models.some(m=>m.raw.pathFamily&&!m.raw.generationEnd)?'u':'s',timeLabel:models.some(m=>m.raw.pathFamily&&!m.raw.generationEnd)?'생성 시간 u = 1 − τ':'생성 시간 s · 노이즈 0 → 데이터 1',methods:models.map((m,i)=>({id:m.raw.id,round:m.raw.round??0,label:m.raw.label,color:colors[i%colors.length],earlyZoom:m.raw.pathFamily==='ve'||(m.raw.priorStd??1)>2,priorStd:m.raw.priorStd??1,trainingSteps:m.raw.steps}))};
}
