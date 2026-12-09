// Learned conditional score inference and 1D numerical sampling. No analytic-score substitution.
export const PARTICLES=2048, STEPS=320, GRID=193;
export function canonical(c) {
  if(c[0]>c[1] || (c[0]===c[1]&&c[2]>c[3]))return [c[1],c[0],c[3],c[2],1-c[4]];
  return [...c];
}
export function compileModel(raw,condition) {
  const c=canonical(condition),features=[c[0],c[1],Math.log(c[2]),Math.log(c[3]),c[4]].map((v,i)=>2*(v-raw.low[i])/(raw.high[i]-raw.low[i])-1);
  const layers=raw.layers.map(l=>({rows:l.weight.length,cols:l.weight[0].length,w:Float64Array.from(l.weight.flat()),b:Float64Array.from(l.bias)}));
  return {raw,c,features,layers};
}
export function schedule(model,tau) {
  const d=model.raw.diffusion;
  if(model.raw.kind==='vp') {const b=d.beta_min+(d.beta_max-d.beta_min)*tau,A=d.beta_min*tau+.5*(d.beta_max-d.beta_min)*tau*tau,alpha=Math.exp(-A/2);return {alpha,sigma:Math.sqrt(-Math.expm1(-A)),g2:b,beta:b};}
  const logR=Math.log(d.sigma_max/d.sigma_min),s2=d.sigma_min**2*Math.expm1(2*logR*tau);
  return {alpha:1,sigma:Math.sqrt(s2),g2:2*logR*d.sigma_min**2*Math.exp(2*logR*tau),beta:0};
}
export function evaluator(model,tau) {
  const {alpha,sigma}=schedule(model,tau),scale=Math.sqrt(alpha*alpha+sigma*sigma);
  const phases=model.raw.frequencies.map(f=>2*Math.PI*tau*f);
  const features=[0,tau,...phases.map(Math.sin),...phases.map(Math.cos),...model.features];
  const layers=model.layers,first=layers[0],constant=new Float64Array(first.rows);
  for(let j=0;j<first.rows;j++){let v=first.b[j];for(let k=1;k<first.cols;k++)v+=first.w[j*first.cols+k]*features[k];constant[j]=v;}
  const buffers=layers.map(l=>new Float64Array(l.rows));
  return x=>{
    let values=buffers[0];for(let j=0;j<first.rows;j++){const v=constant[j]+first.w[j*first.cols]*x/scale;values[j]=v/(1+Math.exp(-v));}
    for(let li=1;li<layers.length;li++) {const l=layers[li],out=buffers[li];for(let j=0;j<l.rows;j++){let v=l.b[j],off=j*l.cols;for(let k=0;k<l.cols;k++)v+=l.w[off+k]*values[k];out[j]=li===layers.length-1?v:v/(1+Math.exp(-v));}values=out;}
    return -values[0]/sigma;
  };
}
export function makeTable(model,tau,grid=GRID) {
  const s=schedule(model,tau),c=model.c;
  const spread=8*Math.sqrt(s.alpha*s.alpha*Math.max(c[2],c[3])+s.sigma*s.sigma);
  const lo=Math.min(s.alpha*c[0],s.alpha*c[1])-spread,hi=Math.max(s.alpha*c[0],s.alpha*c[1])+spread;
  const score=evaluator(model,tau),values=new Float32Array(grid);
  for(let i=0;i<grid;i++)values[i]=score(lo+(hi-lo)*i/(grid-1));
  return {lo,hi,values,...s};
}
export function lookup(table,x) {
  const p=(x-table.lo)/(table.hi-table.lo)*(table.values.length-1),i=Math.max(0,Math.min(table.values.length-2,Math.floor(p))),f=p-i;
  return table.values[i]*(1-f)+table.values[i+1]*f;
}
export function random(seed) {
  let state=seed>>>0;
  return ()=>{state=(state+0x6D2B79F5)|0;let n=Math.imul(state^(state>>>15),1|state);n^=n+Math.imul(n^(n>>>7),61|n);return ((n^(n>>>14))>>>0)/4294967296;};
}
export function normal(rng) {return Math.sqrt(-2*Math.log(Math.max(rng(),1e-12)))*Math.cos(2*Math.PI*rng());}
export function simulate(tables,models,seed,particles=PARTICLES,steps=STEPS,eta=.5) {
  if(!Number.isFinite(eta)||eta<0||eta>1)throw Error("η는 0~1 범위여야 합니다.");
  const frames=steps+1,states=new Float32Array(6*frames*particles),times=Float64Array.from({length:frames},(_,i)=>(1-Math.max(models[0].raw.epsilon,models[1].raw.epsilon))*i/steps);
  const rng=random(seed),z=Float64Array.from({length:particles},()=>normal(rng));
  for(let kind=0;kind<2;kind++){
    const model=models[kind],d=model.raw.diffusion,prior=kind===0?1:Math.sqrt(d.sigma_max**2-d.sigma_min**2),noise=random(seed^0x9e3779b9);
    const sde=Float64Array.from(z,v=>v*prior),ode=sde.slice();
    for(let method=0;method<2;method++)states.set(method===0?sde:ode,((kind*2+method)*frames)*particles);
    for(let f=0;f<steps;f++){
      const dt=times[f+1]-times[f],a=tables[kind][f],b=tables[kind][f+1],noiseScale=Math.sqrt(a.g2*dt);
      for(let j=0;j<particles;j++) {
        const x=sde[j];sde[j]=x+dt*(.5*a.beta*x+a.g2*lookup(a,x))+noiseScale*normal(noise);
        const y=ode[j],v=.5*a.beta*y+.5*a.g2*lookup(a,y),proposal=y+dt*v;
        ode[j]=y+.5*dt*(v+.5*b.beta*proposal+.5*b.g2*lookup(b,proposal));
        if(!Number.isFinite(sde[j])||!Number.isFinite(ode[j]))throw Error('수치 적분이 불안정합니다. 분포 설정을 바꿔 다시 계산해 주세요.');
      }
      states.set(sde,((kind*2)*frames+f+1)*particles);states.set(ode,((kind*2+1)*frames+f+1)*particles);
    }
  }
  for(let kind=0;kind<2;kind++){
    const offset=(4+kind)*frames*particles;
    if(eta===0||eta===1){const source=(kind*2+(eta===0?1:0))*frames*particles;states.set(states.subarray(source,source+frames*particles),offset);continue;}
    const prior=kind===0?1:Math.sqrt(models[kind].raw.diffusion.sigma_max**2-models[kind].raw.diffusion.sigma_min**2);
    const x=Float64Array.from(z,v=>v*prior),noise=random(seed^0x9e3779b9),coefficient=.5*(1+eta*eta);states.set(x,offset);
    for(let f=0;f<steps;f++){
      const dt=times[f+1]-times[f],a=tables[kind][f],noiseScale=eta*Math.sqrt(a.g2*dt);
      for(let j=0;j<particles;j++){
        const y=x[j];x[j]=y+dt*(.5*a.beta*y+coefficient*a.g2*lookup(a,y))+noiseScale*normal(noise);
        if(!Number.isFinite(x[j]))throw Error('η 샘플러의 적분이 불안정합니다.');
      }
      states.set(x,offset+(f+1)*particles);
    }
  }
  const sorted=Array.from(z,(_,i)=>i).sort((a,b)=>z[a]-z[b]);
  const traces=Array.from({length:64},(_,i)=>sorted[Math.round(i*(particles-1)/63)]);
  return {states,times,particles,frames,traces,seed,condition:models[0].c,eta,timeLabel:'생성 시간 u = 1 − τ',methods:[...models.flatMap((m,k)=>[{id:`${m.raw.kind}-sde`,label:`${m.raw.kind.toUpperCase()} Reverse SDE`,color:'#b84c42',earlyZoom:k===1},{id:`${m.raw.kind}-ode`,label:`${m.raw.kind.toUpperCase()} PF ODE`,color:'#4277ac',earlyZoom:k===1}]),...models.map((m,k)=>({id:`${m.raw.kind}-eta`,label:`${m.raw.kind.toUpperCase()} η = ${eta.toFixed(2)}`,color:'#9062a4',earlyZoom:k===1}))]};
}
export function targetDensity(x,c) {
  const g=(m,v)=>Math.exp(-.5*(x-m)**2/v)/Math.sqrt(2*Math.PI*v);
  return c[4]*g(c[0],c[2])+(1-c[4])*g(c[1],c[3]);
}
