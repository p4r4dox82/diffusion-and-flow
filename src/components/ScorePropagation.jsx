import { useEffect, useRef, useState } from 'react';
import { samples, bins, PropagationPlot } from './PropagationPlot.jsx';

const assets=`${import.meta.env.BASE_URL}score-models/`;
const defaults=[-3,3,.25,.25,.5];
const newSeed=()=>crypto.getRandomValues(new Uint32Array(1))[0];
function EarlyVE({run}) {
  const low=-65,high=65,frames=[0,.05,.1,.2].map(u=>Math.round(u/run.times.at(-1)*(run.frames-1))),curves=frames.map(f=>bins(samples(run,2,f),low,high,60)),max=Math.max(...curves.flat());
  const summary=frames.map(f=>{const x=samples(run,2,f),mean=x.reduce((a,b)=>a+b,0)/x.length;return {time:run.times[f],std:Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/x.length)};});
  return <div className="score-early"><span>VE 초반 분포 · u ≈ 0 / 0.05 / 0.1 / 0.2</span><svg viewBox="0 0 620 78" role="img" aria-label="VE 초반 reverse SDE 입자 histogram 네 시점 비교">{curves.map((curve,k)=><polyline key={k} points={curve.map((v,i)=>`${30+i*560/59},${62-v/(max||1)*50}`).join(' ')} fill="none" stroke={['#8195a4','#c99c54','#76a079','#bd6554'][k]} strokeWidth="1.3"/>)}<text x="20" y="77">−65</text><text x="300" y="77">0</text><text x="580" y="77">65</text></svg><div className="flow-plot-legend">{summary.map((item,k)=><span key={k}><i style={{background:['#8195a4','#c99c54','#76a079','#bd6554'][k]}}/>u ≈ {item.time.toFixed(2)} · 표본 표준편차 {item.std.toFixed(2)}</span>)}</div><p className="small">VE Reverse SDE의 고정된 네 시점입니다. 가로축은 위치 x, 세로축은 공통 배율의 histogram 밀도입니다. 아래 궤적 그래프의 축 확대와 별개로, 초기 분포가 실제로 좁아지는 정도를 보여줍니다.</p></div>;
}
export default function ScorePropagation() {
  const [raw,setRaw]=useState(null),[run,setRun]=useState(null),[busy,setBusy]=useState(false),[progress,setProgress]=useState(0),[error,setError]=useState('');
  const [eta,setEta]=useState(.5);
  const [draft,setDraft]=useState(defaults),[frame,setFrame]=useState(320),[highlight,setHighlight]=useState(false),[particle,setParticle]=useState(0),[editing,setEditing]=useState(false);
  const worker=useRef(null),request=useRef(0);
  const calculate=(models,condition,seed,selectedEta=eta)=>{
    const w=worker.current || new Worker(new URL('../workers/score.worker.js',import.meta.url),{type:'module'});worker.current=w;
    const id=++request.current;setBusy(true);setProgress(0);setError('');
    w.onmessage=({data})=>{if(data.id!==request.current)return;if(data.error){setError(data.error);setBusy(false);}else if(data.result){setRun(data.result);setFrame(data.result.frames-1);setParticle(data.result.traces[32]);setBusy(false);}else setProgress(data.progress);};
    w.onerror=()=>{setError('계산을 완료하지 못했습니다. 다시 샘플링해 주세요.');setBusy(false);};w.postMessage({id,raw:models,condition,seed,eta:selectedEta});
  };
  useEffect(()=>{const controller=new AbortController();Promise.all(['vp','ve'].map(async k=>{const r=await fetch(`${assets}${k}.json`,{signal:controller.signal});if(!r.ok)throw Error('모델을 불러오지 못했습니다.');return r.json();})).then(models=>{setRaw(models);calculate(models,defaults,31415);}).catch(e=>{if(e.name!=='AbortError')setError(e.message);});return()=>{controller.abort();worker.current?.terminate();};},[]);
  const update=(index,value)=>setDraft(c=>c.map((v,i)=>i===index?Number(value):v));
  const active=run?.condition||defaults;
  return <div className="score-experiment-layout"><div className="score-interactive">
    <div className="visual-heading"><strong>학습된 조건부 score로 직접 전파하기</strong><span>VP · VE 각 20,000 updates</span></div>
    <p className="small">1D mixture 전용 조건부 모델입니다. 브라우저에서 노이즈 예측 신경망을 실행해 Reverse SDE와 PF ODE를 계산합니다. 원래 고정 target 실험과 다른 모델이며, 설정 범위 안에서도 학습·적분 오차가 남습니다.</p>
    {error&&<p role="alert">{error}</p>}
    <div role="status" className="score-compute-status">{busy?`조건부 score 계산 중 · ${progress}%`:run?`${run.particles.toLocaleString()}개 입자 · 64개 궤적 표시 · seed ${run.seed}`:'모델을 불러오는 중…'}</div>
    {run&&<>
      <p className="small">현재 p_data: mean ({active[0].toFixed(2)}, {active[1].toFixed(2)}) · variance ({active[2].toFixed(2)}, {active[3].toFixed(2)}) · weight ({active[4].toFixed(2)}, {(1-active[4]).toFixed(2)})</p>
      <div aria-busy={busy} className={busy?'score-running':''}>{['VP','VE'].map((kind,k)=><section key={kind} className="score-method"><h4>{kind} · {k?'prior 표준편차 ≈ 20':'prior 표준편차 = 1'}</h4>{k===1&&<EarlyVE run={run}/>}<h5>Reverse SDE</h5><PropagationPlot run={run} method={k*2} frame={frame} highlight={highlight} particle={particle} onSelect={setParticle}/><h5>Probability Flow ODE</h5><PropagationPlot run={run} method={k*2+1} frame={frame} highlight={highlight} particle={particle} onSelect={setParticle}/><h5>η 샘플러 · η = {run.eta.toFixed(2)}</h5><PropagationPlot run={run} method={4+k} frame={frame} highlight={highlight} particle={particle} onSelect={setParticle}/></section>)}</div>
      <p className="small">각 VP·VE 안에서 SDE와 ODE는 같은 초기 입자와 score를 사용합니다. 표시한 64개 궤적 중 같은 입자 번호가 함께 강조됩니다. 기준 Reverse SDE와 0 &lt; η &lt; 1 샘플러는 Euler–Maruyama, PF ODE는 Heun으로 320 step 적분하며 τ = 0.001에서 멈춥니다. 계산을 빠르게 하기 위해 신경망 score를 시간별 1D 격자에서 평가한 뒤 선형 보간합니다. 점선은 최종 목표 밀도이며 현재 histogram과 구별합니다. η = 0과 1은 각각 기준 ODE·SDE 결과와 동일하게 표시합니다. 중간 η는 노이즈 계수 ηg와 score 보정 계수 (1+η²)/2를 함께 적용하며, 같은 seed에서는 같은 표준정규 Brownian 난수를 재사용합니다.</p>
    </>}
  </div>
    <div className="score-control-rail"><aside className="score-control-panel" aria-label="VP·VE 실험 조작">
      <p className="eyebrow">EXPERIMENT CONTROLS</p>
    <fieldset className="flow-path-options"><legend>확률성 η 조절</legend><label>η = {eta.toFixed(2)}<input type="range" aria-label="확률성 η" min="0" max="1" step="0.05" value={eta} onChange={e=>setEta(Number(e.target.value))}/></label><p className="small">0 = PF ODE · 1 = Reverse SDE<br/>현재 결과 η = {run?.eta.toFixed(2)??'계산 중'}</p><button disabled={!raw||busy} onClick={()=>calculate(raw,run?.condition||draft,run?.seed??31415)}>η 적용 · 다시 전파</button></fieldset>
    <div className="score-actions"><button disabled={!raw||busy} onClick={()=>calculate(raw,run?.condition||draft,newSeed())}>↻ Prior에서 다시 샘플링</button><label><input type="checkbox" checked={highlight} onChange={e=>setHighlight(e.target.checked)}/>입자 하나 강조</label><label><input type="checkbox" checked={editing} onChange={e=>setEditing(e.target.checked)}/>p_data 조절</label></div>
    {editing&&<fieldset className="score-target"><legend>두 Gaussian의 목표 분포</legend>
      <label>Weight 1 <output>{draft[4].toFixed(2)}</output><input type="range" aria-label="Weight 1" min="0.1" max="0.9" step="0.05" value={draft[4]} onChange={e=>update(4,e.target.value)}/><span>Weight 2 = {(1-draft[4]).toFixed(2)}</span></label>
      {[['Mean 1',0,-4,4,.1],['Mean 2',1,-4,4,.1],['Variance 1',2,.09,1.44,.01],['Variance 2',3,.09,1.44,.01]].map(([name,index,min,max,step])=><label key={name}>{name} <output>{draft[index].toFixed(2)}</output><input type="range" aria-label={name} min={min} max={max} step={step} value={draft[index]} onChange={e=>update(index,e.target.value)}/></label>)}
      <button disabled={!raw||busy} onClick={()=>calculate(raw,draft,run?.seed??31415)}>분포 적용 · 다시 전파</button><p className="small">Variance는 표준편차가 아닌 분산입니다. Mean −4~4 · Variance 0.09~1.44 · Weight 0.1~0.9. 적용하면 현재 초기 난수를 유지해 목표 분포의 영향만 비교합니다.</p>
    </fieldset>}
      {run&&<>
      <label className="timeline score-time">생성 시간<input type="range" min="0" max={run.frames-1} step="1" value={frame} onChange={e=>setFrame(Number(e.target.value))}/><output>u = {run.times[frame].toFixed(3)}</output></label>
      {highlight&&<div className="score-particle"><button onClick={()=>{const candidates=run.traces.filter(id=>id!==particle);setParticle(candidates[newSeed()%candidates.length]);}}>강조 입자 랜덤 변경</button><span>입자 {particle+1} · 나머지 경로 불투명도 0.2</span></div>}
      </>}
    </aside></div>
  </div>;
}
