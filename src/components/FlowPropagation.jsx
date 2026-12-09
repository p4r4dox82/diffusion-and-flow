import { useEffect, useMemo, useRef, useState } from 'react';
import { PropagationPlot } from './PropagationPlot.jsx';
import { STEPS } from '../lib/flowSimulation.js';
import MathFormula from './Math.jsx';
import { trajectoryLinearity } from '../lib/trajectoryMetrics.js';

const assets=`${import.meta.env.BASE_URL}flow-models/`;
const defaults=[-3,3,.25,.25,.5];
const newSeed=()=>crypto.getRandomValues(new Uint32Array(1))[0];
async function readAsset(file,signal) {const response=await fetch(`${assets}${file}`,{signal});if(!response.ok)throw Error('학습 모델을 불러오지 못했습니다. 새로고침해 주세요.');return response.json();}

export default function FlowPropagation({ variant='fm' }) {
  const reflow=variant==='reflow';
  const container=useRef(null),worker=useRef(null),request=useRef(0),controller=useRef(null);
  const [enabled,setEnabled]=useState(false),[raw,setRaw]=useState(null),[run,setRun]=useState(null),[manifest,setManifest]=useState(null),[preset,setPreset]=useState('custom');
  const [progressMode,setProgressMode]=useState('linear');
  const [combined,setCombined]=useState(false);
  const [visibleRounds,setVisibleRounds]=useState(null);
  const [pathIndex,setPathIndex]=useState(null),[path,setPath]=useState('vp');
  const [busy,setBusy]=useState(false),[progress,setProgress]=useState(0),[error,setError]=useState('');
  const [draft,setDraft]=useState(defaults),[frame,setFrame]=useState(STEPS),[highlight,setHighlight]=useState(false),[particle,setParticle]=useState(0),[editing,setEditing]=useState(false);
  const calculate=(models,condition,seed)=>{
    const w=worker.current||new Worker(new URL('../workers/flow.worker.js',import.meta.url),{type:'module'});worker.current=w;
    const id=++request.current;setBusy(true);setProgress(0);setError('');
    w.onmessage=({data})=>{
      if(data.id!==request.current)return;
      if(data.error){setError(data.error);setBusy(false);}
      else if(data.result){setRun(data.result);setFrame(data.result.frames-1);setParticle(data.result.traces[32]);setBusy(false);}
      else setProgress(data.progress);
    };
    w.onerror=()=>{setError('계산을 완료하지 못했습니다. 다시 샘플링해 주세요.');setBusy(false);};
    w.postMessage({id,raw:models,condition,seed});
  };
  const loadPath=async(index,id,condition,seed,mode=progressMode)=>{
    setBusy(true);setError('');setProgress(0);
    if(reflow)mode='linear'; // Identity clock: keep the teacher's trained time variable.
    try {
      const selected=index.paths.find(p=>p.id===id);
      if(!selected)throw Error('FM 경로를 찾지 못했습니다.');
      const data=await readAsset(selected.file,controller.current.signal);
      const sourceModels=!reflow&&['linear','cosine'].includes(id)?data.models.filter(m=>m.kind===id):data.models;
      const models=!reflow&&['vp','ve'].includes(id)?['linear','cosine'].map(mode=>({...data.models[0],id:`${id}-${mode}`,label:`${id.toUpperCase()} · ${mode==='linear'?'Linear':'Cos / Sin'}`,timeProgression:mode,generationEnd:1-data.models[0].epsilon,epsilon:0,sha256:`${data.models[0].sha256}:${mode}`})):sourceModels.map(m=>({...m,timeProgression:mode,sha256:`${m.sha256}:${mode}`}));
      setProgressMode(mode);setRaw(models);setPath(id);setRun(null);calculate(models,condition,seed);
    }catch(e){if(e.name!=='AbortError'){setError(e.message);setBusy(false);}}
  };
  const loadPreset=async(index,id,seed=31415)=>{
    setBusy(true);setError('');setProgress(0);
    try {
      const selected=index.presets.find(p=>p.id===id);
      if(!selected)throw Error('목표 분포를 찾지 못했습니다.');
      const data=await readAsset(selected.file,controller.current.signal);
      setRaw(data.models);setDraft(data.condition);setPreset(id);calculate(data.models,data.condition,seed);
    }catch(e){if(e.name!=='AbortError'){setError(e.message);setBusy(false);}}
  };
  useEffect(()=>{
    const observer=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){setEnabled(true);observer.disconnect();}},{rootMargin:'350px'});
    observer.observe(container.current);return()=>observer.disconnect();
  },[]);
  useEffect(()=>{
    if(!enabled)return;
    const abort=new AbortController();controller.current=abort;
    setBusy(true);
    readAsset(reflow?'reflow-paths.json':'fm-paths.json',abort.signal).then(data=>{
      if(data.paths){const index=reflow?{...data,default:data.default||'cosine',paths:data.paths.filter(p=>['linear','cosine','vp','ve'].includes(p.id))}:{...data,default:'vp',paths:data.paths.filter(p=>['vp','ve','linear','cosine'].includes(p.id))};setPathIndex(index);return loadPath(index,index.default,defaults,31415);}
      if(reflow&&!data.models){setManifest(data);return loadPreset(data,data.default);}
      setRaw(data.models);calculate(data.models,defaults,31415);
    }).catch(e=>{if(e.name!=='AbortError'){setError(e.message);setBusy(false);}});
    return()=>{abort.abort();worker.current?.terminate();worker.current=null;request.current++;};
  },[enabled,reflow]);
  const update=(index,value)=>setDraft(c=>c.map((v,i)=>i===index?Number(value):v));
  const linearity=useMemo(()=>reflow&&highlight&&run?run.methods.map((_,i)=>trajectoryLinearity(run,i,particle)):null,[reflow,highlight,run,particle]);
  const metric=i=>linearity&&<span className="flow-linearity" title="전체 생성 시간에서 시작점과 끝점을 일정 속도로 잇는 직선과의 오차">RMSE {linearity[i].rmse.toFixed(4)}</span>;
  const availableRounds=(run?.methods||raw||[]).map((m,i)=>({index:i,round:m.round??i})).filter(m=>!reflow||[0,1,3,5,10].includes(m.round));
  const selectedRounds=visibleRounds??availableRounds.map(m=>m.round);
  const visibleIndices=availableRounds.filter(m=>selectedRounds.includes(m.round)).map(m=>m.index);
  const active=run?.condition||draft;
  const label=reflow?'Reflow':'Flow Matching';
  const continuous=raw?raw.every(model=>model.conditioned):!reflow;
  const family=!reflow?raw?.[0]?.pathFamily:null;
  const pathLabel=pathIndex?.paths.find(p=>p.id===path)?.label||'VP · VE · Linear / Cosine';
  return <div ref={container} className="score-experiment-layout flow-experiment-layout"><div className="score-interactive">
    <div className="visual-heading"><strong>{reflow?'Teacher와 Reflow 결과를 직접 전파하기':'학습된 Flow Matching으로 직접 전파하기'}</strong><span>{reflow?(continuous?`${pathLabel} FM teacher · Reflow 1·3·5·10회`:'저장된 target별 Teacher · Reflow'):`조건부 ${pathLabel}`}</span></div>
    <p className="small">{reflow?(continuous?'선택한 FM teacher와 그 teacher에서 순차 학습한 Reflow 1·3·5·10회 결과입니다. 모든 모델은 같은 목표 분포와 초기 입자에서 출발합니다. Linear·Cos/Sin은 학습 시간 s = 0 → 1을 그대로 사용합니다. VP·VE teacher의 u = 0 → 0.999는 공통 진행률 s = 0 → 1에 맞추며 속도에도 시간 미분 계수를 적용합니다. 별도의 Cos/Sin 시간 변환은 적용하지 않습니다. 학생은 각 teacher의 endpoint pair를 선형 연결해 학습했습니다.':'실제로 학습된 고정 target 모델입니다. 선택한 목표 분포 안에서 teacher와 각 Reflow 모델이 같은 초기 입자로 출발합니다.'):family?`${family.toUpperCase()} 확산 경로에서 학습한 같은 FM 모델에 Linear와 Cos/Sin 시간 진행을 적용한 비교입니다. Linear는 u = 0.999s, Cos/Sin은 u = 0.999 sin²(πs/2)로 진행합니다. 속도에도 du/ds를 곱해 적분하며, 두 개의 별도 학습 모델은 아닙니다.`:`노이즈와 데이터를 ${path==='cosine'?'Cosine/Sine':'선형'} 보간하는 경로에서 20,000 updates 학습한 조건부 velocity 모델입니다. VP·VE 그래프의 Linear·Cos/Sin 시간 진행과는 다른 학습 경로입니다.`}</p>
    {reflow&&<div className="flow-rmse-explanation"><h4>RMSE · 일정 속도 직선과의 차이</h4><p className="small">각 입자의 실제 궤적 x(s)를 그 입자 자신의 시작점과 끝점을 일정 속도로 잇는 기준 직선 ℓ(s)와 비교합니다. 전체 생성 구간의 위치 차이를 제곱 평균한 뒤 제곱근을 취합니다.</p><MathFormula block tex={String.raw`\ell(s)=x(0)+s[x(1)-x(0)],\qquad \mathrm{RMSE}=\sqrt{\int_0^1\lvert x(s)-\ell(s)\rvert^2\,\mathrm ds}`} label="s는 0부터 1까지 정규화한 생성 진행률입니다. 화면에서는 저장된 프레임에 사다리꼴 적분을 적용합니다."/><p className="small">단위는 위치 x와 같습니다. 0에 가까울수록 일정 속도의 직선 이동에 가깝습니다. 목표 분포와의 오차를 측정하는 지표는 아닙니다. <strong>‘입자 하나 강조’를 켜면 각 모델 이름 옆에 선택한 입자의 RMSE가 표시됩니다.</strong> 시간 슬라이더와 관계없이 전체 궤적을 평가합니다.</p></div>}
    {error&&<p role="alert">{error}</p>}
    <div role="status" className="score-compute-status">{busy?`${label} 계산 중 · ${progress}%`:run?`${run.particles.toLocaleString()}개 입자 · 64개 궤적 표시 · seed ${run.seed}`:'학습 모델을 불러오는 중…'}</div>
    {run&&<>
      <p className="small">현재 p_data: mean ({active[0].toFixed(2)}, {active[1].toFixed(2)}) · variance ({active[2].toFixed(2)}, {active[3].toFixed(2)}) · weight ({active[4].toFixed(2)}, {(1-active[4]).toFixed(2)})</p>
      <div aria-busy={busy} className={busy?'score-running':''}>{reflow&&combined?(visibleIndices.length?<section className="score-method"><h4>Teacher · Reflow 한 그래프에서 비교</h4><div className="flow-plot-legend">{run.methods.map((m,i)=>visibleIndices.includes(i)&&<span key={m.id}><i style={{background:m.color}}/>{m.label}{metric(i)}</span>)}</div><PropagationPlot run={run} methods={run.methods.map((_,i)=>i).filter(i=>visibleIndices.includes(i))} frame={frame} highlight={highlight} particle={particle} onSelect={setParticle}/></section>:<p className="small">비교할 회차를 하나 이상 선택해 주세요.</p>):run.methods.map((method,i)=>reflow&&!visibleIndices.includes(i)?null:<section className="score-method" key={method.id}><h4>{method.label}{metric(i)}</h4><p className="small">학습 {method.trainingSteps.toLocaleString()} updates · Heun 320 step · prior 표준편차 {method.priorStd.toFixed(2)}</p><PropagationPlot run={run} method={i} frame={frame} highlight={highlight} particle={particle} onSelect={setParticle}/></section>)}</div>
      {linearity&&<p className="small flow-linearity-note">입자 {particle+1}의 전체 궤적을 x_line(s) = x_start + s(x_end − x_start)와 비교합니다. RMSE는 기준 직선과의 위치 차이를 전체 시간에 걸쳐 제곱 평균한 뒤 제곱근을 취한 값입니다. 위치 x 단위이며, 0에 가까울수록 일정 속도의 선형 함수에 가깝습니다. 시간 슬라이더와 관계없이 전체 생성 구간을 평가합니다.</p>}
      <p className="small">같은 입자 번호가 모든 그래프에서 함께 강조됩니다. 점선은 최종 목표 밀도이며, histogram은 현재 시각의 표본 분포입니다. 생성 시간은 {run.timeSymbol||'s'} = 0 → {run.times.at(-1).toFixed(3)}입니다. ODE는 결정적이므로 같은 seed와 설정에서는 같은 결과가 나옵니다. 브라우저에서는 학습된 velocity를 시간별 1D 격자에서 평가하고 선형 보간해 Heun으로 적분합니다.</p>
      {family&&<p className="small">VP는 N(0,1), VE는 표준편차 약 20의 Gaussian에서 시작합니다. 두 prior는 각 확산 경로의 종단 분포에 대한 근사입니다. 두 그래프의 공통 진행률은 s = 0 → 1이고, 원래 확산 시간 τ = 0.001에서 멈춥니다. 같은 확산 경로의 시간 진행만 바꾸므로 이상적인 적분에서 최종 분포는 같습니다. VP와 VE는 같은 표준정규 난수를 사용해도 실제 시작 위치의 스케일이 다르고, 중간 분포도 같다고 전제하지 않습니다.</p>}
      {reflow&&path==='ve'&&<p className="small">현재 VE 체크포인트에서는 Reflow를 반복하면서 최종 분포가 teacher보다 넓어지는 학습 오차가 관찰됩니다. 회차별 histogram과 목표 밀도를 함께 비교해 주세요.</p>}
      {reflow&&<p className="small">Reflow의 학습 목표는 teacher의 도착점 분포입니다. 점선의 실제 target과 완전히 일치하거나, Reflow 횟수가 늘수록 품질이 항상 좋아지는 것은 아닙니다.</p>}
    </>}
  </div><div className="score-control-rail"><aside className="score-control-panel" aria-label={`${label} 실험 조작`}>
    <p className="eyebrow">EXPERIMENT CONTROLS</p>
    {pathIndex&&<fieldset className="flow-path-options"><legend>{reflow?'Reflow teacher 경로':'Flow Matching 경로'}</legend><div className="segmented" role="group" aria-label={reflow?'Reflow teacher 경로 선택':'FM 경로 선택'}>{pathIndex.paths.map(choice=><button key={choice.id} type="button" aria-pressed={path===choice.id} disabled={busy} onClick={()=>loadPath(pathIndex,choice.id,run?.condition||draft,run?.seed??31415)}>{choice.label}</button>)}</div><p className="small">경로를 바꿔도 target과 초기 seed를 유지합니다.{reflow?' Teacher의 학습 시간에 맞춰 비교합니다.':''}</p></fieldset>}
    {reflow&&<button className="flow-combine-button" type="button" aria-pressed={combined} onClick={()=>setCombined(v=>!v)}>한 그래프에서 비교{combined?' · 켜짐':''}</button>}
    {reflow&&<fieldset className="flow-path-options"><legend>비교할 회차</legend>{[0,1,3,5,10].map(r=>{const available=availableRounds.some(m=>m.round===r);return <label key={r}><input type="checkbox" disabled={!available} checked={available&&selectedRounds.includes(r)} onChange={()=>setVisibleRounds(v=>{const current=v??availableRounds.map(m=>m.round);return current.includes(r)?current.filter(x=>x!==r):[...current,r];})}/>{r===0?'Teacher':`Reflow ${r}회`}{!available?' · 결과 없음':''}</label>;})}</fieldset>}

    <div className="score-actions"><button disabled={!raw||busy} onClick={()=>calculate(raw,run?.condition||draft,newSeed())}>↻ Prior에서 다시 샘플링</button><label><input type="checkbox" checked={highlight} onChange={e=>setHighlight(e.target.checked)}/>입자 하나 강조</label><label><input type="checkbox" checked={editing} onChange={e=>setEditing(e.target.checked)}/>{continuous?'p_data 조절':'p_data 선택'}</label></div>
    {editing&&(!continuous?<fieldset className="score-target"><legend>학습된 목표 분포 선택</legend><label>목표 분포<select value={preset} disabled={busy||!manifest} onChange={e=>loadPreset(manifest,e.target.value,run?.seed??31415)}>{manifest?.presets.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}</select></label><p className="small">Reflow는 선택한 고정 target의 체크포인트를 사용합니다. 사용자 정의 target에는 1·2·3회 결과가 있고, 나머지 preset은 1회 결과입니다. 연속적인 mean·variance·weight 변경은 위 Flow Matching 실험에서 지원합니다.</p></fieldset>:<fieldset className="score-target"><legend>두 Gaussian의 목표 분포</legend>
      <label>Weight 1 <output>{draft[4].toFixed(2)}</output><input type="range" aria-label="Weight 1" min="0.1" max="0.9" step="0.05" value={draft[4]} onChange={e=>update(4,e.target.value)}/><span>Weight 2 = {(1-draft[4]).toFixed(2)}</span></label>
      {[['Mean 1',0,-4,4,.1],['Mean 2',1,-4,4,.1],['Variance 1',2,.09,1.44,.01],['Variance 2',3,.09,1.44,.01]].map(([name,index,min,max,step])=><label key={name}>{name}<output>{draft[index].toFixed(2)}</output><input type="range" aria-label={name} min={min} max={max} step={step} value={draft[index]} onChange={e=>update(index,e.target.value)}/></label>)}
      <button disabled={!raw||busy} onClick={()=>calculate(raw,draft,run?.seed??31415)}>분포 적용 · 다시 전파</button><p className="small">Variance는 분산입니다. Mean −4~4 · Variance 0.09~1.44 · Weight 0.1~0.9. 적용하면 현재 seed를 유지해 목표 분포의 영향을 비교합니다.</p>
    </fieldset>)}
    {run&&<><label className="timeline score-time">생성 시간<input type="range" min="0" max={run.frames-1} step="1" value={frame} onChange={e=>setFrame(Number(e.target.value))}/><output>{run.timeSymbol||'s'} = {run.times[frame].toFixed(3)}</output></label>{highlight&&<div className="score-particle"><button onClick={()=>{const candidates=run.traces.filter(id=>id!==particle);setParticle(candidates[newSeed()%candidates.length]);}}>강조 입자 랜덤 변경</button><span>입자 {particle+1} · 나머지 경로 불투명도 0.2</span></div>}</>}
  </aside></div></div>;
}
