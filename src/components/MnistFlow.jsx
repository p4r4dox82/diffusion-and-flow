import { translate, useLanguage } from '../i18n/locale.js';
import { useEffect, useRef, useState } from 'react';
import MathFormula from './Math.jsx';
import { cameraPoint, DIGIT_COLORS, endpointView, FLOW_LENGTH, worldPoint } from '../lib/mnistFlow.js';

const assets = `${import.meta.env.BASE_URL}mnist-flow/`;
const initialCamera = { yaw: -1.12, pitch: .3, zoom: 1 };

function draw(canvas, data, projection, selected, frame, camera) {
  const box=canvas.getBoundingClientRect(), width=box.width, height=box.height;
  if (!width || !height) return;
  const dpr=Math.min(window.devicePixelRatio || 1,2);
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
  ctx.fillStyle='#f7f9f5';ctx.fillRect(0,0,width,height);
  const { metadata:m }=data, values=data[projection], mode=endpointView(camera.yaw,camera.pitch);
  const scale=projection==='semantic' ? 1.35 : data.pcaScale;
  const unit=Math.min(width/7.2,height/3.8)*camera.zoom;
  const project=p=>{const [x,y,depth]=cameraPoint(p,camera.yaw,camera.pitch);return [width/2+x*unit,height/2-y*unit,depth];};
  const point=(f,j)=>worldPoint(values,f,j,m.particles,m.times[f],scale);
  const line=(a,b,color='#dbe3d8')=>{const p=project(a),q=project(b);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.strokeStyle=color;ctx.lineWidth=1;ctx.stroke();};
  const text=(label,p,color='#718079')=>{const q=project(p);ctx.fillStyle=color;ctx.font='12px sans-serif';ctx.textAlign='center';ctx.fillText(label,q[0],q[1]);};
  const halfLength=FLOW_LENGTH/2;
  const plane=x=>{
    for (let v=-1.5;v<=1.5;v+=.5) {line([x,-1.5,v],[x,1.5,v]);line([x,v,-1.5],[x,v,1.5]);}
  };
  if(mode==='flow') {
    plane(-halfLength);plane(halfLength);line([-halfLength,-1.5,-1.5],[halfLength,-1.5,-1.5],'#a5b49b');
    text(translate('X · 생성 시간 →'),[0,-1.5,-1.8]);text('Noise · 0',[-halfLength,0,1.75]);text('Digits · 1',[halfLength,0,1.75]);
    // Group by digit to keep all 1,280 paths responsive without thousands of DOM nodes.
    ctx.globalAlpha=.7;ctx.lineWidth=.85;
    for(let digit=0;digit<10;digit++) {
      if(!selected[digit]) continue;
      ctx.beginPath();ctx.strokeStyle=DIGIT_COLORS[digit];
      for(let j=0;j<m.particles;j++) {
        if(m.labels[j]!==digit) continue;
        for(let f=0;f<=frame;f++){const p=project(point(f,j));if(f===0)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1]);}
      }
      ctx.stroke();
    }
    ctx.globalAlpha=1;
  } else plane(mode==='noise'?-halfLength:halfLength);
  const visibleFrame=mode==='noise'?0:frame;
  const dots=[];
  for(let j=0;j<m.particles;j++) if(selected[m.labels[j]]) dots.push({p:project(point(visibleFrame,j)),digit:m.labels[j]});
  dots.sort((a,b)=>a.p[2]-b.p[2]);
  ctx.globalAlpha=.8;
  for(const {p,digit} of dots) {ctx.fillStyle=DIGIT_COLORS[digit];ctx.beginPath();ctx.arc(p[0],p[1],mode==='flow'?2.1:3,0,Math.PI*2);ctx.fill();}
  ctx.globalAlpha=1;
  if(projection==='semantic' && mode!=='noise' && frame===m.frames-1) for(let k=0;k<10;k++) {
    if(!selected[k])continue;const angle=k*2*Math.PI/10;
    text(String(k),[halfLength,1.58*Math.cos(angle),1.58*Math.sin(angle)],DIGIT_COLORS[k]);
  }
  if(projection==='pca')text('YZ · PC1 / PC2',mode==='noise'?[-halfLength,0,-1.8]:[halfLength,0,-1.8]);
}

export default function MnistFlow() {
  const language=useLanguage();
  const [data,setData]=useState(null),[error,setError]=useState(false);
  const projection='pca';
  const [selected,setSelected]=useState(Array(10).fill(true));
  const [frame,setFrame]=useState(0),[camera,setCamera]=useState(initialCamera);
  const canvasRef=useRef(null),drag=useRef(null);
  useEffect(()=>{
    const controller=new AbortController();
    const get=async(path,binary=false)=>{const r=await fetch(`${assets}${path}`,{signal:controller.signal});if(!r.ok)throw Error('Missing trajectory data');return binary?r.arrayBuffer():r.json();};
    Promise.all([get('metadata.json'),get('pca.bin',true)]).then(([metadata,p])=>{
      const pca=new Float32Array(p),expected=metadata.frames*metadata.particles*2;
      if(pca.length!==expected)throw Error('Invalid trajectory data');
      let extent=0;for(const value of pca)extent=Math.max(extent,Math.abs(value));
      setData({metadata,pca,pcaScale:1.45/(extent||1)});setFrame(metadata.frames-1);
    }).catch(e=>{if(e.name!=='AbortError')setError(true);});
    return()=>controller.abort();
  },[]);
  useEffect(()=>{
    const canvas=canvasRef.current;if(!canvas||!data)return;
    let raf;const render=()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(()=>draw(canvas,data,projection,selected,frame,camera));};
    const observer=new ResizeObserver(render);observer.observe(canvas);render();
    return()=>{observer.disconnect();cancelAnimationFrame(raf);};
  },[data,projection,selected,frame,camera,language]);
  const mode=endpointView(camera.yaw,camera.pitch);
  const counts=data?Array.from({length:10},(_,k)=>data.metadata.labels.filter(n=>n===k).length):[];
  const count=counts.reduce((sum,n,k)=>sum+(selected[k]?n:0),0);
  const rotate=(dyaw,dpitch)=>setCamera(c=>({...c,yaw:c.yaw+dyaw,pitch:Math.max(-1.45,Math.min(1.45,c.pitch+dpitch))}));
  return <section className="mnist-flow" aria-labelledby="mnist-flow-title">
    <div className="visual-heading"><strong id="mnist-flow-title">1,280개의 노이즈가 숫자로 변하는 경로</strong><span>{data?`${data.metadata.epochs} epochs · DDPM ${data.metadata.steps} steps`:'실제 생성 궤적'}</span></div>
    <p className="flow-description">드래그해서 회전하고 숫자를 선택해 보세요. X축은 생성 시간, YZ 평면은 이미지의 표시 좌표입니다. −X 정면에서는 초기 노이즈를, +X 정면에서는 현재 생성 시간의 입자 분포를 보여줍니다.</p>
    {!data?<p role={error?'alert':'status'}>{error?'궤적을 불러오지 못했습니다. 페이지를 새로고침해 주세요.':'1,280개 입자의 궤적을 불러오는 중…'}</p>:<>
      <div className="flow-controls"><span className="small">PCA 투영 · YZ = PC1 / PC2</span>
        <div className="flow-view-buttons" role="group" aria-label="카메라 보기"><button onClick={()=>setCamera(initialCamera)}>3D 보기</button><button onClick={()=>setCamera({yaw:Math.PI,pitch:0,zoom:1})}>−X · Noise</button><button onClick={()=>setCamera({yaw:0,pitch:0,zoom:1})}>+X · 현재 분포</button></div></div>
      <div className="flow-canvas-wrap"><canvas ref={canvasRef} className="flow-canvas" tabIndex={0} role="img" aria-label="MNIST 3D 생성 궤적. 마우스로 회전하거나 방향키로 시점을 바꿀 수 있습니다."
        onPointerDown={e=>{if(e.button!==0)return;drag.current={x:e.clientX,y:e.clientY};e.currentTarget.setPointerCapture(e.pointerId);}}
        onPointerMove={e=>{if(!drag.current)return;const dx=e.clientX-drag.current.x,dy=e.clientY-drag.current.y;drag.current={x:e.clientX,y:e.clientY};rotate(-dx*.008,dy*.008);}}
        onPointerUp={()=>{drag.current=null;}} onPointerCancel={()=>{drag.current=null;}}
        onKeyDown={e=>{const keys={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]};if(keys[e.key]){e.preventDefault();rotate(...keys[e.key]);}}} />
        <span className="flow-view-status" data-view={mode}>{mode==='noise'?'−X · 초기 Noise 분포':mode==='data'?`+X · 현재 분포 · t = ${data.metadata.times[frame].toFixed(2)}`:`3D 궤적 · t = ${data.metadata.times[frame].toFixed(2)}`}</span></div>
      <div className="flow-digit-heading"><span>최종 추정 숫자 · {count.toLocaleString()} / {data.metadata.particles.toLocaleString()}개</span><div><button onClick={()=>setSelected(Array(10).fill(true))}>전체 선택</button><button onClick={()=>setSelected(Array(10).fill(false))}>전체 해제</button></div></div>
      <div className="flow-digits" role="group" aria-label="숫자별 궤적 선택">{counts.map((n,k)=><label key={k} style={{'--digit-color':DIGIT_COLORS[k]}}><input type="checkbox" checked={selected[k]} onChange={()=>setSelected(s=>s.map((v,i)=>i===k?!v:v))}/><strong>{k}</strong><span>{n}개</span></label>)}</div>
      {count===0&&<p role="status" className="small">선택한 숫자가 없습니다. 숫자를 선택하거나 전체 선택을 눌러 주세요.</p>}
      <label className="timeline flow-timeline">생성 시간<input type="range" min="0" max={data.metadata.frames-1} step="1" value={frame} disabled={mode==='noise'} onChange={e=>setFrame(Number(e.target.value))}/><output>{mode==='noise'?'t = 0.00':`t = ${data.metadata.times[frame].toFixed(2)}`}</output></label>
      <div className="flow-zoom" role="group" aria-label="확대 축소"><button onClick={()=>setCamera(c=>({...c,zoom:Math.max(.5,c.zoom-.15)}))} aria-label="축소">−</button><button onClick={()=>setCamera(c=>({...c,zoom:Math.min(2,c.zoom+.15)}))} aria-label="확대">＋</button><span>드래그 또는 방향키로 회전 · X축에서 20° 이내면 분포만 표시</span></div>
      <p className="small">실제 784차원 DDPM 생성 경로를 모든 시간에 동일한 PCA 두 축으로 투영했습니다. 색과 필터는 최종 이미지의 15-NN 추정 label입니다. PCA 두 축이 보존하는 분산은 {(100*data.metadata.pcaVariance).toFixed(1)}%이며 숫자 영역이 겹칠 수 있습니다.</p>
      <details className="theory-details pca-explanation">
        <summary>PCA 투영이란?</summary>
        <p>PCA(Principal Component Analysis, 주성분 분석)는 고차원 데이터에서 표본 간 차이가 크게 나타나는 방향을 찾아, 적은 수의 좌표로 표현하는 방법입니다. MNIST 한 장은 28 × 28 = 784개의 픽셀값을 가진 784차원 벡터입니다. 이 그래프는 그 벡터를 두 방향으로 투영해 점 하나로 표시합니다.</p>
        <p>먼저 평균 이미지 μ를 빼고, 분산이 가장 큰 방향을 PC1으로 정합니다. PC1에 수직인 방향 중 분산이 가장 큰 방향이 PC2입니다. 각 방향으로 얼마나 뻗어 있는지를 내적으로 계산한 값이 두 좌표가 됩니다.</p>
        <MathFormula tex={String.raw`x\in\mathbb R^{784},\qquad y=\langle x-\mu,w_1\rangle,\qquad z=\langle x-\mu,w_2\rangle,\qquad w_1^{\top}w_2=0`} block label="w₁, w₂는 두 주성분 방향입니다. 그래프의 Y·Z축은 이 투영 좌표이고 X축은 생성 시간입니다." />
        <p>이 시각화에서는 실제 MNIST test 이미지로 구한 평균과 PCA 축을 모든 생성 시간에 동일하게 적용합니다. 시간마다 축을 새로 구하지 않으므로 점의 이동을 같은 좌표계에서 비교할 수 있습니다. 생성 모델이 이 2차원 공간에서 학습하거나 이동하는 것은 아니며, 실제 784차원 이미지의 변화를 관찰하기 위한 표시입니다.</p>
        <p>현재 두 축이 보존하는 분산은 기준 MNIST 데이터 전체 픽셀 분산의 <strong>{(100*data.metadata.pcaVariance).toFixed(1)}%</strong>입니다. 이는 숫자 분류 정확도나 생성 품질 점수가 아닙니다. 나머지 방향의 정보가 생략되므로 다른 이미지가 겹쳐 보이거나, 2차원에서 가까운 점이 실제로는 다를 수 있습니다. 투영된 경로가 교차해도 원래 784차원 경로가 교차했다고 단정할 수 없습니다.</p>
        <p className="small">PCA 축은 숫자 라벨로 학습한 분류 경계가 아닙니다. 점의 색과 숫자 필터에 쓰인 15-NN 추정 라벨은 별도로 계산한 표시 정보입니다.</p>
      </details>
    </>}
  </section>;
}
