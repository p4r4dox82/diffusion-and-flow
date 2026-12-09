import { useEffect, useRef, useState } from 'react';
import { cameraPoint, DIGIT_COLORS, endpointView, worldPoint } from '../lib/mnistFlow.js';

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
  const unit=Math.min(width/6.5,height/3.8)*camera.zoom;
  const project=p=>{const [x,y,depth]=cameraPoint(p,camera.yaw,camera.pitch);return [width/2+x*unit,height/2-y*unit,depth];};
  const point=(f,j)=>worldPoint(values,f,j,m.particles,m.times[f],scale);
  const line=(a,b,color='#dbe3d8')=>{const p=project(a),q=project(b);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.strokeStyle=color;ctx.lineWidth=1;ctx.stroke();};
  const text=(label,p,color='#718079')=>{const q=project(p);ctx.fillStyle=color;ctx.font='12px sans-serif';ctx.textAlign='center';ctx.fillText(label,q[0],q[1]);};
  const plane=x=>{
    for (let v=-1.5;v<=1.5;v+=.5) {line([x,-1.5,v],[x,1.5,v]);line([x,v,-1.5],[x,v,1.5]);}
  };
  if(mode==='flow') {
    plane(-2.5);plane(2.5);line([-2.5,-1.5,-1.5],[2.5,-1.5,-1.5],'#a5b49b');
    text('X · 생성 시간 →',[0,-1.5,-1.8]);text('Noise · 0',[-2.5,0,1.75]);text('Digits · 1',[2.5,0,1.75]);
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
  } else plane(mode==='noise'?-2.5:2.5);
  const visibleFrame=mode==='noise'?0:mode==='data'?m.frames-1:frame;
  const dots=[];
  for(let j=0;j<m.particles;j++) if(selected[m.labels[j]]) dots.push({p:project(point(visibleFrame,j)),digit:m.labels[j]});
  dots.sort((a,b)=>a.p[2]-b.p[2]);
  ctx.globalAlpha=.8;
  for(const {p,digit} of dots) {ctx.fillStyle=DIGIT_COLORS[digit];ctx.beginPath();ctx.arc(p[0],p[1],mode==='flow'?2.1:3,0,Math.PI*2);ctx.fill();}
  ctx.globalAlpha=1;
  if(projection==='semantic' && mode!=='noise') for(let k=0;k<10;k++) {
    if(!selected[k])continue;const angle=k*2*Math.PI/10;
    text(String(k),[2.5,1.58*Math.cos(angle),1.58*Math.sin(angle)],DIGIT_COLORS[k]);
  }
  if(projection==='pca')text('YZ · PC1 / PC2',mode==='noise'?[-2.5,0,-1.8]:[2.5,0,-1.8]);
}

export default function MnistFlow() {
  const [data,setData]=useState(null),[error,setError]=useState(false);
  const [projection,setProjection]=useState('semantic'),[selected,setSelected]=useState(Array(10).fill(true));
  const [frame,setFrame]=useState(0),[camera,setCamera]=useState(initialCamera);
  const canvasRef=useRef(null),drag=useRef(null);
  useEffect(()=>{
    const controller=new AbortController();
    const get=async(path,binary=false)=>{const r=await fetch(`${assets}${path}`,{signal:controller.signal});if(!r.ok)throw Error('Missing trajectory data');return binary?r.arrayBuffer():r.json();};
    Promise.all([get('metadata.json'),get('semantic.bin',true),get('pca.bin',true)]).then(([metadata,s,p])=>{
      const semantic=new Float32Array(s),pca=new Float32Array(p),expected=metadata.frames*metadata.particles*2;
      if(semantic.length!==expected||pca.length!==expected)throw Error('Invalid trajectory data');
      let extent=0;for(const value of pca)extent=Math.max(extent,Math.abs(value));
      setData({metadata,semantic,pca,pcaScale:1.45/(extent||1)});setFrame(metadata.frames-1);
    }).catch(e=>{if(e.name!=='AbortError')setError(true);});
    return()=>controller.abort();
  },[]);
  useEffect(()=>{
    const canvas=canvasRef.current;if(!canvas||!data)return;
    let raf;const render=()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(()=>draw(canvas,data,projection,selected,frame,camera));};
    const observer=new ResizeObserver(render);observer.observe(canvas);render();
    return()=>{observer.disconnect();cancelAnimationFrame(raf);};
  },[data,projection,selected,frame,camera]);
  const mode=endpointView(camera.yaw,camera.pitch);
  const counts=data?Array.from({length:10},(_,k)=>data.metadata.labels.filter(n=>n===k).length):[];
  const count=counts.reduce((sum,n,k)=>sum+(selected[k]?n:0),0);
  const rotate=(dyaw,dpitch)=>setCamera(c=>({...c,yaw:c.yaw+dyaw,pitch:Math.max(-1.45,Math.min(1.45,c.pitch+dpitch))}));
  return <section className="mnist-flow" aria-labelledby="mnist-flow-title">
    <div className="visual-heading"><strong id="mnist-flow-title">1,280개의 노이즈가 숫자로 변하는 경로</strong><span>{data?`${data.metadata.epochs} epochs · DDPM ${data.metadata.steps} steps`:'실제 생성 궤적'}</span></div>
    <p className="flow-description">드래그해서 회전하고 숫자를 선택해 보세요. X축은 생성 시간, YZ 평면은 이미지의 표시 좌표입니다. X축 양끝을 정면으로 보면 궤적 대신 그쪽 분포만 나타납니다.</p>
    {!data?<p role={error?'alert':'status'}>{error?'궤적을 불러오지 못했습니다. 페이지를 새로고침해 주세요.':'1,280개 입자의 궤적을 불러오는 중…'}</p>:<>
      <div className="flow-controls"><div className="segmented" role="group" aria-label="투영 방식">{[['semantic','숫자별 배치'],['pca','PCA 투영']].map(([key,label])=><button key={key} aria-pressed={projection===key} onClick={()=>setProjection(key)}>{label}</button>)}</div>
        <div className="flow-view-buttons" role="group" aria-label="카메라 보기"><button onClick={()=>setCamera(initialCamera)}>3D 보기</button><button onClick={()=>setCamera({yaw:Math.PI,pitch:0,zoom:1})}>−X · Noise</button><button onClick={()=>setCamera({yaw:0,pitch:0,zoom:1})}>+X · 숫자 분포</button></div></div>
      <div className="flow-canvas-wrap"><canvas ref={canvasRef} className="flow-canvas" tabIndex={0} role="img" aria-label="MNIST 3D 생성 궤적. 마우스로 회전하거나 방향키로 시점을 바꿀 수 있습니다."
        onPointerDown={e=>{if(e.button!==0)return;drag.current={x:e.clientX,y:e.clientY};e.currentTarget.setPointerCapture(e.pointerId);}}
        onPointerMove={e=>{if(!drag.current)return;const dx=e.clientX-drag.current.x,dy=e.clientY-drag.current.y;drag.current={x:e.clientX,y:e.clientY};rotate(-dx*.008,dy*.008);}}
        onPointerUp={()=>{drag.current=null;}} onPointerCancel={()=>{drag.current=null;}}
        onKeyDown={e=>{const keys={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]};if(keys[e.key]){e.preventDefault();rotate(...keys[e.key]);}}} />
        <span className="flow-view-status" data-view={mode}>{mode==='noise'?'−X · 초기 Noise 분포':mode==='data'?'+X · 최종 숫자 분포':`3D 궤적 · t = ${data.metadata.times[frame].toFixed(2)}`}</span></div>
      <div className="flow-digit-heading"><span>최종 추정 숫자 · {count.toLocaleString()} / {data.metadata.particles.toLocaleString()}개</span><div><button onClick={()=>setSelected(Array(10).fill(true))}>전체 선택</button><button onClick={()=>setSelected(Array(10).fill(false))}>전체 해제</button></div></div>
      <div className="flow-digits" role="group" aria-label="숫자별 궤적 선택">{counts.map((n,k)=><label key={k} style={{'--digit-color':DIGIT_COLORS[k]}}><input type="checkbox" checked={selected[k]} onChange={()=>setSelected(s=>s.map((v,i)=>i===k?!v:v))}/><strong>{k}</strong><span>{n}개</span></label>)}</div>
      {count===0&&<p role="status" className="small">선택한 숫자가 없습니다. 숫자를 선택하거나 전체 선택을 눌러 주세요.</p>}
      <label className="timeline flow-timeline">생성 시간<input type="range" min="0" max={data.metadata.frames-1} step="1" value={frame} disabled={mode!=='flow'} onChange={e=>setFrame(Number(e.target.value))}/><output>{mode==='noise'?'t = 0.00':mode==='data'?'t = 1.00':`t = ${data.metadata.times[frame].toFixed(2)}`}</output></label>
      <div className="flow-zoom" role="group" aria-label="확대 축소"><button onClick={()=>setCamera(c=>({...c,zoom:Math.max(.5,c.zoom-.15)}))} aria-label="축소">−</button><button onClick={()=>setCamera(c=>({...c,zoom:Math.min(2,c.zoom+.15)}))} aria-label="확대">＋</button><span>드래그 또는 방향키로 회전 · X축에서 10° 이내면 끝면만 표시</span></div>
      <p className="small">실제 784차원 DDPM 생성 경로를 고정된 좌표 변환으로 표시했습니다. 숫자별 배치는 실제 MNIST와의 유사도를 숫자 0~9의 원형 위치로 변환한 설명용 좌표이며, 모델의 latent 공간이 아닙니다. 색과 필터는 최종 이미지의 15-NN 추정 label입니다. PCA 두 축이 보존하는 분산은 {(100*data.metadata.pcaVariance).toFixed(1)}%이며 숫자 영역이 겹칠 수 있습니다.</p>
    </>}
  </section>;
}
