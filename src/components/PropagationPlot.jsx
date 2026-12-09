import { translate, useLanguage } from '../i18n/locale.js';
import { useEffect, useRef } from 'react';
import { targetDensity } from '../lib/scoreSimulation.js';
const colors=['#b84c42','#4277ac'];
function samples(run,method,frame) {const offset=(method*run.frames+frame)*run.particles;return run.states.subarray(offset,offset+run.particles);}
function bins(values,low,high,count=45) {const out=Array(count).fill(0),step=(high-low)/count;for(const x of values){const i=Math.floor((x-low)/step);if(i>=0&&i<count)out[i]++;}return out.map(v=>v/values.length/step);}
function extent(run,method,start) {
  let low=Infinity,high=-Infinity;
  for(let f=start;f<run.frames;f++)for(const x of samples(run,method,f)){low=Math.min(low,x);high=Math.max(high,x);}
  const c=run.condition;low=Math.min(low,c[0]-3*Math.sqrt(c[2]),c[1]-3*Math.sqrt(c[3]));high=Math.max(high,c[0]+3*Math.sqrt(c[2]),c[1]+3*Math.sqrt(c[3]));
  const pad=(high-low)*.05;return [low-pad,high+pad];
}
function draw(canvas,run,methods,frame,highlight,particle) {
  const method=methods[0];
  const width=Math.max(620,canvas.getBoundingClientRect().width),height=250,dpr=Math.min(devicePixelRatio||1,2);
  canvas.width=width*dpr;canvas.height=height*dpr;const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
  const ve=run.methods?Boolean(run.methods[method].earlyZoom):method>=2;
  const color=run.methods?.[method]?.color||colors[method%2];
  // Keep the full time axis; smoothly tighten only the position range.
  const progress=ve?Math.max(0,Math.min(1,(run.times[frame]-.15)/.25)):0;
  const blend=progress*progress*(3-2*progress),startTime=0;
  const zoomStart=Math.ceil(.35/run.times.at(-1)*(run.frames-1));
  const mergeExtent=start=>{const bounds=methods.map(m=>extent(run,m,start));return [Math.min(...bounds.map(b=>b[0])),Math.max(...bounds.map(b=>b[1]))];};
  const full=mergeExtent(0),zoomed=ve?mergeExtent(zoomStart):full;
  const low=full[0]+(zoomed[0]-full[0])*blend,high=full[1]+(zoomed[1]-full[1])*blend;
  const start=Math.max(0,Math.floor(startTime/run.times.at(-1)*(run.frames-1)));
  const left=48,top=24,bottom=212,right=width*.61;
  const mapX=f=>left+(run.times[f]-startTime)/(run.times.at(-1)-startTime)*(right-left),mapY=x=>bottom-(x-low)/(high-low)*(bottom-top);
  ctx.font='10px sans-serif';ctx.strokeStyle='#dfe5dd';ctx.fillStyle='#718079';ctx.lineWidth=1;
  for(let i=0;i<=4;i++){const y=top+(bottom-top)*i/4;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.textAlign='right';ctx.fillText((high-(high-low)*i/4).toFixed(1),left-6,y+3);}
  ctx.textAlign='center';for(let i=0;i<=4;i++){const time=startTime+(run.times.at(-1)-startTime)*i/4;ctx.fillText(time.toFixed(2),left+(right-left)*i/4,229);}
  ctx.fillText(translate(run.timeLabel||'생성 시간 u = 1 − τ'),(left+right)/2,247);ctx.textAlign='left';ctx.fillText(translate(ve&&blend>0?'입자 궤적 · Y축 확대':'입자 궤적'),left,12);
  const trace=(j,method)=>{ctx.beginPath();for(let f=start;f<=frame;f++){const x=mapX(f),y=mapY(run.states[(method*run.frames+f)*run.particles+j]);if(f===start)ctx.moveTo(x,y);else ctx.lineTo(x,y);}ctx.stroke();};
  ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
  for(const m of methods){
    const methodColor=run.methods?.[m]?.color||colors[m%2];
    ctx.strokeStyle=methodColor;ctx.lineWidth=.8;ctx.globalAlpha=highlight?.2:methods.length>1?.3:.65;
    for(const j of run.traces)if(!highlight||j!==particle)trace(j,m);
    if(highlight){
      const first=run.states[m*run.frames*run.particles+particle];
      const last=run.states[(m*run.frames+run.frames-1)*run.particles+particle];
      // Full-run constant-speed reference; independent of the time slider.
      ctx.globalAlpha=.3;ctx.lineWidth=1.2;ctx.strokeStyle=methods.length>1?methodColor:'#647b6e';ctx.setLineDash([5,5]);
      ctx.beginPath();ctx.moveTo(mapX(0),mapY(first));ctx.lineTo(mapX(run.frames-1),mapY(last));ctx.stroke();ctx.setLineDash([]);
      ctx.globalAlpha=1;ctx.lineWidth=2.2;ctx.strokeStyle=methods.length>1?methodColor:'#243e32';trace(particle,m);
    }
  }
  ctx.globalAlpha=1;ctx.setLineDash([3,3]);ctx.strokeStyle='#9fae96';ctx.beginPath();ctx.moveTo(mapX(frame),top);ctx.lineTo(mapX(frame),bottom);ctx.stroke();ctx.setLineDash([]);
  if(highlight)for(const m of methods){ctx.fillStyle=run.methods?.[m]?.color||color;ctx.beginPath();ctx.arc(mapX(frame),mapY(samples(run,m,frame)[particle]),4,0,Math.PI*2);ctx.fill();}ctx.restore();
  const hLeft=width*.72,hRight=width-15,histograms=methods.map(m=>bins(samples(run,m,frame),low,high));
  let maxDensity=Math.max(...histograms.flat(),.001);for(let i=0;i<=150;i++)maxDensity=Math.max(maxDensity,targetDensity(low+(high-low)*i/150,run.condition));maxDensity*=1.1;
  const hx=x=>hLeft+(x-low)/(high-low)*(hRight-hLeft),hy=y=>bottom-y/maxDensity*(bottom-top);
  histograms.forEach((hist,index)=>{
    const methodColor=run.methods?.[methods[index]]?.color||color;
    ctx.fillStyle=methodColor;ctx.globalAlpha=methods.length>1?.08:.3;
    hist.forEach((v,i)=>ctx.fillRect(hLeft+i*(hRight-hLeft)/hist.length,hy(v),(hRight-hLeft)/hist.length+.3,bottom-hy(v)));ctx.globalAlpha=1;
    if(methods.length>1){ctx.strokeStyle=methodColor;ctx.lineWidth=1.7;ctx.beginPath();hist.forEach((v,i)=>{const l=hLeft+i*(hRight-hLeft)/hist.length,r=hLeft+(i+1)*(hRight-hLeft)/hist.length;if(i===0)ctx.moveTo(l,hy(v));else ctx.lineTo(l,hy(v));ctx.lineTo(r,hy(v));});ctx.stroke();}
  });
  ctx.strokeStyle='#33483c';ctx.lineWidth=1.4;ctx.setLineDash([4,3]);ctx.beginPath();for(let i=0;i<=150;i++){const x=low+(high-low)*i/150;if(i===0)ctx.moveTo(hx(x),hy(targetDensity(x,run.condition)));else ctx.lineTo(hx(x),hy(targetDensity(x,run.condition)));}ctx.stroke();ctx.setLineDash([]);
  if(highlight)for(const m of methods){ctx.strokeStyle=run.methods?.[m]?.color||color;const x=hx(samples(run,m,frame)[particle]);ctx.beginPath();ctx.moveTo(x,bottom);ctx.lineTo(x,top);ctx.stroke();}
  ctx.fillStyle='#718079';ctx.textAlign='left';ctx.fillText(translate('현재 histogram'),hLeft,12);ctx.textAlign='center';ctx.fillText(translate('위치 x · 점선 = 목표 p_data'),(hLeft+hRight)/2,247);
  for(let i=0;i<=2;i++){const x=low+(high-low)*i/2;ctx.fillText(x.toFixed(1),hx(x),229);}
  return {left,right,top,bottom,start,startTime,low,high};
}
function PropagationPlot({run,method=0,methods,frame,highlight,particle,onSelect}) {
  const language=useLanguage();
  const selected=methods||[method],methodKey=selected.join(',');
  const ref=useRef(null),geometry=useRef(null);
  useEffect(()=>{let raf;const render=()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(()=>{geometry.current=draw(ref.current,run,selected,frame,highlight,particle);});};const observer=new ResizeObserver(render);observer.observe(ref.current);render();return()=>{observer.disconnect();cancelAnimationFrame(raf);};},[run,methodKey,frame,highlight,particle,language]);
  return <div className="score-plot-scroll"><canvas ref={ref} className={`score-plot ${highlight?'selectable':''}`} role="img" title={highlight?'옅은 점선: 선택한 입자의 시작점과 최종 끝점을 잇는 일정 속도 기준 직선':undefined} aria-label={`${methods?'Teacher와 Reflow 통합 비교':run.methods?.[method]?.label || `${method<2?'VP':'VE'} ${method%2?'PF ODE':'Reverse SDE'}`} 현재 시간 궤적과 histogram`}
    onClick={e=>{if(!highlight||!geometry.current)return;const rect=e.currentTarget.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top,g=geometry.current;if(x<g.left||x>g.right)return;const f=Math.min(frame,Math.max(g.start,Math.round((g.startTime+(x-g.left)/(g.right-g.left)*(run.times.at(-1)-g.startTime))/run.times.at(-1)*(run.frames-1))));let best=run.traces[0],distance=Infinity;for(const m of selected)for(const j of run.traces){const value=run.states[(m*run.frames+f)*run.particles+j],screenY=g.bottom-(value-g.low)/(g.high-g.low)*(g.bottom-g.top),d=Math.abs(y-screenY);if(d<distance){best=j;distance=d;}}onSelect(best);}}/></div>;
}

export { samples, bins, PropagationPlot };
