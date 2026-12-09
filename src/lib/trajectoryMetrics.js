// Time-weighted deviation from the constant-speed line joining this path's endpoints.
export function trajectoryLinearity(run, method, particle) {
  const {frames,particles,states,times}=run,offset=method*frames*particles+particle;
  const start=states[offset],end=states[offset+(frames-1)*particles],duration=times[frames-1]-times[0];
  if(frames<2||duration<=0)return {rmse:0};
  let integral=0,previousError=0;
  for(let f=1;f<frames;f++){
    const x=states[offset+f*particles],progress=(times[f]-times[0])/duration;
    const error=x-(start+progress*(end-start));
    integral+=(times[f]-times[f-1])*(previousError**2+error**2)/2;
    previousError=error;
  }
  const rmse=Math.sqrt(integral/duration);
  return {rmse};
}
