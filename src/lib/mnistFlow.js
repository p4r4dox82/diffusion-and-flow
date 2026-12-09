export const FLOW_LENGTH = 6;
export const END_ANGLE = Math.cos(20 * Math.PI / 180);
export const DIGIT_COLORS = ['#286eab','#d67513','#32904a','#c84b4c','#8b62b4','#976452','#d26ca5','#717e7c','#9e961a','#179fa8'];
// Camera location: +X faces the final digit plane; -X faces the noise plane.
export function endpointView(yaw, pitch) {
  const x = Math.cos(yaw) * Math.cos(pitch);
  return x >= END_ANGLE ? 'data' : x <= -END_ANGLE ? 'noise' : 'flow';
}
export function worldPoint(values, frame, particle, count, time, scale) {
  const i = (frame * count + particle) * 2;
  return [(time - .5) * FLOW_LENGTH, values[i] * scale, values[i + 1] * scale];
}
export function cameraPoint([x,y,z], yaw, pitch) {
  const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  return [-sy*x+cy*y, -sp*cy*x-sp*sy*y+cp*z, cp*cy*x+cp*sy*y+sp*z];
}
