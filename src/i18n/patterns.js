// Whole-sentence patterns keep live numeric values out of the translation dictionary.
// Each replacement runs on the original Korean text, before fragment fallback.
export const patterns = [
  [/^모델이 생성한 (.+?)개 중 실제 MNIST와 유사한 예시와 불완전한 예시를 섞어 무작위 순서로 배치한 (.+?)개 생성 숫자\.$/, (_,pool,count) => `${count} generated digits selected from ${pool} model samples: MNIST-like and incomplete examples in random order.`],
  [/^(.+?) 확산 경로에서 학습한 같은 FM 모델에 Linear와 Cos\/Sin 시간 진행을 적용한 비교입니다\. Linear는 u = 0\.999s, Cos\/Sin은 u = 0\.999 sin²\(πs\/2\)로 진행합니다\. 속도에도 du\/ds를 곱해 적분하며, 두 개의 별도 학습 모델은 아닙니다\.$/, (_,family) => `${family}: the same diffusion-path FM model is sampled with Linear and Cos/Sin clocks. Linear uses u = 0.999s; Cos/Sin uses u = 0.999 sin²(πs/2). Velocities include du/ds. These are not separately trained models.`],
  [/^노이즈와 데이터를 (.+?) 보간하는 경로에서 20,000 updates 학습한 조건부 velocity 모델입니다\. VP·VE 그래프의 Linear·Cos\/Sin 시간 진행과는 다른 학습 경로입니다\.$/, (_,path) => `A conditional velocity model trained for 20,000 updates on ${path === '선형' ? 'linear' : path} interpolation between noise and data. This is a training-path choice, distinct from the Linear/Cos/Sin clocks in the VP and VE plots.`],
  [/^(.+?)개 입자 · 64개 궤적 표시 · seed (.+)$/, (_,count,seed) => `${count} particles · 64 displayed trajectories · seed ${seed}`],
  [/^(.+?) 현재 시간 궤적과 histogram$/, (_,method) => `${method} trajectories and histogram at the current time`],
  [/^Reflow (\d+)회(.*)$/, (_,round,rest) => `Reflow round ${round}${rest}`],
];
