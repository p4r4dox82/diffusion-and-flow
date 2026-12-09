// Discrete DDPM: t=0 (data) ... T (noise). Continuous SDE: tau=0 ... 1.
export const introSections = [
  ['diffusion-goal', '생성의 목표와 표기'],
  ['diffusion-forward', '정방향 확산'],
  ['diffusion-learning', '노이즈 예측 학습'],
  ['diffusion-reverse', '역방향 생성'],
  ['mnist-results', 'MNIST 생성 결과'],
];

export const intuitionSections = [
  ['learning-routes', '이동 규칙을 배우는 두 접근'],
];

export const scoreSections = [
  ['diffusion-score', 'Score와의 연결'],
  ['diffusion-continuous', 'Reverse SDE · PF ODE'],
  ['vp-ve', 'VP · VE와 전파 비교'],
];

export const flowSections = [
  ['flow-matching', 'Flow Matching'],
  ['flow-matching-results', 'Flow Matching 결과'],
  ['reflow', 'Reflow'],
  ['reflow-results', 'Reflow 결과'],
];

export const equations = {
  noisingKernel: String.raw`x_\tau=a(\tau)x_0+s(\tau)\epsilon,\qquad \epsilon\sim\mathcal N(0,I),\qquad s_\theta(x,\tau)=-\epsilon_\theta(x,\tau)/s(\tau)`,
  vpVariance: String.raw`\operatorname{Var}(x_\tau)=a^2(\tau)\operatorname{Var}(x_0)+1-a^2(\tau)`,
  veKernel: String.raw`a(\tau)=1,\qquad r=\sigma_{\max}/\sigma_{\min},\qquad s^2(\tau)=\sigma_{\min}^2(r^{2\tau}-1)`,
  veSde: String.raw`\mathrm dx=g(\tau)\,\mathrm dW_\tau,\qquad f=0,\qquad g^2(\tau)=\frac{\mathrm d s^2(\tau)}{\mathrm d\tau}=2\log(r)\,\sigma_{\min}^2r^{2\tau}`,
  veVariance: String.raw`\operatorname{Var}(x_\tau)=\operatorname{Var}(x_0)+s^2(\tau)`,

  pfVelocity: String.raw`v_{\mathrm{PF}}(x,\tau)=f(x,\tau)-\tfrac12 g^2(\tau)s_\theta(x,\tau)`,
  fmDiffusionPath: String.raw`x_u=\alpha(\tau)y+\sigma(\tau)z,\qquad \tau=1-u`,
  fmDiffusionVelocity: String.raw`v_{\mathrm{cond}}=-\alpha'(\tau)y-\sigma'(\tau)z`,
  fmVpVelocity: String.raw`v_\theta(x,u)=\tfrac12\beta(\tau)x+\frac{\beta(\tau)}{2\sigma(\tau)}h_\theta(x,u)`,
  fmVeVelocity: String.raw`v_\theta(x,u)=\frac{g^2(\tau)}{2\sigma(\tau)}h_\theta(x,u)`,
  fmWeightedLoss: String.raw`\mathcal L=\mathbb E\left[\|h_\theta(x_u,u)+z\|^2\right]=\mathbb E\left[\frac{\|v_\theta-v_{\mathrm{cond}}\|^2}{k^2(\tau)}\right]`,
  fmGeneralPath: String.raw`x_s=a(s)z+b(s)y,\qquad u_s=\frac{\mathrm dx_s}{\mathrm ds}=a'(s)z+b'(s)y`,
  fmGeneralLoss: String.raw`\mathcal L_{\mathrm{CFM}}(\theta)=\mathbb E_{z,y,s}\!\left[\left\|v_\theta(x_s,s)-u_s\right\|_2^2\right]`,
  fmGeneralMarginal: String.raw`v^*(x,s)=\mathbb E[u_s\mid x_s=x],\qquad \frac{\mathrm dx}{\mathrm ds}=v_\theta(x,s)`,
  fmCosineEndpoints: String.raw`s=0:\ (a,b)=(1,0),\ x_0=z;\qquad s=1:\ (a,b)=(0,1),\ x_1=y`,
  fmCosinePath: String.raw`x_s=\cos(\tfrac{\pi s}{2})z+\sin(\tfrac{\pi s}{2})y`,
  fmCosineVelocity: String.raw`u_s=-\tfrac\pi2\sin(\tfrac{\pi s}{2})z+\tfrac\pi2\cos(\tfrac{\pi s}{2})y`,
  fmPath: String.raw`z\sim\mathcal{N}(0,I),\quad y\sim p_{\mathrm{data}},\qquad x_s=(1-s)z+sy,\quad u_s=y-z`,
  fmLoss: String.raw`\mathcal{L}_{\mathrm{CFM}}(\theta)=\mathbb{E}_{z,y,s}\!\left[\left\|v_\theta(x_s,s)-(y-z)\right\|_2^2\right]`,
  fmMarginal: String.raw`v^*(x,s)=\mathbb{E}[y-z\mid x_s=x],\qquad \frac{\mathrm{d}x}{\mathrm{d}s}=v_\theta(x,s)`,
  continuity: String.raw`\partial_s\rho_s(x)+\nabla_x\!\cdot\!\left(\rho_s(x)\,v(x,s)\right)=0`,
  reflowPair: String.raw`\hat y=\Phi_{\mathrm{teacher}}(z),\qquad (z,\hat y)\sim\pi_{\mathrm{teacher}}`,
  reflowPath: String.raw`\tilde x_s=(1-s)z+s\hat y,\qquad \tilde u_s=\hat y-z`,
  reflowLoss: String.raw`\mathcal{L}_{\mathrm{Reflow}}(\psi)=\mathbb{E}_{(z,\hat y),s}\!\left[\left\|v_\psi(\tilde x_s,s)-(\hat y-z)\right\|_2^2\right]`,
  eulerOneStep: String.raw`x_1\approx z+v_\psi(z,0)`,
  data: String.raw`x_0\sim p_{\mathrm{data}},\qquad x_0\in\mathbb{R}^{784},\qquad x_T\sim\mathcal{N}(0,I)`,
  forward: String.raw`q(x_t\mid x_{t-1})=\mathcal{N}\!\left(\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\right)`,
  transition: String.raw`x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,z_t,\qquad z_t\sim\mathcal{N}(0,I)`,
  alpha: String.raw`\alpha_t=1-\beta_t,\qquad \bar\alpha_t=\prod_{s=1}^{t}\alpha_s,\qquad \bar\alpha_0=1`,
  marginal: String.raw`q(x_t\mid x_0)=\mathcal{N}\!\left(\sqrt{\bar\alpha_t}\,x_0,\,(1-\bar\alpha_t)I\right)`,
  reparameterize: String.raw`\boxed{x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon},\qquad \epsilon\sim\mathcal{N}(0,I)`,
  gaussianVariance: String.raw`\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t`,
  snr: String.raw`\mathrm{SNR}(t)=\frac{\bar\alpha_t}{1-\bar\alpha_t}`,
  loss: String.raw`\mathcal{L}_{\mathrm{simple}}(\theta)=\mathbb{E}_{x_0,t,\epsilon}\!\left[\left\|\epsilon-\epsilon_\theta(x_t,t)\right\|_2^2\right]`,
  optimum: String.raw`\epsilon_\theta^*(x,t)=\mathbb{E}[\epsilon\mid x_t=x]`,
  elbo: String.raw`\begin{aligned}-\log p_\theta(x_0)&\leq \mathcal{L}_{\mathrm{VLB}}(x_0)\\&=\mathbb{E}_{q}\!\left[\log\frac{q(x_{1:T}\mid x_0)}{p_\theta(x_{0:T})}\right].\end{aligned}`,
  elboTerms: String.raw`\begin{aligned}\mathcal{L}_{\mathrm{VLB}}(x_0)={}&D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\,\|\,p(x_T)\right)\\&+\sum_{t=2}^{T}\mathbb{E}_{q(x_t\mid x_0)}D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right)\\&-\mathbb{E}_{q(x_1\mid x_0)}\log p_\theta(x_0\mid x_1).\end{aligned}`,
  model: String.raw`p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t),\qquad p(x_T)=\mathcal{N}(0,I)`,
  reverse: String.raw`p_\theta(x_{t-1}\mid x_t)=\mathcal{N}\!\left(\mu_\theta(x_t,t),\,\tilde\beta_t I\right)\quad(t\geq2)`,
  mean: String.raw`\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right)`,
  variance: String.raw`\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t},\qquad x_{t-1}=\mu_\theta(x_t,t)+\sqrt{\tilde\beta_t}\,z`,
  estimate: String.raw`\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}`,
  posteriorMean: String.raw`\tilde\mu_t(x_t,\hat x_0)=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\hat x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t`,
  score: String.raw`s^*(x,t)=\nabla_x\log q_t(x),\qquad q_t(x)=\int q(x\mid x_0)\,p_{\mathrm{data}}(x_0)\,\mathrm{d}x_0`,
  conditionalScore: String.raw`\nabla_{x_t}\log q(x_t\mid x_0)=-\frac{x_t-\sqrt{\bar\alpha_t}\,x_0}{1-\bar\alpha_t}=-\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}`,
  scoreEstimate: String.raw`\boxed{s_\theta(x,t)=-\frac{\epsilon_\theta(x,t)}{\sqrt{1-\bar\alpha_t}}}\;\approx\;\nabla_x\log q_t(x)`,
  scoreIdentity: String.raw`\nabla_x\log q_t(x)=\mathbb{E}\!\left[\nabla_x\log q(x_t\mid x_0)\mid x_t=x\right]`,
  sde: String.raw`\mathrm{d}x=f(x,\tau)\,\mathrm{d}\tau+g(\tau)\,\mathrm{d}W_\tau`,
  vp: String.raw`f(x,\tau)=-\tfrac12\beta(\tau)x,\qquad g(\tau)=\sqrt{\beta(\tau)}`,
  vpMarginal: String.raw`a(\tau)=\exp\!\left(-\tfrac12\int_0^\tau\beta(u)\,\mathrm{d}u\right),\qquad \sigma^2(\tau)=1-a^2(\tau)`,
  reverseSde: String.raw`\mathrm{d}x=\left[f(x,\tau)-g^2(\tau)s_\theta(x,\tau)\right]\mathrm{d}\tau+g(\tau)\,\mathrm{d}\bar W_\tau`,
  pfOde: String.raw`\mathrm{d}x=\left[f(x,\tau)-\tfrac12 g^2(\tau)s_\theta(x,\tau)\right]\mathrm{d}\tau`,
  fp: String.raw`\begin{aligned}\partial_\tau p_\tau&=-\nabla\!\cdot(fp_\tau)+\tfrac12g^2\Delta p_\tau\\&=-\nabla\!\cdot\left[\left(f-\tfrac12g^2\nabla\log p_\tau\right)p_\tau\right].\end{aligned}`,
};
