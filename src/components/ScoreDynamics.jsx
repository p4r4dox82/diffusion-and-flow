import { useEffect } from 'react';
import { Formula, Topic } from './TheoryTopic.jsx';
import { scoreSections } from '../data/diffusionMath.js';
import ScorePropagation from './ScorePropagation.jsx';

export default function ScoreDynamics() {
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!scoreSections.some(([sectionId]) => sectionId === id)) return;
    const frame = requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: 'instant', block: 'start' }));
    return () => cancelAnimationFrame(frame);
  }, []);
  return <div className="score-dynamics">
    <nav className="theory-index" aria-label="Chapter 02 안에서 이동">{scoreSections.map(([id,title],i) => <a key={id} href={`#${id}`}><span>02.{i+1}</span>{title}</a>)}</nav>
    <Topic id="diffusion-score" number="1" chapter="02" title="왜 노이즈 예측이 score 학습이 될까요?">
      <p>Score는 각 시간의 <strong>로그 확률밀도를 입력 x에 대해 미분한 벡터</strong>입니다. 주변에서 밀도가 증가하는 방향을 알려줍니다. 숫자 분류 확률이나 신경망 가중치의 gradient와는 다른 양입니다.</p>
      <Formula name="score" />
      <p>원본 x₀ 하나가 주어지면 forward 조건부 분포는 Gaussian이므로 score를 직접 계산할 수 있습니다.</p>
      <Formula name="conditionalScore" />
      <p>하지만 생성 시에는 x₀를 모릅니다. 표현력에 제한이 없는 이상적인 경우, MSE를 최소화하는 노이즈 예측기는 xₜ와 시간으로부터 가능한 ε의 조건부 평균을 예측합니다.</p>
      <Formula name="optimum" />
      <p>이 평균과 Gaussian score의 관계를 결합하면, 노이즈 예측을 시간별 크기로 나누어 전체 noisy-data 분포의 score를 추정할 수 있습니다.</p>
      <Formula name="scoreEstimate" label="t > 0에서의 노이즈 예측과 score 파라미터화 관계" />
      <details className="theory-details"><summary>조건부 Gaussian score와 전체 분포의 score를 연결하기</summary><p>qₜ(x)를 정의하는 적분을 x에 대해 미분하고 qₜ(x)로 나누면, 적절한 미분·적분 교환 조건 아래 다음 항등식을 얻습니다.</p><Formula name="scoreIdentity" /><p>여기에 조건부 score = −ε / √(1−ᾱₜ)를 대입하면 위 관계가 나옵니다. 신경망이 각 학습 예제의 ε를 항상 정확히 복원해야 한다는 의미는 아닙니다.</p></details>
    </Topic>
    <Topic id="diffusion-continuous" number="2" chapter="02" title="같은 score로 Reverse SDE와 PF ODE 만들기">
      <p>확산을 연속시간 τ ∈ [0,1]로 표현하면, 미리 정한 drift f와 시간에만 의존하는 scalar diffusion coefficient g를 갖는 SDE로 쓸 수 있습니다. Wτ는 Brownian motion입니다.</p>
      <Formula name="sde" label="Forward SDE: τ = 0의 데이터에서 τ = 1의 노이즈로 진행" />
      <p>DDPM과 연결되는 대표적인 선택은 VP(variance-preserving) SDE입니다. 이때 β(τ)는 연속시간 노이즈율로, 이산 단계의 βₜ와 같은 수치가 아닙니다.</p>
      <Formula name="vp" /><Formula name="vpMarginal" />
      <p>조건부 분포는 a(τ)x₀를 평균, σ²(τ)I를 공분산으로 갖습니다. 이산시간의 √ᾱₜ와 √(1−ᾱₜ)가 각각 a와 σ에 대응합니다. 연속시간에서도 노이즈 예측으로 score를 구성할 수 있습니다.</p>
      <div className="dynamics-pair"><article><h4>Reverse SDE</h4><Formula name="reverseSde" /><p>현재 분포의 score로 drift를 보정하고 Brownian noise를 더합니다. 같은 초기 노이즈에서도 추가 noise seed에 따라 궤적이 달라집니다.</p></article><article><h4>Probability Flow ODE</h4><Formula name="pfOde" /><p>Score 보정 계수가 1/2이고 확률항이 없습니다. 같은 초기값과 동일한 solver 설정에서는 결정적인 궤적을 따릅니다.</p></article></div>
      <p className="theory-note"><strong>두 식 모두 원래 시간 τ를 사용합니다.</strong> 생성 시 τ = 1에서 0으로 적분하므로 dτ는 음수입니다. Reverse Brownian increment의 공분산은 |dτ|I입니다. PF ODE는 SDE에서 노이즈 항만 삭제한 식이 아니며, drift의 1/2 계수도 필요합니다.</p>
      <details className="theory-details"><summary>왜 PF ODE에도 1/2가 들어갈까요?</summary><p>Forward SDE의 밀도는 Fokker–Planck 방정식을 따릅니다. g가 위치에 의존하지 않을 때, 확산 항을 score를 포함하는 flux로 바꾸어 쓸 수 있습니다.</p><Formula name="fp" /><p>마지막 줄은 속도장 f − ½g²∇ log pτ를 갖는 ODE의 연속방정식입니다. 따라서 정확한 score, 적절한 정칙성, 같은 초기 주변분포 아래에서 같은 시간별 밀도 변화를 설명할 수 있습니다.</p></details>
      <p>이론적으로 대응하는 Reverse SDE와 PF ODE는 같은 시간별 주변 분포를 가질 수 있지만, 입자 하나하나의 경로나 최종 숫자까지 같을 필요는 없습니다. 실제 결과에는 score 오차, 유한한 종단시간의 prior 근사, 수치적분 오차가 더해집니다.</p>
      <p className="theory-note">Chapter 00의 MNIST 이미지는 이산시간 DDPM sampler의 결과입니다. 연속시간 Reverse SDE와 PF ODE를 직접 적분한 비교 결과는 아닙니다.</p>
    </Topic>
    <Topic id="vp-ve" number="3" chapter="02" title="VP · VE: 노이즈를 더하는 두 가지 방식">
      <p>같은 score-based 접근에서도 forward 과정의 drift와 diffusion을 어떻게 정하느냐에 따라 서로 다른 모델을 만들 수 있습니다. VP와 VE는 <strong>데이터를 어떤 방식으로 노이즈화할지</strong> 정하는 선택입니다. 각각의 forward 과정에서 score를 따로 학습하고, 그 score로 Reverse SDE와 PF ODE를 구성합니다.</p>
      <Formula name="noisingKernel" label="공통 표현: 원본 신호와 Gaussian 노이즈의 결합. s(τ)는 노이즈 표준편차이며 score 함수 sθ와 구별합니다." />
      <div className="dynamics-pair">
        <article><h4>VP · Variance Preserving</h4><p>원본 신호를 점점 줄이는 동시에 노이즈를 더합니다. 아래 식에서 a² + s² = 1이므로 표준정규분포를 정상분포로 유지하며, 충분히 노이즈화하면 N(0, I)에 가까워집니다.</p><Formula name="vp"/><Formula name="vpMarginal"/><Formula name="vpVariance"/><p>이름이 모든 데이터의 분산이 항상 일정하다는 뜻은 아닙니다. 원본 분산이 1이면 유지되고, 다른 경우에는 1을 향해 변합니다. 이 실험에서는 β(τ) = 0.1 + 19.9τ를 사용했습니다.</p></article>
        <article><h4>VE · Variance Exploding</h4><p>원본 신호를 줄이지 않고 노이즈의 분산을 크게 늘립니다. Forward drift는 0이고, 시간이 흐를수록 넓은 범위로 표본이 퍼집니다.</p><Formula name="veKernel"/><Formula name="veSde"/><Formula name="veVariance"/><p>이 구현은 깨끗한 데이터에서 시작하도록 s²(0) = 0인 형태를 사용합니다. σmin = 0.01, σmax = 20이며, σmin은 시작 노이즈가 아니라 스케줄의 크기를 정하는 계수입니다. 데이터에 비해 종단 노이즈가 충분히 크면 N(0, s²(1)I)로 근사해 생성을 시작합니다.</p></article>
      </div>
      <p className="theory-note"><strong>VP와 VE 사이에는 같은 score나 같은 중간 분포를 가정하지 않습니다.</strong> 각 방식 안에서는 하나의 학습된 score와 동일한 초기 입자를 Reverse SDE·PF ODE가 공유합니다. VP는 초기 표준편차 1, VE는 약 20을 사용하므로, 두 방식은 같은 표준정규 난수를 사용하더라도 실제 시작 위치의 스케일이 다릅니다.</p>
      <ScorePropagation />
    </Topic>
    <div className="theory-references"><h4>수식의 출처와 더 읽을 거리</h4><p><a href="https://arxiv.org/abs/2011.13456">Song et al. (2021), Score-Based Generative Modeling through SDEs</a> — score, reverse-time SDE, probability flow ODE (§3–4, Appendix D).</p></div>
  </div>;
}
