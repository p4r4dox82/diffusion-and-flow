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
      <h4>Gaussian을 기준으로 보면, 노이즈가 곧 score의 단서입니다</h4>
      <p>표준정규분포의 로그 밀도는 상수 − ‖ε‖²/2이므로 미분하면 −ε입니다. 평균 μ, 표준편차 σ인 Gaussian으로 옮겨도, score는 중심에서 벗어난 방향을 되돌리는 벡터입니다. 노이즈 ε를 예측하면 알려진 σ로 크기를 바꾸어 score를 얻을 수 있는 출발점이 여기에 있습니다.</p>
      <Formula name="gaussianBaseScore" label="등방 Gaussian의 score: 중심으로 향하는 방향과 거리 / 분산" />
      <p>Diffusion에서는 μ = a(τ)x₀로 두고 Gaussian 노이즈를 더합니다. Gaussian이라는 가정은 원본 데이터의 분포가 아니라, 원본 하나에 노이즈를 더해 만드는 조건부 커널에 적용됩니다. 데이터가 손글씨나 두 Gaussian의 혼합처럼 복잡해도 이 조건부 score는 계산할 수 있습니다.</p>
      <p>원본 x₀ 하나가 주어지면 forward 조건부 분포는 Gaussian이므로 score를 직접 계산할 수 있습니다.</p>
      <Formula name="conditionalScore" />
      <p>하지만 생성 시에는 x₀를 모릅니다. 표현력에 제한이 없는 이상적인 경우, MSE를 최소화하는 노이즈 예측기는 xₜ와 시간으로부터 가능한 ε의 조건부 평균을 예측합니다.</p>
      <Formula name="optimum" />
      <h4>조건부 분포만 아는데, 왜 전체 분포의 score를 얻을 수 있을까요?</h4>
      <p>전체 noisy-data 분포 qₜ(x)는 모든 원본 x₀에 대한 Gaussian 조건부 분포 q(x|x₀)를 실제 데이터의 빈도로 섞은 분포입니다. 이제 noisy 입력 x를 하나 고정하면, 이 입력을 만들었을 법한 원본마다 사후확률 p(x₀|xₜ=x)가 생깁니다. <strong>가능한 원본의 조건부 score를 이 사후확률로 가중 평균하면 전체 분포의 score가 됩니다.</strong> 모든 원본을 똑같이 평균하는 것이 아니라, 현재 x와 양립하는 정도로 가중하는 것이 핵심입니다.</p>
      <Formula name="scoreIdentity" label="조건부 score의 사후 가중 평균 = 전체 score. Gaussian에서는 이것이 −E[ε|xₜ=x] / √(1−ᾱₜ)입니다." />
      <p>각 원본의 조건부 score는 −ε/√(1−ᾱₜ)이고, 같은 시간 t에서는 분모가 같으므로 평균 밖으로 꺼낼 수 있습니다. 따라서 필요한 것은 개별 ε의 완벽한 복원이 아니라 E[ε|xₜ=x]입니다. 바로 위에서 MSE가 최적으로 예측하는 값과 일치합니다.</p>
      <p>학습할 때는 x₀를 데이터에서 뽑고 ε를 직접 생성하므로 (xₜ,t)를 입력, ε를 정답으로 하는 예제를 만들 수 있습니다. 다양한 원본·노이즈의 예제를 반복 학습하면 이상적인 MSE 회귀 해가 이 조건부 평균을 학습합니다. 생성 시에 사후확률을 직접 계산하거나 원본 x₀를 알아야 하는 것은 아닙니다.</p>
      <p>이 두 사실을 결합해, 학습한 노이즈 예측값을 시간별 노이즈 표준편차로 나누면 전체 noisy-data 분포의 score 추정기가 됩니다.</p>
      <Formula name="scoreEstimate" label="t > 0에서의 노이즈 예측과 score 파라미터화 관계" />
      <Formula name="gaussianNoisingScore" label="VP·VE 모두에 적용되는 일반식. σ(τ)는 추가한 노이즈의 표준편차이며 τ > 0입니다." />
      <p className="theory-note"><strong>데이터 전체를 Gaussian으로 가정하는 것은 아닙니다.</strong> 같은 noisy 입력 x에는 여러 원본과 ε가 가능하므로, MSE 학습은 실제 추가한 노이즈 한 개를 항상 복원하는 대신 ε의 조건부 평균을 배웁니다. 그 평균에 −1/σ를 곱한 것이 전체 noisy-data 분포의 score입니다. 단순히 생성의 시작 prior가 Gaussian이라는 사실만으로 이 관계가 성립하는 것은 아니며, Gaussian noising kernel과 위 조건부 평균 항등식이 핵심입니다.</p>
      <details className="theory-details"><summary>왜 사후 가중 평균이 되는지 유도하기</summary><p>qₜ(x)의 혼합 적분을 x에 대해 미분하고 qₜ(x)로 나눕니다. 미분·적분 교환이 가능한 조건 아래, ∇q = q∇logq와 Bayes 공식을 적용하면 다음과 같습니다.</p><Formula name="scoreBayesDerivation" label="가중치 q(x|x₀)p_data(x₀)/qₜ(x)가 바로 원본의 사후분포입니다."/><p>즉 조건부 Gaussian의 score를 단순히 전체 score로 대체하는 것이 아니라, 가능한 원본에 대한 사후 평균을 거쳐 연결합니다.</p></details>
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
      <h4>SDE와 ODE가 등가라는 말은 무엇이 같다는 뜻일까요?</h4>
      <p><strong>각 시간에서 표본 전체의 주변 확률분포가 같다는 뜻입니다.</strong> 정확한 score와 적절한 정칙성·해의 유일성 조건 아래, forward SDE는 p₀에서 출발하고 reverse SDE와 PF ODE는 같은 정확한 종단 분포 p₁에서 출발하면 같은 pτ를 재현합니다. 많은 입자를 모아 같은 시각의 histogram을 비교하면 같은 밀도를 나타내지만, 같은 입자 번호가 같은 곳에 도착할 필요는 없습니다.</p>
      <Formula name="equalMarginals" label="L은 확률변수의 분포를 뜻합니다. 시간은 모두 원래 forward 시간 τ로 맞추어 비교합니다." />
      <p>생성 시간 u = 1−τ로 쓰면 reverse SDE의 drift는 −f+g²score이고, PF ODE의 속도는 −f+½g²score입니다. SDE의 확률적 확산이 만드는 밀도 변화를 ODE에서는 속도장에 포함하기 때문에 ½가 필요합니다.</p>
      <Formula name="reverseDensityEquivalence" label="ρu = p(1−u), f와 g는 τ = 1−u에서 평가. g는 위치에 의존하지 않는 scalar입니다." />
      <p>여기서 ρ∇logρ = ∇ρ이므로 SDE의 확산항 ½g²Δρ와 drift 보정의 일부를 합치면 ODE의 연속방정식이 됩니다. 등가성은 이 밀도 방정식에 대한 성질입니다. 입자 경로의 확률법칙이나 두 시간 사이의 결합분포까지 같다는 뜻은 아닙니다. SDE는 생성 중에도 무작위성을 더하고 ODE는 초기값이 정해지면 결정적입니다.</p>
      <p className="theory-note">학습한 근사 score를 넣었다고 등가성이 자동 보장되지는 않습니다. 아래 실험에서도 score 오차, p₁을 Gaussian prior로 대체하는 오차, 시간 간격과 solver의 오차 때문에 SDE·ODE histogram이 다를 수 있습니다. 이 등가성은 같은 확산 과정 안의 비교이며, VP와 VE 사이의 동일성을 뜻하지 않습니다.</p>
      <h4>η로 PF ODE와 Reverse SDE 사이를 조절하기</h4>
      <p>확률성을 연속적으로 조절할 수도 있습니다. 여기서는 η를 Brownian noise의 진폭에 곱하는 계수로 정의합니다. 생성 시간 u = 1−τ에서 다음 식을 사용하면 η = 0은 PF ODE, η = 1은 Reverse SDE가 됩니다.</p>
      <Formula name="etaSampler" label="0 ≤ η ≤ 1. f, g와 score는 원래 확산 시간 τ = 1−u에서 평가합니다." />
      <p>노이즈만 η배로 줄이는 것이 아니라 score 보정 계수도 (1+η²)/2로 함께 바꾸어야 합니다. 정확한 score와 같은 정확한 종단분포 등 앞의 이상적 조건에서는 중간 η도 같은 시간별 주변 분포를 유지합니다. 아래 실험은 VP·VE 각각에서 기준 SDE·ODE와 선택한 η 결과를 함께 보여줍니다. η는 생성 때의 선택이므로 모델을 다시 학습하지 않습니다.</p>
      <p className="small">문헌마다 η의 정의가 다를 수 있습니다. 여기서는 연속시간 SDE의 노이즈 진폭을 뜻하며, 이산 DDIM sampler의 η와 수치적으로 동일한 구현을 의미하지는 않습니다. 근사 score·prior와 유한 step 적분에서는 η에 따라 결과 분포도 달라질 수 있습니다.</p>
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
      <h4>VE의 표준편차와 ‘초반 분포’ 그래프를 읽는 방법</h4>
      <Formula name="veTerminalStd" label="노이즈 자체의 표준편차와 데이터까지 합한 전체 분포의 표준편차를 구별합니다." />
      <p>VE에서 약 20은 생성 시작 Gaussian prior의 표준편차입니다. σmin = 0.01은 이 구현에서 시간 0에 이미 섞여 있는 노이즈가 아니라 스케줄의 크기 계수입니다. Forward 시간 τ = 0에서는 추가 노이즈가 0이고, τ = 1에서 그 표준편차가 약 20이 됩니다. 실제 forward 종단 분포에는 데이터의 평균과 분산도 남아 있어, 평균 0·표준편차 약 20의 Gaussian prior는 근사입니다.</p>
      <p>기본 target은 평균 −3과 3, 각 분산 0.25인 대칭 혼합이므로 전체 데이터 분산은 9.25입니다. 따라서 실제 VE 종단 분포의 표준편차는 √(9.25+400−0.0001) ≈ 20.23입니다. 화면의 prior 20과 전체 표준편차 20.23은 가리키는 대상이 다릅니다.</p>
      <p><strong>초반 분포 그래프는 이 넓은 시작 분포가 생성 초기에 어떻게 좁아지는지 확인하기 위해 넣었습니다.</strong> 생성 시간 u = 0, 약 0.05, 0.1, 0.2의 VE Reverse SDE histogram을 고정된 위치 범위 −65~65에 겹쳐 보여줍니다. 아래 큰 궤적 그래프는 후반 구조가 보이도록 위치 축을 확대하므로, 축 확대 때문에 좁아 보이는 것과 실제 표본의 퍼짐이 줄어든 것을 구별하는 보조 그래프입니다. PF ODE와의 비교 그래프는 아니며, 시간 슬라이더를 움직여도 이 네 시점은 고정됩니다.</p>
      <ScorePropagation />
    </Topic>
    <div className="theory-references"><h4>수식의 출처와 더 읽을 거리</h4><p><a href="https://arxiv.org/abs/2011.13456">Song et al. (2021), Score-Based Generative Modeling through SDEs</a> — score, reverse-time SDE, probability flow ODE (§3–4, Appendix D).</p></div>
  </div>;
}
