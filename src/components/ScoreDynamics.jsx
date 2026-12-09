import { useEffect } from 'react';
import { Formula, Topic } from './TheoryTopic.jsx';
import { scoreSections } from '../data/diffusionMath.js';

export default function ScoreDynamics() {
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!scoreSections.some(([sectionId]) => sectionId === id)) return;
    const frame = requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: 'instant', block: 'start' }));
    return () => cancelAnimationFrame(frame);
  }, []);
  return <div className="score-dynamics">
    <nav className="theory-index" aria-label="Chapter 02 안에서 이동">{scoreSections.map(([id,title],i) => <a key={id} href={`#${id}`}><span>02.{i+1}</span>{title}</a>)}</nav>
    <Topic id="learning-routes" number="1" chapter="02" title="전파 규칙을 배우는 두 가지 접근">
      <p>노이즈 분포를 데이터 분포로 운반하려면, 현재 위치와 시간에서 표본을 어떻게 움직일지 정해야 합니다. 이 이동 규칙을 배우는 대표적인 접근을 <strong>score를 배우는 방법</strong>과 <strong>속도장을 직접 배우는 방법</strong>으로 나누어 살펴봅니다.</p>
      <div className="learning-routes">
        <article><span className="method-label">01 · SCORE LEARNING</span><h4>어느 방향으로 밀도가 증가할까?</h4><p>각 시간의 score를 학습합니다. 노이즈 예측 모델도 스케줄에 맞게 변환하면 score 추정기로 사용할 수 있습니다.</p><ol><li>노이즈 예측 / score 학습</li><li>알려진 forward drift·diffusion과 결합</li><li>Reverse SDE 또는 PF ODE로 생성</li></ol><a href="#diffusion-score">Score와 연결하기 →</a></article>
        <article><span className="method-label">02 · VELOCITY LEARNING</span><h4>지금 어떤 속도로 이동해야 할까?</h4><p>노이즈와 데이터를 연결하는 조건부 경로를 정하고, 그 속도를 회귀합니다. Flow Matching이 이 접근의 대표적인 학습 방법입니다.</p><ol><li>조건부 경로와 목표 속도 정의</li><li>Flow Matching으로 속도장 학습</li><li>ODE로 생성, Reflow로 흐름 개선</li></ol><a href="#flow-matching">Flow Matching으로 연결하기 →</a></article>
      </div>
      <p className="theory-note"><strong>학습 대상과 생성 동역학을 구별합니다.</strong> 위의 두 접근은 무엇을 예측하도록 학습하는지에 따른 구분입니다. 확률적 SDE와 결정적 ODE는 생성 시 사용하는 동역학의 구분입니다. Score를 학습한 모델 하나도 SDE와 ODE 양쪽으로 생성할 수 있습니다.</p>
    </Topic>
    <Topic id="diffusion-score" number="2" chapter="02" title="왜 노이즈 예측이 score 학습이 될까요?">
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
    <Topic id="diffusion-continuous" number="3" chapter="02" title="같은 score로 Reverse SDE와 PF ODE 만들기">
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
    <Topic id="flow-matching" number="4" chapter="02" title="Flow Matching: 속도장을 직접 학습하기">
      <p>Score로부터 ODE의 속도장을 구성하는 대신, 표본을 운반할 속도 vθ를 직접 학습할 수 있습니다. <strong>Flow Matching은 선택한 확률 경로를 따라 분포를 움직이는 벡터장을 회귀하는 방법</strong>입니다. 여기서는 이해하기 쉬운 선형 조건부 경로를 예로 듭니다.</p>
      <Formula name="fmPath" label="기본 예시: 독립적인 노이즈 z와 데이터 y를 짝지어 선형 보간" />
      <p>노이즈와 데이터 한 쌍을 잇는 직선의 속도는 y−z로 계산할 수 있습니다. 학습 시에는 s를 [0,1]에서 균등하게 뽑고, 경로 위의 위치와 시간을 입력받은 모델이 이 속도를 예측하도록 합니다.</p>
      <Formula name="fmLoss" label="Conditional Flow Matching의 선형 경로 목적함수" />
      <p>서로 다른 원본 쌍의 경로가 같은 위치 근처를 지나갈 수 있습니다. 모델은 가능한 쌍들의 속도를 평균한 주변 속도장을 학습하고, 생성 시에는 그 속도장을 ODE로 적분합니다.</p>
      <Formula name="fmMarginal" label="이상적인 회귀 해와 학습 후 생성 ODE" />
      <p className="theory-note"><strong>여기서는 생성 방향의 시간 s를 사용합니다.</strong> s = 0은 노이즈, s = 1은 데이터입니다. 앞의 SDE 시간 τ는 데이터 → 노이즈 방향이므로, 두 식을 비교할 때 시간 방향도 맞춰야 합니다.</p>
      <details className="theory-details"><summary>조건부 직선 경로를 쓰면 생성 궤적도 모두 직선일까요?</summary><p>각 (z,y) 쌍의 보간은 직선이지만, 학습되는 주변 속도장은 여러 조건부 속도를 평균한 것입니다. 그 장을 따라 적분한 개별 ODE 궤적은 휘어질 수 있습니다. 선형 조건부 경로를 골랐다고 한 번의 Euler step만으로 정확한 결과가 나오는 것은 아닙니다.</p><Formula name="continuity" /><p>이 연속방정식이 속도장과 전체 밀도 ρs의 변화를 연결합니다. 정확한 주변 속도장과 적절한 정칙성 아래에서는 정해 둔 중간 분포를 운반할 수 있습니다.</p></details>
      <details className="theory-details"><summary>PF ODE와 Flow Matching은 어떻게 연결되나요?</summary><p>PF ODE도 다음 속도장을 갖는 ODE입니다.</p><Formula name="pfVelocity" /><p>Score 접근은 이 속도를 score와 forward 계수로부터 구성하고, FM은 선택한 경로의 속도를 직접 회귀합니다. 같은 분포 경로와 일관된 시간 파라미터화를 사용하면 같은 속도장을 표현하도록 구성할 수 있습니다. 임의의 선형 FM과 VP diffusion이 자동으로 같은 중간 분포나 같은 속도장을 갖는 것은 아닙니다.</p><p>위 선형 CFM은 목표 속도를 바로 계산하므로 매 학습 업데이트에서 ODE를 적분할 필요가 없습니다. 학습 후 새로운 표본을 생성할 때는 ODE 적분이 필요합니다.</p></details>
    </Topic>
    <Topic id="reflow" number="5" chapter="02" title="Reflow: 학습된 흐름으로 짝을 다시 만들기">
      <p>이미 학습한 ODE가 있다면, 그 모델이 연결하는 시작점과 도착점을 새 학습 쌍으로 사용할 수 있습니다. <strong>Reflow는 이 짝으로 다시 속도장을 학습해, 더 곧고 적은 step으로 적분하기 쉬운 흐름을 만들려는 절차</strong>입니다. Rectified Flow에서 제안된 반복적인 rectification에 해당합니다.</p>
      <ol className="learning-loop"><li>학습된 teacher의 가중치를 고정합니다.</li><li>노이즈 z를 뽑고 teacher ODE를 적분해 도착점 ŷ를 만듭니다.</li><li>(z,ŷ)를 직선으로 연결하고, 그 변위 ŷ−z를 새 모델의 회귀 목표로 삼습니다.</li><li>Student를 학습한 뒤, 적은 적분 step에서도 teacher와 유사한 분포를 만드는지 확인합니다.</li></ol>
      <Formula name="reflowPair" label="Teacher ODE가 정의하는 새 endpoint coupling" />
      <Formula name="reflowPath" />
      <Formula name="reflowLoss" label="Teacher의 endpoint pair를 사용하는 Reflow 목적함수" />
      <p>기본 선형 FM에서 z와 실제 데이터 y를 독립적으로 짝지었다면, 여기서는 teacher가 실제로 연결한 (z,ŷ) 쌍을 사용합니다. 손실의 형태는 비슷하지만 <strong>쌍의 결합분포(coupling)가 바뀝니다.</strong> Pair를 준비하는 단계에서는 teacher의 ODE를 적분하는 비용이 듭니다.</p>
      <details className="theory-details"><summary>Reflow를 하면 한 step 생성이 보장되나요?</summary><p>이동이 충분히 직선에 가깝고 속도도 거의 일정하면, 전체 변위를 한 번의 Euler step으로 근사하기 쉬워집니다.</p><Formula name="eulerOneStep" /><p>하지만 한 번의 Reflow로 모든 궤적이 완벽히 직선이 되거나 한 step 생성 품질이 보장되지는 않습니다. 유한한 학습·회귀 오차와 적분 오차가 남고 teacher의 오류도 물려받을 수 있습니다. Reflow와 별도의 one-step distillation도 구별해야 합니다.</p></details>
      <p className="theory-note">Reflow의 도착점은 실제 데이터 y가 아니라 teacher가 생성한 ŷ입니다. 이상적인 조건에서 teacher의 끝점 주변 분포를 유지하는 것이 핵심이며, 같은 z가 student에서도 반드시 같은 개별 끝점으로 간다는 보장은 아닙니다. 실제 target 분포에 대한 정확도가 항상 개선되는 것도 아닙니다.</p>
      <div className="dynamics-summary"><h4>학습과 생성을 한눈에 정리하면</h4><div className="comparison-table-scroll" tabIndex={0} role="region" aria-label="생성 방식별 학습 대상과 동역학 비교"><table><thead><tr><th scope="col">방식</th><th scope="col">학습 대상</th><th scope="col">생성 동역학</th></tr></thead><tbody><tr><th scope="row">Score → Reverse SDE</th><td>Score / 노이즈 예측</td><td>확률적 SDE</td></tr><tr><th scope="row">Score → PF ODE</th><td>같은 score 모델</td><td>결정적 ODE</td></tr><tr><th scope="row">Flow Matching</th><td>선택한 경로의 속도</td><td>결정적 ODE</td></tr><tr><th scope="row">Reflow</th><td>Teacher pair로 재학습한 속도</td><td>개선된 흐름의 ODE</td></tr></tbody></table></div></div>
    </Topic>
    <div className="theory-references"><h4>수식의 출처와 더 읽을 거리</h4><p><a href="https://arxiv.org/abs/2011.13456">Song et al. (2021), Score-Based Generative Modeling through SDEs</a> — score, reverse-time SDE, probability flow ODE (§3–4, Appendix D).</p><p><a href="https://arxiv.org/abs/2210.02747">Lipman et al. (2023), Flow Matching for Generative Modeling</a> — 확률 경로와 조건부 벡터장 회귀.</p><p><a href="https://arxiv.org/abs/2209.03003">Liu et al. (2023), Flow Straight and Fast</a> — Rectified Flow와 Reflow.</p></div>
  </div>;
}
