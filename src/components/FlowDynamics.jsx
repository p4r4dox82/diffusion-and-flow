import { useEffect } from 'react';
import { Formula, Topic } from './TheoryTopic.jsx';
import FlowPropagation from './FlowPropagation.jsx';
import { flowSections } from '../data/diffusionMath.js';

export default function FlowDynamics() {
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!flowSections.some(([sectionId]) => sectionId === id)) return;
    const frame = requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: 'instant', block: 'start' }));
    return () => cancelAnimationFrame(frame);
  }, []);
  return <div className="flow-dynamics">
    <nav className="theory-index" aria-label="Chapter 03 안에서 이동">{flowSections.map(([id,title],i) => <a key={id} href={`#${id}`}><span>03.{i+1}</span>{title}</a>)}</nav>
    <Topic id="flow-matching" number="1" chapter="03" title="Flow Matching: 속도장을 직접 학습하기">
      <p>Score로부터 ODE의 속도장을 구성하는 대신, 표본을 운반할 속도 vθ를 직접 학습할 수 있습니다. <strong>Flow Matching은 선택한 확률 경로를 따라 분포를 움직이는 벡터장을 회귀하는 방법</strong>입니다. 여기서는 노이즈 z와 데이터 y를 독립적으로 짝짓고, Linear·Cosine/Sine 보간을 살펴본 뒤, VP·VE 확산 경로로 확장합니다.</p>
      <Formula name="fmGeneralPath" label="노이즈와 데이터를 섞는 두 계수 a(s), b(s)와 목표 속도" />
      <p className="theory-note"><strong>두 방식 모두 생성 시간 s = 0 → 1로 진행합니다.</strong> s = 0에서는 노이즈만 있고 s = 1에서는 데이터에 도달합니다. 진행할수록 노이즈의 계수 a는 줄어들고, 데이터의 계수 b는 0에서 1로 점진적으로 커집니다. 앞의 SDE 시간 τ와는 방향이 반대입니다.</p>
      <div className="dynamics-pair fm-path-explanations">
        <article><h4>Linear · 일정한 비율로 섞기</h4><p>a(s) = 1−s, b(s) = s로 정합니다. 데이터의 기여가 시간에 비례해 커지고 노이즈의 기여는 같은 비율로 줄어듭니다. 각 (z,y) 쌍을 연결하는 조건부 경로는 직선이고, 목표 속도 y−z는 시간에 따라 바뀌지 않습니다.</p><Formula name="fmPath" label="선형 경로: x₀ = z에서 x₁ = y까지 일정한 조건부 속도" /></article>
        <article><h4>Cosine / Sine · 곡선 형태의 계수로 섞기</h4><p>a(s) = cos(πs/2), b(s) = sin(πs/2)로 정합니다. s가 0에서 1로 증가하면 각도는 0에서 π/2까지 변합니다. 이 구간에서 cosine 계수는 1 → 0으로 감소하고, sine 계수는 0 → 1로 증가합니다. 따라서 데이터가 점진적으로 드러나는 생성 방향은 Linear와 같습니다.</p><Formula name="fmCosinePath" label="Cosine/Sine 조건부 경로: 한 주기가 아닌 0 → π/2 구간 사용" /><p>신경망의 목표값은 이 경로를 시간으로 미분한 속도입니다. 계수의 변화율이 일정하지 않으므로, 조건부 목표 속도도 시간에 따라 달라집니다.</p><Formula name="fmCosineVelocity" label="두 계수를 미분해 얻은 Cosine/Sine 목표 속도" /></article>
      </div>
      <Formula name="fmCosineEndpoints" label="두 경로가 공유하는 시작점과 끝점" />
      <div className="dynamics-summary"><h4>중간 시간에서 섞이는 비율은 다릅니다</h4><div className="comparison-table-scroll" tabIndex={0} role="region" aria-label="Linear와 Cosine/Sine의 시간별 혼합 계수"><table><thead><tr><th scope="col">생성 시간 s</th><th scope="col">Linear (a, b)</th><th scope="col">Cosine / Sine (a, b)</th></tr></thead><tbody><tr><th scope="row">0 · 노이즈</th><td>(1, 0)</td><td>(1, 0)</td></tr><tr><th scope="row">0.5 · 중간</th><td>(0.5, 0.5)</td><td>(약 0.707, 약 0.707)</td></tr><tr><th scope="row">1 · 데이터</th><td>(0, 1)</td><td>(0, 1)</td></tr></tbody></table></div></div>
      <p>같은 시작 분포와 목표 분포를 사용하더라도 중간의 혼합 계수와 속도가 다르므로, 중간 분포와 학습된 ODE 궤적도 달라질 수 있습니다. 어느 경로를 택하든 학습 시에는 s를 [0,1]에서 균등하게 뽑고, 해당 위치와 시간에서 목표 속도 uₛ를 예측하도록 합니다.</p>
      <Formula name="fmGeneralLoss" label="Linear와 Cosine/Sine에 공통으로 사용하는 속도 회귀 목적함수" />
      <p>서로 다른 원본 쌍의 경로가 같은 위치 근처를 지나갈 수 있습니다. 모델은 가능한 쌍들의 조건부 속도를 평균한 주변 속도장을 학습하고, 생성 시에는 그 속도장을 ODE로 적분합니다.</p>
      <Formula name="fmGeneralMarginal" label="선택한 조건부 경로에 대응하는 이상적인 회귀 해와 생성 ODE" />
      <h4>VP·VE 확산 경로에서도 속도를 직접 배울 수 있습니다</h4>
      <p>FM은 Linear·Cosine/Sine 보간에 한정되지 않습니다. Chapter 02의 forward 확산 경로를 생성 방향 u = 1−τ로 뒤집고, 그 조건부 경로의 시간 미분을 목표 속도로 사용할 수도 있습니다. 이때 α는 데이터 계수이고 σ는 노이즈 표준편차입니다.</p>
      <Formula name="fmDiffusionPath"/><Formula name="fmDiffusionVelocity" label="Prime은 forward 시간 τ에 대한 미분이며, 생성 시간 u로 바꾸면서 음의 부호가 붙습니다."/>
      <div className="dynamics-pair"><article><h4>VP 경로 FM</h4><p>α²+σ²=1인 VP 확산 커널을 사용합니다. 생성 방향에서는 데이터 계수가 커지고 노이즈 계수가 줄어듭니다. 표준편차 1의 Gaussian prior에서 시작해 u = 0 → 0.999로 적분합니다.</p></article><article><h4>VE 경로 FM</h4><p>데이터 계수 α는 1로 유지하고, 큰 노이즈를 점차 줄이는 경로입니다. 이 실험의 시작 노이즈 표준편차는 약 20입니다. Linear·Cosine처럼 처음 데이터 계수가 0인 경로와는 구별합니다.</p></article></div>
      <details className="theory-details"><summary>이 실험에서 VP·VE velocity를 어떻게 학습하나요?</summary><p>시간에 따라 목표 속도의 크기가 크게 달라지므로, 알려진 계수를 분리해 신경망 hθ를 학습합니다. VP와 VE에서 사용하는 물리적 velocity는 다음과 같습니다.</p><Formula name="fmVpVelocity" label="VP: k(τ) = β(τ) / [2σ(τ)]"/><Formula name="fmVeVelocity" label="VE: k(τ) = g²(τ) / [2σ(τ)]"/><Formula name="fmWeightedLoss"/><p>정규화된 목표는 −z입니다. 이는 시간 가중치를 둔 conditional velocity MSE이며, 가중치 없는 원래 velocity MSE와 시간별 비중이 같지는 않습니다. 같은 확산 경로의 노이즈 예측·score 학습과 수학적으로 연결되지만, 여기의 FM 네트워크는 독립적으로 초기화·학습했습니다. 기존 score 가중치나 출력은 사용하지 않습니다.</p><p>생성은 τ = 0.001에서 멈추어 끝점의 특이한 계수를 피합니다. Gaussian 초기화에는 유한한 종단시간의 근사가 있고, 학습·보간·적분 오차도 남습니다.</p></details>
      <details className="theory-details"><summary>조건부 직선 경로를 쓰면 생성 궤적도 모두 직선일까요?</summary><p>각 (z,y) 쌍의 보간은 직선이지만, 학습되는 주변 속도장은 여러 조건부 속도를 평균한 것입니다. 그 장을 따라 적분한 개별 ODE 궤적은 휘어질 수 있습니다. 선형 조건부 경로를 골랐다고 한 번의 Euler step만으로 정확한 결과가 나오는 것은 아닙니다.</p><Formula name="continuity" /><p>이 연속방정식이 속도장과 전체 밀도 ρs의 변화를 연결합니다. 정확한 주변 속도장과 적절한 정칙성 아래에서는 정해 둔 중간 분포를 운반할 수 있습니다.</p></details>
      <details className="theory-details"><summary>PF ODE와 Flow Matching은 어떻게 연결되나요?</summary><p>PF ODE도 다음 속도장을 갖는 ODE입니다.</p><Formula name="pfVelocity" /><p>Score 접근은 이 속도를 score와 forward 계수로부터 구성하고, FM은 선택한 경로의 속도를 직접 회귀합니다. 같은 분포 경로와 일관된 시간 파라미터화를 사용하면 같은 속도장을 표현하도록 구성할 수 있습니다. 임의의 선형 FM과 VP diffusion이 자동으로 같은 중간 분포나 같은 속도장을 갖는 것은 아닙니다.</p><p>여기서 다룬 두 CFM 경로는 목표 속도를 바로 계산하므로 매 학습 업데이트에서 ODE를 적분할 필요가 없습니다. 학습 후 새로운 표본을 생성할 때는 ODE 적분이 필요합니다.</p></details>
    </Topic>
    <Topic id="flow-matching-results" number="2" chapter="03" title="Flow Matching 결과: VP·VE별 Linear · Cos/Sin 비교">
      <p>VP 또는 VE를 선택하면 그 안에서 Linear와 Cos/Sin 두 그래프를 함께 보여줍니다. 여기서는 해당 확산 경로로 학습한 FM 모델을 유지하고 시간 진행을 선형 또는 sin²(πs/2)로 바꿉니다. 위에서 설명한 노이즈·데이터 계수의 Linear/Cosine 보간과는 다른 비교입니다. 같은 목표 분포와 초기 입자로, 진행률에 따른 궤적과 histogram을 비교해 보세요.</p>
      <FlowPropagation />
    </Topic>
    <Topic id="reflow" number="3" chapter="03" title="Reflow: 학습된 흐름으로 짝을 다시 만들기">
      <p>이미 학습한 ODE가 있다면, 그 모델이 연결하는 시작점과 도착점을 새 학습 쌍으로 사용할 수 있습니다. <strong>Reflow는 이 짝으로 다시 속도장을 학습해, 더 곧고 적은 step으로 적분하기 쉬운 흐름을 만들려는 절차</strong>입니다. Rectified Flow에서 제안된 반복적인 rectification에 해당합니다.</p>
      <ol className="learning-loop"><li>학습된 teacher의 가중치를 고정합니다.</li><li>노이즈 z를 뽑고 teacher ODE를 적분해 도착점 ŷ를 만듭니다.</li><li>(z,ŷ)를 직선으로 연결하고, 그 변위 ŷ−z를 새 모델의 회귀 목표로 삼습니다.</li><li>Student를 학습한 뒤, 적은 적분 step에서도 teacher와 유사한 분포를 만드는지 확인합니다.</li></ol>
      <Formula name="reflowPair" label="Teacher ODE가 정의하는 새 endpoint coupling" />
      <Formula name="reflowPath" />
      <Formula name="reflowLoss" label="Teacher의 endpoint pair를 사용하는 Reflow 목적함수" />
      <p>기본 선형 FM에서 z와 실제 데이터 y를 독립적으로 짝지었다면, 여기서는 teacher가 실제로 연결한 (z,ŷ) 쌍을 사용합니다. 손실의 형태는 비슷하지만 <strong>쌍의 결합분포(coupling)가 바뀝니다.</strong> Pair를 준비하는 단계에서는 teacher의 ODE를 적분하는 비용이 듭니다.</p>
      <details className="theory-details"><summary>Reflow를 하면 한 step 생성이 보장되나요?</summary><p>이동이 충분히 직선에 가깝고 속도도 거의 일정하면, 전체 변위를 한 번의 Euler step으로 근사하기 쉬워집니다.</p><Formula name="eulerOneStep" /><p>하지만 한 번의 Reflow로 모든 궤적이 완벽히 직선이 되거나 한 step 생성 품질이 보장되지는 않습니다. 유한한 학습·회귀 오차와 적분 오차가 남고 teacher의 오류도 물려받을 수 있습니다. Reflow와 별도의 one-step distillation도 구별해야 합니다.</p></details>
      <p className="theory-note">Reflow의 도착점은 실제 데이터 y가 아니라 teacher가 생성한 ŷ입니다. 이상적인 조건에서 teacher의 끝점 주변 분포를 유지하는 것이 핵심이며, 같은 z가 student에서도 반드시 같은 개별 끝점으로 간다는 보장은 아닙니다. 실제 target 분포에 대한 정확도가 항상 개선되는 것도 아닙니다.</p>
    </Topic>
    <Topic id="reflow-results" number="4" chapter="03" title="Reflow 결과: VP·VE × Linear·Cos/Sin, 1·2·3회 비교"><p>먼저 VP 또는 VE를 선택하고, 다음으로 Linear 또는 Cos/Sin 시간 진행을 선택합니다. 총 네 조합에서 Teacher와 Reflow 1·2·3회를 비교할 수 있습니다. 각 회차는 직전 모델의 끝점 쌍을 잇는 선형 경로로 학습했습니다. 두 번째 선택은 같은 체크포인트의 시간 진행을 바꾸며, 별도의 Cos/Sin 보간 학습을 뜻하지 않습니다.</p><FlowPropagation variant="reflow" /></Topic>
      <div className="dynamics-summary"><h4>학습과 생성을 한눈에 정리하면</h4><div className="comparison-table-scroll" tabIndex={0} role="region" aria-label="생성 방식별 학습 대상과 동역학 비교"><table><thead><tr><th scope="col">방식</th><th scope="col">학습 대상</th><th scope="col">생성 동역학</th></tr></thead><tbody><tr><th scope="row">Score → Reverse SDE</th><td>Score / 노이즈 예측</td><td>확률적 SDE</td></tr><tr><th scope="row">Score → PF ODE</th><td>같은 score 모델</td><td>결정적 ODE</td></tr><tr><th scope="row">Flow Matching</th><td>선택한 경로의 속도</td><td>결정적 ODE</td></tr><tr><th scope="row">Reflow</th><td>Teacher pair로 재학습한 속도</td><td>개선된 흐름의 ODE</td></tr></tbody></table></div></div>
    <div className="theory-references"><h4>수식의 출처와 더 읽을 거리</h4><p><a href="https://arxiv.org/abs/2210.02747">Lipman et al. (2023), Flow Matching for Generative Modeling</a> — 확률 경로와 조건부 벡터장 회귀.</p><p><a href="https://arxiv.org/abs/2209.03003">Liu et al. (2023), Flow Straight and Fast</a> — Rectified Flow와 Reflow.</p></div>
  </div>;
}
