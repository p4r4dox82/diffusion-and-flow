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
      <h4>속도를 배우는데, 왜 중간 경로부터 정할까요?</h4>
      <p>노이즈 분포와 데이터 분포라는 시작·끝만으로는 중간 위치에서 어떤 속도로 움직여야 하는지 정해지지 않습니다. 같은 목적지에 도달하는 흐름은 여러 개입니다. 속도 신경망 vθ(x,s)를 학습하려면 <strong>중간 시각 s의 입력 위치 x와 그 위치에서의 목표 속도</strong>가 필요합니다. 조건부 경로는 이 학습 예제를 계산할 수 있도록 우리가 정하는 규칙입니다.</p>
      <p>예를 들어 선형 경로에서는 노이즈 z와 데이터 y를 뽑아 xₛ = (1−s)z+sy로 중간 입력을 만들고, 미분한 y−z를 정답 속도로 씁니다. s = 0.5이면 두 끝점의 중간 위치에서 이 속도를 회귀합니다. 이는 실제 데이터가 그 노이즈에서 이동해 왔다는 관측 기록이 아니라, 학습을 위해 정의한 조건부 이동 예제입니다.</p>
      <ol className="learning-loop"><li>초기 노이즈 z와 실제 데이터 y를 뽑아 한 쌍을 만듭니다. 기본 예제에서는 서로 독립이고, Reflow에서는 직전 모델이 연결한 쌍을 씁니다.</li><li>미분 가능한 계수 a(s), b(s)를 정합니다. 보간 예제의 끝점 조건은 (a(0),b(0)) = (1,0), (a(1),b(1)) = (0,1)입니다.</li><li>임의의 시간 s를 뽑고 xₛ = a(s)z+b(s)y를 계산합니다. 미분 a′(s)z+b′(s)y가 그 예제의 목표 속도입니다.</li><li>신경망에 xₛ와 s를 주고 목표 속도와의 MSE를 줄입니다. 중간의 모든 시간을 순서대로 시뮬레이션할 필요는 없습니다.</li></ol>
      <Formula name="fmTrainingExample" label="조건부 보간 경로가 입력 위치와 정답 속도를 동시에 제공합니다. 본문의 예제에서 z와 y는 독립입니다." />
      <p>전체 중간 분포 pₛ는 많은 (z,y) 쌍을 같은 시간 s에서 보았을 때의 분포입니다. 서로 다른 쌍이 같은 위치를 지날 수 있으므로 신경망은 가능한 목표 속도들의 조건부 평균을 배웁니다. 생성할 때는 정답 데이터 y를 주지 않고 새 z만 뽑아 학습한 속도장을 적분합니다. 선택한 경로는 이 중간 분포와 학습 난이도·속도의 크기를 바꾸며, 실제 ODE 입자가 각 학습 쌍의 보간선을 그대로 따라간다는 보장은 없습니다.</p>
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
    <Topic id="flow-matching-results" number="2" chapter="03" title="Flow Matching 결과: VP·VE·Linear·Cos/Sin 비교">
      <p>VP 또는 VE를 선택하면 그 안에서 Linear와 Cos/Sin 두 그래프를 함께 보여줍니다. 별도의 Linear와 Cos/Sin 선택은 각각 선형·삼각함수 보간 경로로 독립 학습한 FM 결과입니다. 여기서는 해당 확산 경로로 학습한 FM 모델을 유지하고 시간 진행을 선형 또는 sin²(πs/2)로 바꿉니다. 위에서 설명한 노이즈·데이터 계수의 Linear/Cosine 보간과는 다른 비교입니다. 같은 목표 분포와 초기 입자로, 진행률에 따른 궤적과 histogram을 비교해 보세요.</p>
      <FlowPropagation />
    </Topic>
    <Topic id="reflow" number="3" chapter="03" title="Reflow: 학습된 흐름으로 짝을 다시 만들기">
      <p>이미 학습한 ODE가 있다면, 그 모델이 연결하는 시작점과 도착점을 새 학습 쌍으로 사용할 수 있습니다. <strong>Reflow는 이 짝으로 다시 속도장을 학습해, 더 곧고 적은 step으로 적분하기 쉬운 흐름을 만들려는 절차</strong>입니다. Rectified Flow에서 제안된 반복적인 rectification에 해당합니다.</p>
      <ol className="learning-loop"><li>학습된 teacher의 가중치를 고정합니다.</li><li>노이즈 z를 뽑고 teacher ODE를 적분해 도착점 ŷ를 만듭니다.</li><li>(z,ŷ)를 직선으로 연결하고, 그 변위 ŷ−z를 새 모델의 회귀 목표로 삼습니다.</li><li>Student를 학습한 뒤, 적은 적분 step에서도 teacher와 유사한 분포를 만드는지 확인합니다.</li></ol>
      <Formula name="reflowPair" label="Teacher ODE가 정의하는 새 endpoint coupling" />
      <Formula name="reflowPath" />
      <Formula name="reflowLoss" label="Teacher의 endpoint pair를 사용하는 Reflow 목적함수" />
      <p>기본 선형 FM에서 z와 실제 데이터 y를 독립적으로 짝지었다면, 여기서는 teacher가 실제로 연결한 (z,ŷ) 쌍을 사용합니다. 손실의 형태는 비슷하지만 <strong>쌍의 결합분포(coupling)가 바뀝니다.</strong> Pair를 준비하는 단계에서는 teacher의 ODE를 적분하는 비용이 듭니다.</p>
      <h4>왜 Reflow가 직선에 가까운 흐름을 만들까요?</h4>
      <p>Teacher가 시작점 Aₖ에서 끝점 Bₖ로 돌아가며 이동했더라도, 다음 학습에는 그 중간 궤적을 복사하지 않습니다. 두 끝점만 뽑아 Xₜᵏ = (1−t)Aₖ+tBₖ라는 직선을 다시 만들고, 시간 내내 일정한 변위 Dₖ = Bₖ−Aₖ를 목표 속도로 줍니다. Teacher의 우회를 버리고 시작점과 끝점을 바로 잇는 규칙을 새로 배우는 셈입니다. 아래 t는 정규화한 생성 진행률이며, k = 0은 원래 teacher의 endpoint pair로 수행하는 첫 Reflow에 대응합니다.</p>
      <Formula name="reflowConditionalMean" label="k번째 입력 쌍을 직선으로 보간하고, 그 조건부 평균 속도를 따라 새 ODE를 만듭니다." />
      <p>하지만 신경망은 두 끝점 자체가 아니라 현재 위치 x와 시간 t를 봅니다. 같은 시각·위치에 서로 다른 목표 속도가 모이면 하나를 모두 만족시킬 수 없습니다. 제곱오차의 최적해는 가능한 속도들의 조건부 평균입니다. 다음 분해에서 마지막 항을 0으로 만드는 w = vₖ가 이상적인 회귀 해가 됩니다.</p>
      <Formula name="reflowProjection" label="조건부 평균의 직교투영 성질. 정확한 회귀에서도 서로 다른 목표 속도의 조건부 분산은 남을 수 있습니다." />
      <p>따라서 학습 예제의 보간선이 직선이라는 사실만으로 새 ODE의 각 궤적이 즉시 직선이 되지는 않습니다. Reflow는 새 ODE가 실제로 연결한 (Z₀ᵏ,Z₁ᵏ)를 다음 끝점 쌍으로 사용해, 같은 과정을 반복합니다. 이때 연결 쌍 자체가 바뀌며, 이상적인 조건에서는 시작·도착 주변 분포를 유지하면서 운반 비용과 비직선성에 쓸 수 있는 여지를 줄입니다.</p>
      <h4>수학적으로 어떤 양이 줄어드나요?</h4>
      <p>여기서 직선은 공간적으로 곧은 경로이면서 시간에 대해서도 일정 속도로 움직이는 경로를 뜻합니다. 각 궤적의 평균 속도는 Z₁ᵏ−Z₀ᵏ이므로, 이 평균과 순간 속도의 차이를 전체 입자와 시간에 걸쳐 평균한 Sₖ를 정의합니다.</p>
      <Formula name="reflowStraightness" label="Sₖ는 속도에 기반한 평균 비직선성입니다. 0이면 거의 모든 입자가 일정 속도의 직선을 따릅니다." />
      <details className="theory-details"><summary>조건부 분산 분해로 보는 Reflow의 감소 관계</summary>
        <p>유한한 2차 모멘트, 필요한 적분 가능성·정칙성·ODE 해의 유일성, 정확한 조건부 평균 회귀와 연속시간 적분을 가정합니다. 이때 Zₜᵏ와 Xₜᵏ의 주변 분포가 같습니다. Cₖ는 입력 끝점 쌍의 평균 제곱 거리, Rₖ는 그 보간 위치만 보고는 구별할 수 없는 목표 속도의 평균 잔차입니다.</p>
        <Formula name="reflowEnergy" label="Cₖ의 감소량은 회귀의 조건부 분산 Rₖ와 새 ODE의 비직선성 Sₖ의 합입니다." />
        <p>조건부 평균의 분산 분해로 속도 에너지는 Cₖ−Rₖ가 됩니다. 또 Z₁ᵏ−Z₀ᵏ = ∫₀¹ Żₜᵏ dt이므로, 순간 속도에서 평균 속도를 뺀 제곱을 전개하면 Sₖ = 속도 에너지 − Cₖ₊₁입니다. 두 식을 합치면 위 감소 관계를 얻습니다. Cₖ₊₁ ≤ Cₖ는 각 회차의 Sₖ₊₁ ≤ Sₖ를 뜻하지 않습니다.</p>
      </details>
      <details className="theory-details"><summary>유한한 횟수 안에 무조건 완전한 직선이 될까요?</summary>
      <p><strong>일반적인 고차원 흐름에는 그런 유한 회차 보장이 없습니다.</strong> 위 관계를 N회 더하면 다음 상계를 얻습니다. 이는 처음 N개 중 가장 작은 평균 비직선성과 회차 평균이 O(1/N)으로 제어된다는 뜻입니다. 마지막 회차의 Sₙ이 매번 줄거나 각 입자의 오차가 매번 줄어든다는 뜻은 아닙니다.</p>
      <Formula name="reflowRate" label="이상적인 반복에서의 평균·최선 회차 상계. 모든 k에 대해 Sₖ₊₁ ≤ Sₖ라는 명제와 구별합니다." />
      <p>무한히 반복하고 같은 가정을 유지하면 비음수 Sₖ의 합이 유한하므로 Sₖ → 0입니다. 그러나 유한한 N에서 C₀/N은 보통 양수이므로 Sₖ = 0을 강제하지 않습니다. 이 결과만으로 끝점 결합이나 신경망 가중치가 하나의 해로 수렴한다거나, 유한 step 생성의 품질이 보장된다고 결론 내릴 수도 없습니다. 실제 학습에서는 회귀·표본·적분 오차가 더해져 이상적인 감소 관계 자체에도 오차가 생깁니다.</p>
      <details className="theory-details"><summary>현재 1D 실험에는 특별한 점이 있나요?</summary>
        <p>있습니다. 고정한 목표 조건에서 1차원 ODE의 해가 유일하면 서로 다른 입자의 순서가 뒤집히지 않습니다. 따라서 정확한 teacher의 끝점 함수 T(z)는 단조 증가합니다. z와 T(z)를 잇는 보간 Fₜ도 t &lt; 1에서 일대일이므로, 같은 중간 위치에서 서로 다른 목표 속도가 충돌하지 않습니다.</p>
        <Formula name="reflowOneDimensional" label="순서를 보존하는 1D teacher에서는 정확한 Reflow 한 번으로 이미 직선 흐름을 얻을 수 있습니다." />
        <p>즉, 현재의 1D 조건부 실험에서는 정확한 회귀·적분을 가정할 때 한 번이면 충분할 수 있습니다. 화면에서 1·3·5·10회 결과가 계속 바뀌거나 오차가 남는 것은 고차원 이론상 여러 번이 반드시 필요해서가 아니라, 유한한 신경망 학습과 샘플·적분 근사의 영향을 보여줍니다. 이는 일반 차원에서 유한 회차 직선화를 보장하지 않는다는 설명과 모순되지 않습니다.</p>
      </details>
      </details>
      <p className="small">근거: <a href="https://arxiv.org/abs/2209.03003">Liu, Gong &amp; Liu, Flow Straight and Fast, §3</a>. 위 식은 끝점 비용·조건부 분산·속도 에너지를 사용해 직선화 상계를 풀어 쓴 것입니다.</p>
      <details className="theory-details"><summary>Reflow를 하면 한 step 생성이 보장되나요?</summary><p>이동이 충분히 직선에 가깝고 속도도 거의 일정하면, 전체 변위를 한 번의 Euler step으로 근사하기 쉬워집니다.</p><Formula name="eulerOneStep" /><p>하지만 한 번의 Reflow로 모든 궤적이 완벽히 직선이 되거나 한 step 생성 품질이 보장되지는 않습니다. 유한한 학습·회귀 오차와 적분 오차가 남고 teacher의 오류도 물려받을 수 있습니다. Reflow와 별도의 one-step distillation도 구별해야 합니다.</p></details>
      <h4>이전 모델의 sampling 결과가 다음 학습의 정답이 됩니다</h4>
      <p>목표 조건(weight·mean·variance)을 하나로 고정하고, 원래 teacher를 k = 0, Reflow k회 모델의 생성 함수를 Ψₖ라고 하겠습니다. 이 함수는 학습한 속도장을 적분해 시작 노이즈를 도착점으로 보냅니다. qₖ는 이 모델이 만드는 전체 생성 분포이며, #는 입력 분포를 함수로 이동시키는 pushforward를 뜻합니다.</p>
      <Formula name="reflowGeneratedMarginal" label="학습한 teacher의 생성 분포 qₖ는 실제 목표 분포와 정확히 같지 않을 수 있습니다." />
      <p>다음 Reflow에서는 실제 데이터 y를 새로 뽑는 대신, teacher에서 생성한 ŷₖ = Ψₖ(z)를 도착점으로 사용합니다. 두 끝점을 선형으로 연결하고, 그 변위를 정답 속도로 회귀합니다. 아래는 표본 평균으로 근사하기 전의 기대 손실입니다.</p>
      <Formula name="reflowGeneratedLoss" label="다음 student의 정답 도착점은 실제 데이터가 아니라 이전 모델의 생성 표본입니다." />
      <p><strong>이 단계를 정확하게 풀어도 보존되는 도착 분포는 p_data가 아니라 qₖ입니다.</strong> 정확한 조건부 평균 속도와 ODE 해의 존재·유일성 등 주변 분포 보존에 필요한 가정을 두면, 이상적인 student의 생성 분포는 다음과 같습니다. 별표는 해당 Reflow 단계를 오차 없이 수행한 경우를 나타냅니다.</p>
      <Formula name="reflowInheritedMarginal" label="이상적인 Reflow도 teacher의 기존 분포 오차를 자동으로 교정하지는 않습니다." />
      <p>따라서 핵심은 sampling 자체가 아니라 <strong>근사 모델에서 sampling한 결과를 다음 회차의 정답으로 재사용한다는 점</strong>입니다. 무한히 많은 teacher 표본을 사용하더라도 그 표본의 분포는 qₖ입니다. 유한한 pair 수에 따른 표본 근사, 신경망 회귀와 수치적분은 여기에 추가 오차를 만들 수 있습니다. 이 목적함수에는 원래 데이터 분포와의 차이를 직접 교정하는 항이 없습니다.</p>
      <details className="theory-details"><summary>분포 오차의 계승과 누적을 부등식으로 보면</summary>
        <p>유한한 1차 모멘트를 가정하고, W₁을 두 분포 사이의 Wasserstein-1 거리로 둡니다. eₖ는 실제 목표와의 오차, δₖ는 다음 student의 분포가 teacher의 분포에서 달라진 정도입니다. δₖ에는 유한한 표본·모델 학습·수치적분의 영향이 함께 반영됩니다. 삼각부등식과 역삼각부등식으로 다음 관계를 얻습니다.</p>
        <Formula name="reflowErrorBudget" label="기존 오차에 회차별 분포 변화가 더해질 수 있다는 상계이며, 오차가 반드시 증가한다는 식은 아닙니다." />
        <p>정확한 Reflow이면 δₖ = 0이므로 eₖ₊₁ = eₖ입니다. 실제 학습에서는 오차가 커질 수도, 우연히 작아질 수도 있습니다. 위 상계는 오차 누적의 가능성을 설명하지만, 회차마다 단조롭게 나빠지거나 반드시 개선된다는 보장은 주지 않습니다.</p>
      </details>
      <p className="small">강의 자료 lec04-flow-based, 슬라이드 82/83 「Caveat: in practice the coupling is model-generated」의 설명을 바탕으로 정리했습니다. W₁ 부등식은 그 분포 오차의 관계를 삼각부등식으로 풀어 쓴 것입니다.</p>
      <p className="theory-note"><strong>아래에서는 궤적과 histogram을 함께 읽어 주세요.</strong> RMSE는 각 모델 자신의 시작점·끝점을 잇는 직선과의 차이이므로, 도착점이 잘못되어도 작아질 수 있습니다. 회차가 늘며 RMSE가 줄어도 histogram의 봉우리 위치·폭·비중이 목표 밀도와 달라진다면, 경로는 곧아졌지만 분포 오차는 커진 것입니다. Reflow 횟수 증가나 one-step 생성만으로 품질 개선이 보장되지는 않습니다.</p>
      <h4>경로가 직선에 가까워져도 생성 오차는 남을 수 있습니다</h4>
      <p>Reflow가 개선하려는 것은 <strong>이동 경로를 더 곧고 적분하기 쉽게 만드는 것</strong>입니다. 최종 분포가 실제 데이터에 얼마나 가까운지는 별도로 확인해야 합니다. 잘못된 도착점으로 향하는 경로도 직선일 수 있으므로, 직선성이 높다고 생성 정확도까지 높다는 뜻은 아닙니다.</p>
    </Topic>
    <Topic id="reflow-results" number="4" chapter="03" title="Reflow 결과: 경로별 1·3·5·10회 비교"><p>Linear·Cos/Sin·VP·VE 중 teacher 경로를 고르고, 해당 teacher에서 순차 학습한 Reflow 1·3·5·10회를 비교합니다. 같은 목표 분포와 초기 입자를 유지하며 teacher의 학습 시간에 맞춰 적분합니다. 각 학생은 직전 모델이 만든 endpoint pair를 선형으로 연결해 학습했습니다.</p><FlowPropagation variant="reflow" /></Topic>
      <div className="dynamics-summary"><h4>학습과 생성을 한눈에 정리하면</h4><div className="comparison-table-scroll" tabIndex={0} role="region" aria-label="생성 방식별 학습 대상과 동역학 비교"><table><thead><tr><th scope="col">방식</th><th scope="col">학습 대상</th><th scope="col">생성 동역학</th></tr></thead><tbody><tr><th scope="row">Score → Reverse SDE</th><td>Score / 노이즈 예측</td><td>확률적 SDE</td></tr><tr><th scope="row">Score → PF ODE</th><td>같은 score 모델</td><td>결정적 ODE</td></tr><tr><th scope="row">Flow Matching</th><td>선택한 경로의 속도</td><td>결정적 ODE</td></tr><tr><th scope="row">Reflow</th><td>Teacher pair로 재학습한 속도</td><td>개선된 흐름의 ODE</td></tr></tbody></table></div></div>
    <div className="theory-references"><h4>수식의 출처와 더 읽을 거리</h4><p><a href="https://arxiv.org/abs/2210.02747">Lipman et al. (2023), Flow Matching for Generative Modeling</a> — 확률 경로와 조건부 벡터장 회귀.</p><p><a href="https://arxiv.org/abs/2209.03003">Liu et al. (2023), Flow Straight and Fast</a> — Rectified Flow와 Reflow.</p></div>
  </div>;
}
