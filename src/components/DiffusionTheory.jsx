import { useEffect, useMemo, useState } from 'react';
import MathFormula from './Math.jsx';
import { introSections } from '../data/diffusionMath.js';
import { Formula, Topic } from './TheoryTopic.jsx';

function NoiseSchedule({ steps }) {
  const [time, setTime] = useState(Math.round(steps / 2));
  const schedule = useMemo(() => {
    const f = t => Math.cos((t / steps + .008) / 1.008 * Math.PI / 2) ** 2;
    const values = [1];
    for (let t = 1; t <= steps; t++) {
      const beta = Math.min(.999, Math.max(.0001, 1 - f(t) / f(t - 1)));
      values.push(values[t - 1] * (1 - beta));
    }
    return values;
  }, [steps]);
  const t = Math.min(time, steps);
  const alpha = schedule[t];
  const snr = t === 0 ? '∞' : (alpha / (1 - alpha)).toPrecision(3);
  return <div className="schedule-demo">
    <div className="visual-heading"><strong>시간을 바꾸면 두 계수가 어떻게 달라질까요?</strong><span>MNIST 코드와 같은 cosine schedule</span></div>
    <label className="timeline">확산 시간<input type="range" min="0" max={steps} step="1" value={t} onChange={e => setTime(Number(e.target.value))} /><output>t = {t} / {steps}</output></label>
    <dl className="schedule-values"><div><dt>데이터에 곱하는 계수</dt><dd><MathFormula tex={String.raw`\sqrt{\bar\alpha_t}=${Math.sqrt(alpha).toFixed(4)}`} /></dd></div><div><dt>노이즈에 곱하는 계수</dt><dd><MathFormula tex={String.raw`\sqrt{1-\bar\alpha_t}=${Math.sqrt(1-alpha).toFixed(4)}`} /></dd></div></dl>
    <p className="small">계수 제곱의 비로 정의한 스케줄 SNR = {snr}. 학습 중에는 이 범위의 여러 시간에서 노이즈를 예측합니다.</p>
  </div>;
}

export default function DiffusionTheory({ steps = 200 }) {
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!introSections.some(([sectionId]) => sectionId === id)) return;
    const frame = requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: 'instant', block: 'start' }));
    return () => cancelAnimationFrame(frame);
  }, []);
  return <div className="diffusion-theory">
    <nav className="theory-index" aria-label="Diffusion 소개 안에서 이동">{introSections.map(([id, title], i) => <a key={id} href={`#${id}`}><span>00.{i+1}</span>{title}</a>)}</nav>
    <Topic id="diffusion-goal" number="1" title="생성 모델이 배워야 하는 것은 무엇일까요?">
      <p>MNIST의 손글씨 한 장을 784차원 벡터로 생각해 봅시다. 각 좌표는 픽셀 하나입니다. 실제 데이터에는 숫자처럼 보이는 픽셀 조합이 많이 나타나지만, 784개 값을 무작위로 뽑으면 대부분 잡음이 됩니다. 생성 모델의 목표는 이 <strong>데이터의 확률분포</strong>를 배워 새로운 표본을 만드는 것입니다.</p>
      <Formula name="data" label="원본 데이터의 분포와 생성에 사용할 Gaussian prior" />
      <p>Diffusion은 복잡한 데이터 분포를 곧바로 다루는 대신, 데이터를 조금씩 흐트러뜨려 단순한 Gaussian에 가까워지는 과정을 정합니다. 그리고 그 확산을 되돌리는 국소적인 전이를 학습합니다. 생성 시에는 학습 이미지 한 장을 입력하는 대신, 새로 뽑은 노이즈에서 출발합니다.</p>
      <div className="notation-box"><h4>이 장에서 사용하는 표기</h4><dl>
        <div><dt><MathFormula tex="x_0,\;x_t,\;x_T" /></dt><dd>깨끗한 데이터, 중간의 noisy data, 마지막 노이즈 상태. 아래첨자는 시간이며 숫자 클래스가 아닙니다.</dd></div>
        <div><dt><MathFormula tex="q,\;p_\theta" /></dt><dd>미리 정한 forward 과정과 신경망으로 학습하는 생성 과정입니다.</dd></div>
        <div><dt><MathFormula tex="\beta_t,\;\alpha_t,\;\bar\alpha_t" /></dt><dd>βₜ는 한 단계의 노이즈 분산, αₜ는 1−βₜ, ᾱₜ는 αₜ의 누적 곱입니다.</dd></div>
        <div><dt><MathFormula tex="\epsilon,\;\epsilon_\theta,\;I" /></dt><dd>표준정규 노이즈, 신경망이 예측한 노이즈, 단위행렬입니다. θ는 학습할 가중치입니다.</dd></div>
      </dl></div>
      <p className="theory-note">DDPM에서 t는 0 → T가 데이터 → 노이즈, T → 0이 생성 방향입니다. MNIST 픽셀은 학습 전에 [−1, 1]로 정규화합니다.</p>
    </Topic>
    <Topic id="diffusion-forward" number="2" title="Forward process: 숫자를 조금씩 노이즈로 바꾸기">
      <p>매 단계에서 픽셀값에 1보다 작은 계수를 곱하고 독립적인 Gaussian 노이즈를 더합니다. 이 전이들의 연쇄가 Markov chain입니다. 다음 상태는 현재 상태에만 의존하며, 이 과정의 스케줄 자체는 신경망이 학습하지 않습니다.</p>
      <Formula name="forward" label="한 단계 forward 전이의 조건부 확률분포" />
      <Formula name="transition" label="같은 전이를 실제 표본으로 쓰는 방법" />
      <p><MathFormula tex={String.raw`\sqrt{1-\beta_t}`} />는 기존 신호를 줄이고, <MathFormula tex={String.raw`\sqrt{\beta_t}`} />는 새 노이즈의 크기를 정합니다. β가 클수록 한 번에 더 많이 흐트러집니다. 다음처럼 누적 계수를 정의하면 여러 단계의 결과를 간단히 쓸 수 있습니다.</p>
      <Formula name="alpha" />
      <Formula name="marginal" label="원본 한 장이 주어졌을 때, 임의의 시간 t에서의 분포" />
      <Formula name="reparameterize" label="중간 단계를 전부 계산하지 않고 xₜ를 바로 만드는 공식" />
      <p>이 ε는 t단계까지 쌓인 노이즈를 하나의 표준정규 변수로 표현한 것입니다. <MathFormula tex={String.raw`\bar\alpha_t\approx1`} />이면 원본의 영향이 크고, <MathFormula tex={String.raw`\bar\alpha_t\approx0`} />이면 원본과 거의 관계없는 노이즈가 됩니다. 마지막 상태가 충분히 Gaussian에 가까워지도록 스케줄과 T를 선택합니다.</p>
      <NoiseSchedule steps={steps} />
      <details className="theory-details"><summary>왜 누적 노이즈의 분산이 1 − ᾱₜ일까요?</summary><p>독립 Gaussian의 합은 Gaussian입니다. 이전 단계의 조건부 분산에 αₜ를 곱하고 새 노이즈 분산 βₜ를 더하면 다음 관계를 얻습니다. 평균도 단계마다 √αₜ만큼 곱해져 √ᾱₜ x₀가 됩니다.</p><Formula name="gaussianVariance" /><p>이 식은 한 원본에 조건을 건 분포를 설명합니다. 여러 종류의 숫자를 섞은 전체 중간 분포 qₜ가 모든 시간에서 단일 Gaussian이라는 뜻은 아닙니다.</p></details>
    </Topic>
    <Topic id="diffusion-learning" number="3" title="Training: 지금 섞여 있는 노이즈를 예측하기">
      <p>학습할 때는 원본 x₀를 알고 있고, 직접 추가한 ε도 알고 있습니다. 따라서 시간을 무작위로 뽑아 xₜ를 만든 뒤, 신경망이 예측한 노이즈와 실제 ε의 차이를 줄일 수 있습니다. U-Net은 <strong>noisy image와 시간</strong>을 입력받아 이미지와 같은 크기의 노이즈 벡터를 출력합니다.</p>
      <Formula name="loss" label="DDPM에서 널리 사용하는 단순화된 노이즈 예측 목적함수" />
      <ol className="learning-loop"><li>학습 데이터에서 x₀ 한 묶음을 뽑습니다.</li><li>각 이미지마다 t를 1,…,T에서 균등하게 뽑고 ε ∼ N(0,I)를 새로 만듭니다.</li><li>Forward 공식으로 xₜ를 만들고 εθ(xₜ,t)를 계산합니다.</li><li>예측과 ε의 평균제곱오차(MSE)를 역전파해 θ를 갱신합니다.</li></ol>
      <p>한 번의 학습 업데이트에서 생성 과정 전체를 역전파할 필요는 없습니다. 여러 시간의 denoising 문제를 반복해 학습하고, 생성할 때 이 함수를 여러 번 호출합니다. MNIST의 숫자 라벨은 이 unconditional 모델의 입력에 포함하지 않습니다.</p>
      <details className="theory-details"><summary>이 손실은 likelihood와 어떻게 연결되나요?</summary><p>DDPM은 중간 변수 x₁,…,xT를 갖는 잠재변수 모델입니다. Forward 분포 q를 보조분포로 사용하면 Jensen 부등식에서 음의 로그 likelihood의 상한을 얻습니다.</p><Formula name="elbo" /><Formula name="elboTerms" /><p>KL 항들은 학습된 역전이가 원본을 알고 계산한 posterior에 가까워지도록 합니다. 고정 분산과 노이즈 예측 파라미터화를 사용하면 시간별 가중치가 붙은 MSE가 나옵니다. 위 Lsimple은 그 가중치를 단순화한 목적함수이며, 원래 variational bound와 수치적으로 동일한 식은 아닙니다.</p></details>
    </Topic>
    <Topic id="diffusion-reverse" number="4" title="Reverse process: 새 노이즈에서 새 숫자로">
      <p>생성할 때는 x₀를 모릅니다. 먼저 xT를 Gaussian에서 뽑고, 학습한 역전이를 T번 적용합니다. 실제 역조건부 분포 q(xₜ₋₁|xₜ)는 일반적으로 복잡하므로 DDPM에서는 이를 Gaussian 전이로 모델링합니다.</p>
      <Formula name="model" />
      <Formula name="reverse" label="이 예시에서는 posterior variance를 고정해 사용하는 Gaussian 역전이를 설명합니다." />
      <Formula name="mean" label="예측한 노이즈로 역전이의 평균을 계산" />
      <Formula name="variance" label="t > 1에서는 z ∼ N(0,I)를 새로 뽑고, 마지막 t = 1에서는 z = 0으로 설정" />
      <p>예측한 노이즈로 평균을 보정한 뒤, 해당 단계의 분산에 맞는 무작위성을 더합니다. 따라서 생성은 단순히 같은 양의 노이즈를 계속 빼는 연산이 아닙니다. αₜ와 ᾱₜ에 따른 재조정도 필요합니다. 마지막 단계에는 추가 노이즈를 넣지 않습니다.</p>
      <p className="theory-note"><strong>원래 이미지로 되감는 것과는 다릅니다.</strong> 같은 noisy image와 양립하는 원본은 여러 개일 수 있습니다. 학습한 모델은 특정 학습 이미지의 확산 경로를 기억해 정확히 역재생하는 대신, 데이터와 유사한 표본이 나오는 역전이들을 근사합니다.</p>
      <details className="theory-details"><summary>웹의 MNIST 샘플러는 어떤 식을 사용하나요?</summary><p>코드는 먼저 현재 xₜ에서 원본의 추정치를 계산합니다.</p><Formula name="estimate" /><p>그 추정치를 [−1, 1]로 제한한 뒤, 원본을 조건으로 하는 Gaussian posterior 평균에 대입합니다.</p><Formula name="posteriorMean" /><p>추정치를 제한하지 않으면 위 μθ 식과 대수적으로 같습니다. 제한 연산은 데이터 범위를 반영하는 수치적 선택이며 이론적 식과 완전히 같은 연산은 아닙니다. T는 {steps}이고, 코드는 0-based 인덱스를 사용하므로 코드의 timestep 0이 여기의 마지막 역전이 t = 1에 대응합니다.</p></details>
    </Topic>
    <div className="theory-references"><h4>수식의 출처와 더 읽을 거리</h4><p><a href="https://arxiv.org/abs/2006.11239">Ho et al. (2020), Denoising Diffusion Probabilistic Models</a> — forward/reverse process, 노이즈 예측 목적함수 (§2–3).</p></div>
  </div>;
}
