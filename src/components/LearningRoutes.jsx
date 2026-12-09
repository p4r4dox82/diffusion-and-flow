import { Topic } from './TheoryTopic.jsx';

export default function LearningRoutes() {
  return (
    <Topic id="learning-routes" number="1" chapter="01" title="전파 규칙을 배우는 두 가지 방법">
      <p>Score를 배워 생성 동역학을 구성하는 접근과 속도장을 직접 배우는 접근을 연결해 봅니다. Reverse SDE·PF ODE에서 Flow Matching, Reflow까지 학습 대상과 생성 방식을 구분하며 살펴봅니다.</p>
      <p>노이즈 분포를 데이터 분포로 운반하려면, 현재 위치와 시간에서 표본을 어떻게 움직일지 정해야 합니다. 이 이동 규칙을 배우는 대표적인 접근을 <strong>score를 배우는 방법</strong>과 <strong>속도장을 직접 배우는 방법</strong>으로 나누어 살펴봅니다.</p>
      <div className="learning-routes">
        <article><span className="method-label">01 · SCORE LEARNING</span><h4>어느 방향으로 밀도가 증가할까?</h4><p>각 시간의 score를 학습합니다. 노이즈 예측 모델도 스케줄에 맞게 변환하면 score 추정기로 사용할 수 있습니다.</p><ol><li>노이즈 예측 / score 학습</li><li>알려진 forward drift·diffusion과 결합</li><li>Reverse SDE 또는 PF ODE로 생성</li></ol><a href="#diffusion-score">Score와 연결하기 →</a></article>
        <article><span className="method-label">02 · VELOCITY LEARNING</span><h4>지금 어떤 속도로 이동해야 할까?</h4><p>노이즈와 데이터를 연결하는 조건부 경로를 정하고, 그 속도를 회귀합니다. Flow Matching이 이 접근의 대표적인 학습 방법입니다.</p><ol><li>조건부 경로와 목표 속도 정의</li><li>Flow Matching으로 속도장 학습</li><li>ODE로 생성, Reflow로 흐름 개선</li></ol><a href="#flow-matching">Flow Matching으로 연결하기 →</a></article>
      </div>
      <p className="theory-note"><strong>학습 대상과 생성 동역학을 구별합니다.</strong> 위의 두 접근은 무엇을 예측하도록 학습하는지에 따른 구분입니다. 확률적 SDE와 결정적 ODE는 생성 시 사용하는 동역학의 구분입니다. Score를 학습한 모델 하나도 SDE와 ODE 양쪽으로 생성할 수 있습니다.</p>
    </Topic>
  );
}
