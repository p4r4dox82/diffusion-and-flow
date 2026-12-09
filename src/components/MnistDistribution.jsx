import MnistFlow from './MnistFlow.jsx';
import LearningRoutes from './LearningRoutes.jsx';

export default function MnistDistribution() {
  return <div className="mnist-distribution-story">
    <MnistFlow />
    <div className="intuition-reading"><h3>무작위 노이즈가 숫자의 구조를 갖추기까지</h3><p>처음의 노이즈에는 특정 숫자의 형태가 없습니다. Diffusion 모델은 현재 이미지와 노이즈의 정도를 보고, 학습 데이터에서 배운 패턴을 바탕으로 다음 단계의 변화를 정합니다. 이 작은 변화를 반복하면서 흩어진 픽셀 사이에 획과 윤곽이 형성되고, 점차 손글씨 숫자에 가까운 이미지가 나타납니다.</p><p>처음부터 각 노이즈에 정답 숫자가 정해져 있는 것은 아닙니다. 여기서 사용하는 DDPM은 생성 중에도 무작위성을 더하므로, 같은 초기 노이즈라도 이후에 더해지는 노이즈에 따라 다른 결과가 나올 수 있습니다. 개별 이미지의 모양은 달라도, 많은 표본을 생성했을 때 그 집단의 분포가 실제 손글씨 데이터의 분포에 가까워지도록 학습하는 것이 목표입니다.</p></div>
    <p className="intuition-note"><strong>여기서 step은 생성 단계입니다.</strong> 학습을 마친 모델이 노이즈를 숫자로 바꾸는 과정을 뜻합니다. 모델의 가중치를 갱신하는 학습 step이나 epoch와 구별합니다. 앞 장의 DDPM 표기를 따라 T → 0 방향으로 읽습니다.</p>
    <div className="intuition-reading">
      <h3>그렇다면, 이 흐름은 어떻게 결정될까요?</h3>
      <p>노이즈에서 시작한 각 표본은 무엇을 기준으로 다음 위치로 이동할까요? 현재 위치와 시간이 주어졌을 때, 그 이동 규칙을 어떤 방식으로 학습하고 결정할 수 있을까요?</p>
      <p>이 이동 규칙을 배우는 두 가지 접근을 먼저 비교한 뒤, 다음 두 장에서 각각 자세히 살펴봅니다.</p>
    </div>
    <LearningRoutes />
  </div>;
}
