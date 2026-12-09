import MnistFlow from './MnistFlow.jsx';

export default function MnistDistribution() {
  return <div className="mnist-distribution-story">
    <MnistFlow />
    <div className="intuition-reading"><h3>한 장의 이미지에서, 표본 전체의 분포로</h3><p>이미지 한 장을 따라가면 픽셀과 숫자 모양이 변하는 과정을 볼 수 있습니다. 여러 표본을 함께 관찰하면, 생성 과정에서 표본 집단 전체의 구조가 어떻게 달라지는지 살펴볼 수 있습니다. 이 장에서는 MNIST 생성 결과를 step별로 비교하며 그 변화를 읽어 봅니다.</p></div>
    <p className="intuition-note"><strong>여기서 step은 생성 단계입니다.</strong> 학습을 마친 모델이 노이즈를 숫자로 바꾸는 과정을 뜻합니다. 모델의 가중치를 갱신하는 학습 step이나 epoch와 구별합니다. 앞 장의 DDPM 표기를 따라 T → 0 방향으로 읽습니다.</p>
  </div>;
}
