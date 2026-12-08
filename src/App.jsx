import MethodPanel from './components/MethodPanel.jsx';
import { methods } from './data/methods.js';

export default function App() {
  return (
    <>
  <a className="skip" href="#main">본문으로 이동</a>
  <header className="site-header wrap">
    <a className="brand" href="./">Diffusion <span>&</span> Flow</a>
    <nav aria-label="주요 메뉴"><a href="#comparison">비교 구성</a><a href="#approach">프로젝트 개요</a></nav>
  </header>
  <main id="main" className="wrap">
    <section className="hero" aria-labelledby="title">
      <p className="eyebrow">INTERACTIVE VISUALIZATION · DIFFUSION MODELS</p>
      <h1 id="title">같은 분포,<br />서로 다른 경로.</h1>
      <p className="lead">노이즈에서 데이터로. 확률적인 이동과 결정적인 흐름은 어떻게 같은 분포를 만들까요?</p>
      <p className="intro">Reverse SDE, Probability Flow ODE, Flow Matching을 통해 입자의 이동과 분포의 변화를 함께 살펴봅니다.</p>
      <a className="button" href="#comparison">비교 구성 살펴보기</a>
    </section>
    <section id="comparison" className="comparison" aria-labelledby="comparison-title">
      <div className="section-top"><div><p className="eyebrow">THREE VIEWS OF GENERATION</p><h2 id="comparison-title">하나의 분포 운반을 보는 세 관점</h2></div><span className="status">시뮬레이션 구현 예정</span></div>
      <p className="section-description">대응하는 분포 경로를 고정하고, 같은 Gaussian 초기 입자에서 시작하는 세 생성 방식을 비교할 예정입니다.</p>
      <div className="panels">
        {methods.map((method) => <MethodPanel key={method.id} method={method} />)}
      </div>
      <p className="note">분포와 속도장의 일치는 정확한 함수와 연속시간 동역학에 대한 이론적 관계입니다. 실제 학습 및 수치적분 결과에는 오차가 존재합니다.</p>
    </section>
    <section id="approach" className="approach" aria-labelledby="approach-title">
      <div><p className="eyebrow">PROJECT OUTLINE</p><h2 id="approach-title">경로와 분포를<br />같은 화면에서.</h2></div>
      <div className="outline">
        <article><h3>무엇을 비교하나요?</h3><p>일부 입자의 시간–위치 궤적, 전체 입자의 histogram, 두 ODE의 속도장을 비교합니다. Gaussian prior는 고정하고 목표 Gaussian mixture의 모드 간격과 혼합 비중을 바꿉니다.</p></article>
        <article><h3>무엇을 조절하나요?</h3><p>목표 분포 프리셋, SDE 무작위성, 적분 step 수, 입자 수와 SDE noise seed를 조절하는 기능을 구현할 예정입니다.</p></article>
        <article><h3>현재 진행 상태</h3><p>배포용 기본 화면입니다. 모델 학습, 수치적분 및 인터랙티브 시각화는 아직 구현되지 않았습니다.</p></article>
      </div>
    </section>
  </main>
  <footer className="wrap"><span>Diffusion & Flow</span><span>Mathematical Principles of Diffusion Models · Course Project</span></footer>
    </>
  );
}
