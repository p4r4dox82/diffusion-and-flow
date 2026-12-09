import { Fragment, useEffect, useState } from 'react';
import LanguageToggle from './components/LanguageToggle.jsx';
import MnistIntro from './components/MnistIntro.jsx';
import { introSections, intuitionSections, scoreSections, flowSections } from './data/diffusionMath.js';
import ScoreDynamics from './components/ScoreDynamics.jsx';
import FlowDynamics from './components/FlowDynamics.jsx';
import MnistDistribution from './components/MnistDistribution.jsx';

const chapters = [
  { id: 'intuition', title: '생성 모델의 직관', subtitle: '생성 step을 따라, 분포의 변화를 읽기', intro: 'MNIST로 학습한 모델의 생성 과정을 살펴봅니다. 하나의 이미지가 만들어지는 모습에서 더 나아가, step에 따라 표본 전체의 분포가 어떻게 변하는지 관찰합니다.' },
  { id: 'distribution', title: 'Score-based', subtitle: 'Score로 생성 동역학 구성하기', intro: '노이즈 예측과 score의 관계를 살펴보고, 학습한 score를 알려진 forward drift·diffusion과 결합해 Reverse SDE와 Probability Flow ODE를 구성합니다.' },
  { id: 'flow-based', title: 'Flow-based', subtitle: '속도장을 직접 배우기', intro: '노이즈와 데이터를 연결하는 경로에서 velocity를 직접 학습하는 Flow Matching을 살펴봅니다. 이어서 학습된 흐름으로 시작점과 도착점의 짝을 다시 만드는 Reflow로 연결합니다.' },
];

export default function App() {
  const [active, setActive] = useState('diffusion-intro');
  useEffect(() => {
    const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a,b) => a.boundingClientRect.top-b.boundingClientRect.top); if (visible[0]) setActive(visible[0].target.id); }, { rootMargin: '-15% 0px -55% 0px', threshold: 0 });
    document.querySelectorAll('[data-chapter]').forEach(el => observer.observe(el));
    return () => observer.disconnect();
  }, []);
  return <><a className="skip" href="#main">본문으로 이동</a><header className="site-header"><a className="brand" href="#">Diffusion <span>&</span> Flow</a><span className="header-note">AN INTERACTIVE FIELD GUIDE</span><div className="header-actions"><LanguageToggle /><a href="https://github.com/p4r4dox82/diffusion-and-flow">GitHub ↗</a></div></header><div className="layout"><aside className="sidebar"><nav aria-label="Contents"><p className="eyebrow">CONTENTS</p><a href="#diffusion-intro" aria-current={active === 'diffusion-intro' ? 'location' : undefined} onClick={() => setActive('diffusion-intro')}><span>00</span>Diffusion 소개 · MNIST</a><div className="intro-subnav">{introSections.map(([id,title],i) => <a key={id} href={`#${id}`}>00.{i+1} {title}</a>)}</div>{chapters.map((c,i) => <Fragment key={c.id}><a href={`#${c.id}`} aria-current={active === c.id ? 'location' : undefined} onClick={() => setActive(c.id)}><span>0{i+1}</span>{c.title}</a>{[['intuition', intuitionSections], ['distribution', scoreSections], ['flow-based', flowSections]].filter(([chapterId]) => chapterId === c.id).map(([chapterId, sections]) => <div className="intro-subnav" key={chapterId}>{sections.map(([id,title],j) => <a key={id} href={`#${id}`}>0{i+1}.{j+1} {title}</a>)}</div>)}</Fragment>)}</nav><p className="sidebar-note">같은 목표, 서로 다른 관점.<br />직관부터 샘플링까지 차례로.</p></aside><main id="main"><section className="hero"><p className="eyebrow">DIFFUSION MODELS, STEP BY STEP</p><h1>같은 분포,<br />서로 다른 경로.</h1><p className="lead">노이즈가 데이터가 되기까지.<br />Diffusion과 Flow를 한 단계씩 함께 이해합니다.</p><p className="muted">설명을 따라 읽고, 관점을 바꾸고, 두 방식을 나란히 비교해 보세요.</p><a className="start" href="#diffusion-intro">첫 번째 이야기부터 시작하기 ↓</a></section><MnistIntro />{chapters.map((chapter,i) => <Fragment key={chapter.id}><section id={chapter.id} data-chapter className="chapter"><p className="eyebrow">CHAPTER 0{i+1} <span>/ {chapter.title}</span></p><h2>{chapter.subtitle}</h2><p className="chapter-intro">{chapter.intro}</p>{chapter.id === 'intuition' ? <MnistDistribution /> : chapter.id === 'distribution' ? <ScoreDynamics /> : <FlowDynamics />}{i < chapters.length-1 && <a className="next" href={`#${chapters[i+1].id}`}>다음 · {chapters[i+1].title} →</a>}</section></Fragment>)}<footer>Diffusion & Flow <span>Mathematical Principles of Diffusion Models · Course Project</span></footer></main></div></>;
}
