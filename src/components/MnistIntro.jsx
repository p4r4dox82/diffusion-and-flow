import { useEffect, useState } from 'react';
import DiffusionTheory from './DiffusionTheory.jsx';

const assets = `${import.meta.env.BASE_URL}mnist/`;

export default function MnistIntro() {
  const [results, setResults] = useState(null);
  const [status, setStatus] = useState('loading');
  const [frame, setFrame] = useState(0);
  const [gallery, setGallery] = useState('curated');
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${assets}results.json`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error('No exported results'); return response.json(); })
      .then(data => { setResults(data); setStatus('ready'); })
      .catch(error => { if (error.name !== 'AbortError') setStatus('missing'); });
    return () => controller.abort();
  }, []);
  const frames = results?.reverse ?? [];
  const selected = frames.find(item => item.step === ((results?.steps ?? 200) - frame)) ?? frames[0];
  const curated = gallery === 'curated' && Boolean(results?.curated);
  const galleryFile = gallery === 'reference' ? results?.reference : curated ? results.curated : results?.generated;
  const galleryCount = curated ? results.curation.samples : results?.samples;
  const galleryTitle = gallery === 'reference' ? '비교용 실제 MNIST 숫자' : curated ? '생성 숫자 예시 · 선별 결과' : 'DDPM 생성 결과 · 선별 없음';
  return <section id="diffusion-intro" data-chapter className="chapter mnist-intro">
    <p className="eyebrow">CHAPTER 00 <span>/ DIFFUSION · MNIST</span></p>
    <h2>노이즈에서 손글씨가 태어나기까지</h2>
    <div className="course-preface">
      <p className="chapter-intro">이 글에서 살펴볼 핵심은 <strong>Score-based와 Flow-based 생성 모델이 무엇을 배우고, 어떤 규칙으로 노이즈를 데이터로 옮기는가</strong>입니다. 두 접근의 특징을 수학적으로 이해하고, 생성 과정에서 입자의 경로와 전체 분포가 어떻게 달라지는지 함께 비교합니다.</p>
      <p>먼저 MNIST 손글씨를 통해 무작위 노이즈가 구조를 갖춘 데이터로 변하는 모습을 눈으로 확인합니다. 이 예제는 diffusion의 직관을 돕는 출발점입니다. 이어지는 본문에서는 score를 통한 Reverse SDE·PF ODE의 구성, velocity를 직접 배우는 Flow Matching, 경로를 다시 학습하는 Reflow를 차례로 연결합니다.</p>
      <p>MNIST로 얻은 시각적 직관을 바탕으로, 이후에는 경로와 분포를 자세히 관찰할 수 있는 1차원 혼합분포 실험을 사용합니다. <strong>학습 대상, 생성 동역학, 중간 분포와 입자 경로의 관계</strong>를 중심으로 읽어 주세요.</p>
    </div>
    <p className="chapter-intro">Diffusion은 데이터에 노이즈를 조금씩 더하는 과정을 정의하고, 그 반대 방향으로 이미지를 만드는 생성 모델입니다. 28 × 28 픽셀의 손글씨 숫자 MNIST로 먼저 살펴봅니다.</p>
    <div className="intro-steps"><article><span>01 · FORWARD</span><h3>숫자를 노이즈로</h3><p>실제 숫자 이미지에 Gaussian 노이즈를 더합니다. 시간이 흐르면 숫자의 구조가 사라집니다.</p></article><article><span>02 · LEARNING</span><h3>추가한 노이즈 예측</h3><p>U-Net이 현재 이미지와 시간 t를 보고, 섞인 노이즈 ε를 예측하도록 학습합니다.</p></article><article><span>03 · REVERSE</span><h3>노이즈에서 새 숫자로</h3><p>순수 노이즈에서 시작해 예측한 노이즈를 조금씩 제거하며 새로운 숫자를 생성합니다.</p></article></div>
    <p className="chapter-intro">DDPM의 이산시간 확산, 노이즈 예측 학습, 역방향 생성을 차례로 살펴보고 MNIST 결과로 연결합니다. Score와 연속시간 생성 동역학은 Chapter 02에서, Flow Matching과 Reflow는 Chapter 03에서 설명합니다.</p>
    <DiffusionTheory steps={results?.steps ?? 200} />
    <section id="mnist-results" className="theory-topic" aria-labelledby="mnist-results-title">
      <p className="topic-number">00.5</p><h3 id="mnist-results-title">수식이 실제 손글씨 생성으로 이어지는 모습</h3>
      <p>아래는 MNIST로 학습한 노이즈 예측 U-Net과 DDPM 역전이를 사용한 결과입니다. 실제 데이터와 새로 생성한 숫자를 비교하고, 시간별로 이미지가 어떻게 달라지는지 살펴보세요.</p>
    {status === 'ready' ? <>
      <figure className="mnist-results">
        <div className="visual-heading"><strong>{galleryTitle}</strong><span>{results.epochs} epochs · {results.steps} steps · {galleryCount} samples</span></div>
        <div className="gallery-tabs segmented" role="group" aria-label="생성 이미지와 실제 MNIST 비교">
          {[['curated','선별한 생성 숫자'],...(results.reference ? [['reference','실제 MNIST']] : [])].map(([id,label])=><button key={id} aria-pressed={gallery===id || (gallery==='curated' && !results.curated && id==='generated')} onClick={()=>setGallery(id)}>{label}</button>)}
        </div>
        <img className="sample-grid" src={`${assets}${galleryFile}`} alt={gallery==='reference' ? '비교용 실제 MNIST test 이미지. 생성 결과가 아닙니다.' : curated ? `모델이 생성한 ${results.curation.poolSize}개 중 실제 MNIST와 유사한 예시와 불완전한 예시를 섞어 무작위 순서로 배치한 ${galleryCount}개 생성 숫자.` : 'MNIST DDPM의 선별하지 않은 생성 결과 64개.'}/>
        <figcaption>학습 {results.trainingExamples.toLocaleString()}장 · {results.schedule} schedule · seed {results.seed}.</figcaption>
      </figure>
      <div className="visual mnist-process"><div className="visual-heading"><strong>한 단계씩 살펴보기 · 생성 과정</strong></div>
      {selected && <img src={`${assets}${selected.image}`} alt={`DDPM 생성 과정, diffusion step ${selected.step}`} />}
      <label className="timeline">노이즈 → 생성<input type="range" min="0" max={results.steps} step={results.process?.stepInterval ?? 10} value={frame} onChange={e => setFrame(Number(e.target.value))} /><output>t = {selected?.step} / {results.steps}</output></label>
      <p className="small">위 선별 갤러리에서 무작위로 고른 16개의 실제 DDPM 생성 과정입니다. 같은 표본을 유지하며 diffusion step 10 간격으로 보여줍니다.</p></div>
    </> : <div className="visual" role="status">{status === 'loading' ? 'MNIST 결과를 불러오는 중입니다…' : 'MNIST 학습 결과를 준비하고 있습니다. 아래 코드로 학습하면 이곳에 결과가 표시됩니다.'}</div>}
    </section>
    <details className="training-guide"><summary>직접 MNIST Diffusion 학습하기</summary><p>PyTorch로 작은 U-Net을 학습하고, 생성 이미지와 중간 과정을 이 페이지에 내보냅니다. CPU · CUDA · Apple MPS를 지원합니다.</p><pre><code>{`python -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt
python training/train_mnist.py --epochs 40 --width 32 --batch-size 256 --preview-every 5 --output training-runs/mnist-quality

# 저장한 체크포인트에서 이어서 학습
python training/train_mnist.py --resume training-runs/mnist-quality/latest.pt --epochs 60`}</code></pre><p>결과는 public/mnist에 저장됩니다. 학습 설정과 실행 방법은 저장소의 training/MNIST.md에서 확인할 수 있습니다.</p></details>
    <p className="small">참고: <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a> · <a href="https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html">torchvision MNIST</a></p>
    <a className="next" href="#intuition">다음 · 생성 모델의 직관 →</a>
  </section>;
}
