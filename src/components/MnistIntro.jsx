import { useEffect, useState } from 'react';
import DiffusionTheory from './DiffusionTheory.jsx';

const assets = `${import.meta.env.BASE_URL}mnist/`;

export default function MnistIntro() {
  const [results, setResults] = useState(null);
  const [status, setStatus] = useState('loading');
  const [direction, setDirection] = useState('reverse');
  const [frame, setFrame] = useState(0);
  const [gallery, setGallery] = useState('generated');
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${assets}results.json`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error('No exported results'); return response.json(); })
      .then(data => { setResults(data); setStatus('ready'); })
      .catch(error => { if (error.name !== 'AbortError') setStatus('missing'); });
    return () => controller.abort();
  }, []);
  const frames = results?.[direction] ?? [];
  const selected = frames[Math.min(frame, frames.length - 1)];
  return <section id="diffusion-intro" data-chapter className="chapter mnist-intro">
    <p className="eyebrow">CHAPTER 00 <span>/ DIFFUSION · MNIST</span></p>
    <h2>노이즈에서 손글씨가 태어나기까지</h2>
    <p className="chapter-intro">Diffusion은 데이터에 노이즈를 조금씩 더하는 과정을 정의하고, 그 반대 방향으로 이미지를 만드는 생성 모델입니다. 28 × 28 픽셀의 손글씨 숫자 MNIST로 먼저 살펴봅니다.</p>
    <div className="intro-steps"><article><span>01 · FORWARD</span><h3>숫자를 노이즈로</h3><p>실제 숫자 이미지에 Gaussian 노이즈를 더합니다. 시간이 흐르면 숫자의 구조가 사라집니다.</p></article><article><span>02 · LEARNING</span><h3>추가한 노이즈 예측</h3><p>U-Net이 현재 이미지와 시간 t를 보고, 섞인 노이즈 ε를 예측하도록 학습합니다.</p></article><article><span>03 · REVERSE</span><h3>노이즈에서 새 숫자로</h3><p>순수 노이즈에서 시작해 예측한 노이즈를 조금씩 제거하며 새로운 숫자를 생성합니다.</p></article></div>
    <p className="chapter-intro">DDPM의 이산시간 확산, 노이즈 예측 학습, 역방향 생성을 차례로 살펴보고 MNIST 결과로 연결합니다. Score와 연속시간 생성 동역학은 Chapter 02에서 설명합니다.</p>
    <DiffusionTheory steps={results?.steps ?? 200} />
    <section id="mnist-results" className="theory-topic" aria-labelledby="mnist-results-title">
      <p className="topic-number">00.5</p><h3 id="mnist-results-title">수식이 실제 손글씨 생성으로 이어지는 모습</h3>
      <p>아래는 MNIST로 학습한 노이즈 예측 U-Net과 DDPM 역전이를 사용한 결과입니다. 실제 데이터와 새로 생성한 숫자를 비교하고, 시간별로 이미지가 어떻게 달라지는지 살펴보세요.</p>
    {status === 'ready' ? <>
      <figure className="mnist-results"><div className="visual-heading"><strong>{gallery === 'reference' ? '비교용 실제 MNIST 숫자' : '직접 학습한 DDPM의 생성 결과'}</strong><span>{results.epochs} epochs · {results.steps} steps · {results.samples} samples</span></div>{results.reference && <div className="gallery-tabs segmented" role="group" aria-label="생성 이미지와 실제 MNIST 비교">{[['generated', '모델이 생성한 숫자'], ['reference', '실제 MNIST 숫자']].map(([id, label]) => <button key={id} aria-pressed={gallery === id} onClick={() => setGallery(id)}>{label}</button>)}</div>}<img className="sample-grid" src={`${assets}${gallery === 'reference' && results.reference ? results.reference : results.generated}`} alt={gallery === 'reference' ? '실제 MNIST test 이미지 64개. 생성 결과가 아닙니다.' : 'MNIST로 학습한 DDPM이 순수 노이즈에서 생성한 손글씨 숫자 64개. 선별하지 않은 결과입니다.'} /><figcaption>{gallery === 'reference' ? '비교용 실제 MNIST test 이미지입니다. 모델이 생성한 결과가 아닙니다.' : '숫자 라벨 조건 없이 생성한 64개를 선별 없이 표시합니다.'} 학습 {results.trainingExamples.toLocaleString()}장 · {results.schedule} schedule · sampling seed {results.seed}. 모든 표본이 올바른 숫자가 되는 것은 아닙니다.</figcaption></figure>
      <div className="visual mnist-process"><div className="visual-heading"><strong>한 단계씩 살펴보기</strong><div className="segmented" role="group" aria-label="MNIST 과정 선택">{[['reverse','생성 과정'],['forward','노이즈 추가']].map(([id, label]) => <button key={id} aria-pressed={direction === id} onClick={() => { setDirection(id); setFrame(0); }}>{label}</button>)}</div></div>
      {selected && <img src={`${assets}${selected.image}`} alt={`${direction === 'reverse' ? 'DDPM 생성' : '실제 MNIST에 노이즈 추가'} 과정, diffusion step ${selected.step}`} />}
      <label className="timeline">{direction === 'reverse' ? '노이즈 → 생성' : '실제 숫자 → 노이즈'}<input type="range" min="0" max={Math.max(0, frames.length - 1)} step="1" value={frame} onChange={e => setFrame(Number(e.target.value))} /><output>t = {selected?.step}</output></label>
      <p className="small">{direction === 'reverse' ? '학습한 모델의 실제 reverse sampling입니다. 같은 초기 표본 16개의 변화를 보여줍니다.' : '학습에 쓰지 않은 실제 test 이미지 16개에 forward 공식을 적용했습니다. 생성 결과가 아닙니다. 표시할 때 픽셀 범위를 잘라냅니다.'}</p></div>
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
