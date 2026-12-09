# MNIST DDPM

MNIST 60,000장으로 학습하는 unconditional DDPM입니다. 숫자 라벨은 사용하지 않습니다. 작은 residual U-Net, sinusoidal timestep embedding, cosine noise schedule, epsilon MSE objective, posterior-variance ancestral sampling을 사용합니다. 생성 시에는 EMA(가중치 이동평균, decay 0.995) 모델을 사용합니다. 학습 이미지는 [-1, 1]로 정규화합니다.

## 실행

저장소 루트에서 Python 3.11 이상으로 실행합니다.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt
python training/train_mnist.py --epochs 40
```

첫 실행에 torchvision이 MNIST를 다운로드합니다. CUDA → Apple MPS → CPU 순으로 자동 선택합니다. `--device cpu` 등으로 지정할 수 있습니다. 기본 40 epochs, width 32, batch 256, diffusion steps 200, learning rate 0.0002입니다. 작은 모델의 빠른 데모는 다음과 같습니다.

```sh
python training/train_mnist.py --epochs 5 --width 16 --batch-size 256
```

5 epoch 데모는 학습 완료 품질을 보장하지 않습니다. 생성 품질이 부족하면 더 오래 학습하고 결과를 확인하세요. FID나 분류 정확도 등 정량 성능은 측정하지 않습니다.

## 재개와 샘플링

```sh
# epochs는 추가 횟수가 아닌 전체 목표 횟수
python training/train_mnist.py --resume training-runs/mnist/latest.pt --epochs 40
# 학습 없이 저장된 모델로 다시 생성
python training/train_mnist.py --resume training-runs/mnist/latest.pt --sample-only --seed 123
```

재개 시 모델, EMA, optimizer, epoch, loss 이력을 복원하고 checkpoint의 width와 steps를 사용합니다. 난수 상태와 DataLoader 순서를 복원하지 않으므로 중단 없는 실행과 bitwise 동일하지 않습니다. 플랫폼별 결과도 다를 수 있습니다. 신뢰할 수 있는 checkpoint만 사용하세요.

## 출력

- `training-runs/mnist/latest.pt`: 매 epoch 저장. Git 제외.
- `public/mnist/samples.png`: 새로운 Gaussian noise에서 생성한 64개 표본.
- `public/mnist/reverse-*.png`: 같은 초기 표본 16개의 실제 reverse sampling 중간 상태.
- `public/mnist/forward-*.png`: 실제 test 이미지 16개의 forward noising. 생성 결과가 아님.
- `public/mnist/results.json`: epoch, seed, noise schedule, loss 이력과 이미지 목록.

`--output`, `--data-dir`, `--export-dir`, `--samples`, `--threads`로 경로와 실행 조건을 변경합니다. 웹 표시는 기본 export 경로를 사용합니다. export 완료 후 웹을 새로고침하세요. 정적 배포는 `npm run build`로 이미지와 JSON을 함께 포함합니다. 체크포인트와 데이터는 업로드하지 않습니다.

DDPM 표기에서 t=0은 데이터, t=T는 노이즈입니다. 역과정의 그림은 T→0 순서입니다. Forward 이미지는 동일한 epsilon을 사용하는 주변분포 공식의 스냅샷이며 Markov chain의 실제 궤적은 아닙니다. 화면에 표시할 때 값은 [0,1]로 제한합니다.

참고: [Ho et al., DDPM (2020)](https://arxiv.org/abs/2006.11239), [torchvision MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).

## 생성 품질 개선

초기 width 16 / 15 epochs 결과는 획이 끊기거나 숫자로 읽히지 않는 표본이 많았습니다. width 32(271,649 parameters)와 EMA를 적용해 재학습합니다. 학습 loss만으로 생성 품질을 판단하지 않고 선별하지 않은 64개 표본과 실제 MNIST test 이미지를 함께 확인합니다.

```sh
python training/train_mnist.py --epochs 40 --width 32 --batch-size 256 \
  --output training-runs/mnist-quality --preview-every 5
```

`--ema-decay`는 새 학습의 EMA 계수입니다. 재개 시 저장된 값을 복원합니다. 기존 EMA 없는 checkpoint는 현재 모델을 EMA 초기값으로 사용합니다. `--preview-every N`은 N epoch마다 `--output`에 64개 미리보기를 저장합니다. 미리보기 seed는 학습 RNG를 사용하며 최종 export는 명시한 sampling seed로 다시 생성합니다. `--preview-every 0`으로 끌 수 있습니다.

`reference.png`는 실제 MNIST test의 처음 64장으로, 생성 결과와 구별하여 비교 표시합니다. 최종 생성 표본은 seed 42의 64개 전체이며 결과가 좋은 표본만 골라내지 않습니다.


## Interactive 3D trajectory viewer

Generate 1,280 independent DDPM samples from the frozen checkpoint (no retraining):

```bash
python -m training.visualize_mnist_flow --particles 1280 --batch-size 128 \
  --output training-runs/mnist-flow-3d-1280
```

Open the saved trajectories on macOS:

```bash
python -m training.view_mnist_flow --backend MacOSX
python -m training.view_mnist_flow --projection pca --backend MacOSX
python -m training.view_mnist_flow --digits 3 8 --backend MacOSX
```

The viewer prefers `mnist-flow-3d-1280/trajectories.npz` when available and otherwise falls back to the original 128-particle file. Override with `--input PATH`. All saved particles are displayed by default; `--traces 256` optionally limits the number for responsiveness. The 0–9 checkboxes filter trajectories by their final 15-nearest-neighbor estimated digit. Multiple digits can be selected; All/None buttons select or clear all digits. The time slider and mouse rotation remain available. Labels are estimates from real labeled MNIST references, not ground truth for generated images. Semantic coordinates are a label-based display, not learned latent dynamics.


## 100-epoch website export and curated gallery

```bash
python -m training.visualize_mnist_flow --checkpoint training-runs/mnist/latest.pt --particles 1280 --output training-runs/mnist-flow-3d-e100-1280
python -m training.export_mnist_flow
python -m training.curate_mnist_gallery
```

The website uses 1,280 unfiltered trajectories from the 100-epoch, 200-step checkpoint. The separate curated gallery selects 64 generated images from that pool using 15 nearest real MNIST references in normalized 784D pixel space. Candidates are ranked within their estimated digit by nearest-five mean Euclidean distance penalized by neighbor disagreement. Digits 0–3 contribute seven examples each; 4–9 contribute six each. No generated pixels are changed and no real image replaces a generated example. `public/mnist/curation.json` records source indices, scores, and checkpoint SHA-256. This selected gallery is explicitly labeled and is not a representative quality metric; original unfiltered samples remain available in a separate tab. Gallery selection does not remove or filter the 3D trajectories.
