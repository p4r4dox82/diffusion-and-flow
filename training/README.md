# 기존 선형 보간 실험과 데이터 생성

현재 score 실험은 **VP/VE forward noising**으로 전환했습니다. 새 학습·생성 명령과 수식은 [VP/VE 안내](VP_VE.md)를 사용하세요. 새 비선형 스케줄 FM은 [FM 안내](FLOW_MATCHING.md)를 사용하세요. 아래 `training.train`, `training.sample`은 기존 선형 보간 실험의 재현용이며 VP/VE 모델을 만들지 않습니다.

학습은 웹앱과 분리된 Python/PyTorch 코드로 실행합니다. Prior는 항상 N(0,1)이고, target은 아래 Gaussian mixture입니다. 각 batch에서 target과 prior를 독립적으로 새로 뽑습니다. 데이터 파일을 먼저 생성할 필요는 없습니다.

| 프리셋 | 평균 | 표준편차 | 비중 |
| --- | --- | --- | --- |
| close | -1, 1 | 0.5, 0.5 | 0.5, 0.5 |
| separated | -3, 3 | 0.5, 0.5 | 0.5, 0.5 |
| imbalanced | -3, 3 | 0.5, 0.5 | 0.8, 0.2 |

`--means`, `--stds`, `--weights`를 함께 지정하면 사용자 정의 mixture가 됩니다. 두 표준편차는 달라도 됩니다. 성분 개수도 같게 맞추면 확장 가능합니다. 비중은 음수가 아니고 합이 1이어야 하며, 표준편차는 양수여야 합니다.

## 환경 설치

프로젝트 루트에서 실행합니다. 기존 Python 환경을 수정하지 않으려면 별도 가상환경을 만듭니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
```

Python 3.10 이상을 사용합니다. CUDA 장치를 사용할 경우 장치에 맞는 PyTorch 설치가 필요합니다. CPU로도 실행 가능하며 기본 `auto`는 CUDA, MPS, CPU 순으로 선택합니다.

## 고정 target set 생성

```sh
python -m training.generate --preset separated --count 10000 --seed 2026 \
  --output training-runs/data/separated.npz
```

서로 독립적인 `prior`, `target` 배열은 `[N,1]`, target 성분 번호 `component`는 `[N]`입니다. `metadata`에는 mixture 파라미터와 seed가 JSON 문자열로 저장됩니다. 같은 seed와 실행 환경에서는 같은 표본을 얻습니다. 학습에 사용하는 온라인 샘플과 별개로, target histogram이나 평가용으로 사용할 수 있습니다. 기존 출력 파일은 덮어쓰지 않습니다.

```sh
python -m training.generate --means -3 3 --stds 0.3 0.8 --weights 0.5 0.5 \
  --output training-runs/data/unequal-width.npz
```

## 학습

```sh
# 세 프리셋마다 score/noise 모델과 velocity 모델을 각각 학습
python -m training.train --preset all --steps 5000 --output training-runs/baseline

# 짧은 CPU 실행
python -m training.train --preset close --steps 600 --device cpu \
  --output training-runs/close-smoke

# 서로 다른 표준편차의 사용자 정의 target
python -m training.train --means -3 3 --stds 0.3 0.8 --weights 0.5 0.5 \
  --steps 5000 --output training-runs/unequal-width
```

`--output`을 생략하면 UTC timestamp 디렉터리를 생성합니다. 이미 존재하는 출력 디렉터리는 덮어쓰지 않습니다. 프리셋 선택과 사용자 정의 파라미터를 함께 쓰면 사용자 정의 파라미터가 우선합니다. 학습률, batch 크기, MLP 폭·깊이, seed, device, thread 수도 CLI에서 지정할 수 있습니다. 전체 옵션은 `python -m training.train --help`로 확인합니다.

## 수학적 구성

생성 방향의 시간을 사용합니다: t=0은 prior, t=1은 target입니다.

- 독립 표본: epsilon ~ N(0,1), y ~ target
- 학습용 위치: x_t = (1-t) epsilon + t y
- 조건부 속도: u = y - epsilon
- 시간: t ~ Uniform(delta, 1-delta), 기본 delta=0.001

중간 분포 p_t의 밀도나 정확한 marginal score는 계산하지 않습니다. 보간은 학습 입력과 조건부 정답을 만들기 위한 규칙이며, 실제 생성 궤적이 이 선분을 그대로 따른다는 뜻은 아닙니다.

### Score 학습

작은 time-conditioned MLP가 noise epsilon_theta(x,t)를 예측합니다.

`L_noise = E[(epsilon_theta(x_t,t) - epsilon)^2]`

학습한 score는 `s_theta(x,t) = -epsilon_theta(x,t)/(1-t)`입니다. 이 손실은 시간별 가중치 `(1-t)^2`를 사용한 conditional denoising score matching과 대응합니다. SDE와 Probability Flow ODE는 이 모델 하나를 공유하며, 별도 ODE용 score 모델은 학습하지 않습니다.

### Velocity 학습

같은 구조의 별도 MLP가 velocity를 직접 예측합니다.

`L_velocity = E[(v_phi(x_t,t) - (y-epsilon))^2]`

두 모델은 매 step에 동일한 `(x_t,t,epsilon,y)` 표본을 사용하지만 가중치와 optimizer는 독립적입니다. 입력은 위치·시간과 시간의 Fourier features, 출력은 스칼라 하나입니다. 기본 MLP는 hidden width 64, depth 3, SiLU activation을 사용합니다.

이론적 최적해에서 `v*(x,t) = E[y-epsilon | x_t=x]`이며, 이 Gaussian 보간의 score 기반 ODE 속도와 대응합니다. 이후 비교에 사용할 속도는 `v_score(x,t) = x/t + (1-t)s_theta(x,t)/t`입니다. 이 식은 구간 내부에서 사용하며, sampler의 끝점 처리와 초기화 근사는 별도로 구현해야 합니다.

## 저장과 불러오기

각 프리셋 하위 폴더에 다음을 저장합니다.

- `config.json`: target, 네트워크, seed, 시간 구간, 손실, 실행 환경
- `loss.csv`: 초기 및 학습 중 고정 검증 batch의 loss
- `summary.json`: 초기와 최종 validation loss
- `models.pt`: 두 모델의 최종 state_dict와 재구성 metadata (optimizer 상태와 학습 재개 기능은 포함하지 않음)

```python
import torch
from training.models import load_models

score, velocity, metadata = load_models('training-runs/baseline/separated/models.pt')
x = torch.tensor([[-1.0], [0.0], [1.0]])
t = torch.full_like(x, 0.5)
with torch.no_grad():
    s = score(x, t)                  # score, noise가 아님
    predicted_noise = score.predict_noise(x, t)
    v = velocity(x, t)               # 직접 학습한 velocity
    v_from_score = x/t + (1-t)/t*s
```

두 loss의 단위와 크기가 다르므로 서로 숫자를 직접 비교하지 않습니다. 조건부 정답은 같은 위치에서도 달라질 수 있으므로 검증 MSE의 최솟값이 0일 필요는 없습니다. 고정 검증 표본은 학습 표본과 다른 난수 스트림으로 생성됩니다. Loss 감소는 회귀 학습의 기본 확인이며, 생성 분포의 정확성 검증을 대신하지 않습니다. 생성 궤적, histogram, 경험적 Wasserstein 평가는 아래 로컬 sampler로 확인합니다.

seed는 고정할 수 있지만 다른 PyTorch 버전·장치 간 bitwise 동일성을 보장하지 않습니다. 체크포인트는 신뢰할 수 있는 이 프로젝트 출력만 불러오세요. 대형 학습 산출물은 `training-runs/` 아래에 저장하여 Git에서 제외합니다.


## 로컬 sampler와 비교 그래프

먼저 추가 시각화 의존성을 설치합니다.

```sh
python -m pip install -r requirements-training.txt
python -m training.sample \
  --checkpoint training-runs/smoke-600/separated/models.pt \
  --particles 4096 --steps 512 \
  --output training-runs/comparison-separated
```

직접 학습한 모델은 `--checkpoint`에 해당 `models.pt` 경로를 지정합니다. `--output`을 생략하면 timestamp 디렉터리를 만들며, 기존 출력은 덮어쓰지 않습니다. 그래프 파일은 macOS Finder나 Preview에서 열면 됩니다. `--show`를 추가하면 실행 마지막에 Matplotlib 창으로도 표시합니다. 웹 업로드나 웹서버는 필요하지 않습니다.

### 생성 방정식과 수치적분

체크포인트의 linear noise-to-data 보간에 대응하는 식을 사용합니다. e_theta는 noise prediction 모델, v_phi는 직접 학습한 velocity입니다.

- PF ODE: `dx/dt = (x - e_theta(x,t))/t`
- FM ODE: `dx/dt = v_phi(x,t)`
- SDE family: `dx = [x-(1+eta^2)e_theta(x,t)]/t dt + eta sqrt(2(1-t)/t) dW`

기본 eta=1은 Reverse SDE이고 eta=0은 결정적 극한입니다. eta를 조절하면 drift와 noise를 함께 바꿉니다. SDE에는 Euler–Maruyama, 두 ODE에는 동일한 Heun 적분법을 사용합니다. `--ode-solver euler`도 지원합니다. eta=0에서 SDE와 PF ODE를 step 단위로 같게 비교하려면 ODE도 Euler를 선택합니다.

t=0의 계수 특이성과 t=1의 score 변환 특이성을 피하도록 기본 구간은 [0.01,0.99]입니다. Gaussian 샘플을 양의 시작 시간에 그대로 배치하므로 정확한 중간 분포 초기화가 아니며, 종료점도 target endpoint 이전입니다. 따라서 endpoint 근사 오차가 포함됩니다. `--time-epsilon`으로 절단 폭을 바꿀 수 있지만 학습 시간 구간보다 바깥으로는 나가지 않습니다. 더 작게 잡는다고 학습 오차까지 줄어드는 것은 아닙니다.

기본 logit 시간 격자는 양 끝에 step을 더 촘촘히 둡니다. `--grid linear`로 바꿀 수 있습니다. 세 방식은 동일한 시간 격자·초기 입자를 공유합니다. SDE 난수만 바꾸려면 `--noise-seed`, 초기 입자와 target 평가 표본을 바꾸려면 `--seed`를 사용합니다. 모든 sampler는 CPU에서 실행합니다.

### 출력 파일

- `comparison.png`: 3행 × 2열. 왼쪽은 입자 궤적, 오른쪽은 최종 histogram입니다. 같은 입자 ID는 세 행에서 같은 색입니다. target의 표본 histogram과 최종 목표 밀도만 겹쳐 그리며 중간 밀도는 계산하지 않습니다.
- `report.json`: 모델·target 설정, seed, solver, 시간 구간, 각 방식의 target 대비 경험적 W1, 두 ODE의 경험적 W1, target 표본끼리의 W1 기준값을 기록합니다.
- `samples.npz`: `times [K+1]`, `initial [N]`, `target [N]`, `trace_indices [M]`, `trajectories [3,K+1,M]`, `final [3,N]`, `methods [3]`을 저장합니다. 전체 입자는 끝점에서 저장하고, 궤적은 선택한 M개만 저장합니다.

Histogram은 세 방식 모두 같은 bin과 축 범위를 사용하며, 범위 밖 입자를 임의로 잘라내지 않습니다. W1은 같은 크기의 생성·target 표본을 정렬한 뒤 평균 절대 차이로 계산합니다. 표본 baseline은 통계적 신뢰구간이 아니며, 짧은 학습에서 얻은 수치만으로 생성 방법의 우열을 판단하지 않습니다. 학습한 score가 근사이므로 같은 score를 사용한 SDE와 PF ODE도 분포가 정확히 같을 필요는 없습니다.
