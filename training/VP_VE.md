# VP와 VE score 학습 및 생성

이 경로는 endpoint를 직선으로 연결하는 기존 `training.train`과 별개입니다. VP/VE forward SDE의 조건부 noising kernel로 학습합니다. 중간 marginal 밀도를 계산하거나 목표 경로로 지정하지 않습니다.

## 실행

프로젝트 루트에서:

```sh
conda activate diffusion-flow
python -m pip install -r requirements-training.txt

# 세 target 프리셋 × VP/VE = 독립 score 모델 6개
python -m training.train_score --sde both --preset all --steps 5000 \
  --output training-runs/vp-ve-baseline

# 목표 하나에 대해 VP와 VE 학습
python -m training.train_score --sde both --preset separated --steps 5000 \
  --output training-runs/vp-ve-separated
```

`--sde vp` 또는 `--sde ve`로 따로 학습할 수도 있습니다. 사용자 정의 target은 `--means -3 3 --stds 0.3 0.8 --weights 0.5 0.5`처럼 지정합니다. 기존과 동일한 독립 mixture 샘플러를 사용합니다. 출력 디렉터리는 기존 파일 보호를 위해 덮어쓰지 않습니다.

각 `프리셋/vp/`, `프리셋/ve/`에 `score.pt`, `config.json`, `loss.csv`, `summary.json`을 저장합니다. 같은 schedule의 SDE와 ODE는 이 score 체크포인트 하나를 공유합니다. Velocity 모델은 이 학습에서 만들지 않습니다.

## 학습 수학

forward 시간 tau는 **데이터 0 → 노이즈 1**입니다. tau를 뽑고 다음 조건부 noisy sample을 바로 생성합니다.

`x_tau = alpha(tau) y + sigma(tau) epsilon`, epsilon ~ N(0,1).

이 식은 선택한 forward SDE의 조건부 전이분포를 샘플링하는 식입니다. `alpha=1-tau`, `sigma=tau`의 직선 보간을 사용하지 않습니다. 학습에서 noisy sample 하나를 만들기 위해 전체 SDE 궤적을 적분할 필요도 없습니다.

작은 MLP는 epsilon을 회귀합니다.

- `L = E[|epsilon_theta(x_tau,tau)-epsilon|^2]`
- `s_theta(x,tau) = -epsilon_theta(x,tau)/sigma(tau)`

이는 sigma(tau)^2 가중치의 denoising score matching입니다. 두 학습은 같은 seed와 sample stream을 사용해도 별도 모델·optimizer로 수행합니다. 입력 위치는 `x/sqrt(alpha^2+sigma^2)`로 precondition하여 VE의 큰 입력 scale을 처리합니다. 정확한 marginal이나 target 통계가 필요한 정규화는 아닙니다. 시간은 기본 [0.001,1]에서 균등 추출합니다.

### VP

- `beta(tau) = beta_min + (beta_max-beta_min) tau`
- `B(tau) = beta_min tau + (beta_max-beta_min) tau^2/2`
- Forward: `dx = -beta(tau)x/2 d tau + sqrt(beta(tau)) dW`
- Kernel: `alpha=exp(-B/2)`, `sigma^2=1-exp(-B)`
- 기본값: beta_min=0.1, beta_max=20
- 생성 초기 prior: N(0,1), terminal marginal의 근사

VP라는 이름이 임의 데이터의 분산을 항상 1로 고정한다는 뜻은 아닙니다. Gaussian stationary scale을 유지하는 구조입니다.

### VE

`r=sigma_max/sigma_min`이라고 둡니다.

- Forward: `dx = g(tau) dW`, drift=0
- `g(tau)^2 = 2 log(r) sigma_min^2 r^(2 tau)`
- Kernel: `alpha=1`, `sigma(tau)^2=sigma_min^2 [r^(2 tau)-1]`
- 기본값: sigma_min=0.01, sigma_max=20
- 생성 초기 prior: N(0, sigma_max^2-sigma_min^2)

**VE convention:** clean data를 tau=0의 정확한 시작점으로 두고 g^2를 0부터 적분했으므로 kernel 분산에 `-1`이 있습니다. 일부 구현의 `sigma_min*r^tau`는 tau=0부터 sigma_min의 smoothing을 둔 관례입니다. 둘을 섞지 않고, 이 코드의 kernel·SDE·score 변환·prior에는 위 convention을 일관되게 사용합니다.

VE는 데이터 성분을 감쇠시키지 않고 큰 noise로 가립니다. 따라서 표준정규 N(0,1)로 초기화하면 안 됩니다. 유한한 sigma_max에서는 target의 평균·분산 등 잔여 정보가 완전히 사라지지 않으므로 Gaussian prior 근사가 존재합니다.

## Reverse SDE와 Probability Flow ODE

표시·적분에는 생성 방향 u=1-tau를 사용합니다. Forward 계수가 f,g이면:

- Reverse SDE: `dx = [-f(x,1-u)+g(1-u)^2 s_theta(x,1-u)] du + g(1-u)dW`
- PF ODE: `dx/du = -f(x,1-u)+g(1-u)^2 s_theta(x,1-u)/2`

양수 step으로 u를 증가시키므로 부호는 forward tau 방향 공식과 다릅니다. SDE에는 Euler–Maruyama, ODE에는 기본 Heun 또는 선택적으로 Euler를 사용합니다.

```sh
python -m training.sample_score \
  --checkpoint training-runs/vp-ve-baseline/separated/vp/score.pt \
               training-runs/vp-ve-baseline/separated/ve/score.pt \
  --particles 4096 --steps 1000 --show \
  --output training-runs/vp-ve-comparison
```

체크포인트 하나만 주면 해당 schedule의 SDE/ODE 두 행만 비교합니다. 둘을 주면 네 행입니다. 서로 다른 target의 체크포인트를 한 비교에 넣을 수 없습니다. 출력은 `comparison.png`, `samples.npz`, `report.json`입니다. `--output` 생략 시 timestamp 경로를 사용합니다. `--noise-seed`는 SDE 난수만, `--seed`는 공유 초기 Gaussian과 평가 target 표본을 바꿉니다. 샘플러는 CPU에서 실행합니다.

VP/VE는 동일한 표준 Gaussian z를 공유하지만 초기 입자는 각 prior std를 곱해 만듭니다. 각 VP/VE 내부에서는 SDE와 ODE가 동일한 입자로 시작합니다. 궤적의 y축은 같은 schedule의 두 행끼리 공유하며, 최종 histogram의 bin·축은 모든 행에서 공통입니다. 중간 밀도 배경을 사용하지 않습니다.

시작은 tau=1의 Gaussian 근사이고, 종료는 기본적으로 체크포인트의 학습 cutoff인 tau=0.001입니다. `--time-epsilon`은 이 cutoff 이상에서 조절할 수 있습니다. 종료분포는 정확한 clean endpoint 이전이므로 endpoint 절단 오차도 있습니다. VP와 VE의 중간 분포가 같다고 요구하지 않으며, 정확한 score와 일치하는 초기 분포 아래에서 각 schedule의 SDE/ODE가 같은 marginals를 만드는 관계와 실제 학습 결과를 구분합니다.

NPZ에는 `times [K+1]` (u), `forward_times [K+1]` (tau), `initial [methods,N]`, `target [N]`, `trace_indices [M]`, `trajectories [methods,K+1,M]`, `final [methods,N]`, `methods`가 들어갑니다. 보고서에는 terminal prior scale, 각 target W1, seed와 cutoff가 기록됩니다. 경험적 W1은 표본 간 거리이며 생성 품질이나 동등성의 증명은 아닙니다.

## 기존 코드와 구분

- **현재 VP/VE 실험:** `train_score` → `sample_score`, 체크포인트 `score.pt` (format 2)
- **기존 선형 보간 실험:** `train` → `sample`, 체크포인트 `models.pt` (format 1)

기존 파일과 모델은 재현용으로 보존합니다. 현재 VP/VE 학습에는 사용하지 않으며, loader도 잘못된 형식을 명시적으로 거부합니다. 기존 Flow Matching 모델은 별도 실험으로 남아 있습니다. VP/VE와 같은 중간 흐름이라고 해석하지 않습니다.

수학 참고: [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456), [저자 구현의 VP/VE와 reverse equations](https://github.com/yang-song/score_sde_pytorch/blob/main/sde_lib.py).


## VE 표시 확대

VE 행의 메인 궤적은 생성 시간 u=0.2 이후만 표시하고, y축은 해당 구간의 궤적 범위에 맞춥니다. 위쪽 작은 그래프에는 u=0, 0.05, 0.1, 0.2에 가장 가까운 적분 시점에서 **전체 생성 입자**로 계산한 분포 histogram을 표시합니다. 범례의 시간은 실제 snapshot 시간입니다. 분석적인 중간 밀도는 사용하지 않습니다.

VP 궤적과 최종 histogram은 기존대로 유지합니다. VP/VE 각각의 SDE·ODE 메인 궤적은 같은 y축 범위를 사용하며, 초기 분포 보조 그래프도 같은 VE pair 안에서 동일한 bin을 사용합니다. sampler와 학습 모델은 변경하지 않습니다. 새 NPZ에는 `early_times [S]`, `early_samples [methods,S,N]`도 저장합니다.


## FM과 함께 비교

`--flow-checkpoint`로 독립적인 FM ODE 행을 추가할 수 있습니다. [Flow Matching 확장 안내](FLOW_MATCHING.md)를 참조하세요. VP/VE 학습은 바뀌지 않습니다.
