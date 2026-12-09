# Flow Matching 선형 및 cosine/sine 경로 비교

VP/VE score 모델은 유지하고, 선형·cosine/sine 경로에 대한 독립적인 velocity 모델 두 개를 각 target 프리셋에 추가합니다. 전체 비교는 VP Reverse SDE, VP PF ODE, VE Reverse SDE, VE PF ODE, FM Linear ODE, FM Cosine/Sine ODE의 여섯 행입니다. FM 하나만 선택하면 다섯 행입니다. 웹앱과 별개로 로컬 Python에서 실행합니다.

## 두 경로 선택

현재 FM은 **선형과 cosine/sine을 모두 지원**합니다. `--path linear`, `--path cosine`, `--path both`로 선택합니다. 기존 명령의 동작을 보존하도록 기본값은 `cosine`입니다.

| path | a(t), b(t) | 조건부 속도 |
| --- | --- | --- |
| linear | 1-t, t | y-z |
| cosine | cos(pi t/2), sin(pi t/2) | -(pi/2)sin(pi t/2)z+(pi/2)cos(pi t/2)y |

두 방식 모두 같은 Gaussian prior, target, 독립 끝점 pairing, MLP 구조와 seed를 사용합니다. 같은 seed에서는 생성한 `(z,y,t)`가 같고, 경로와 그 미분만 달라집니다. 두 학습은 독립 모델과 optimizer를 사용하며, loss 크기는 학습 목표의 scale이 달라 직접 비교하지 않습니다.

```sh
# 두 경로를 처음부터 학습: 프리셋 3개 × 경로 2개 = velocity 모델 6개
python -m training.train_flow --path both --preset all --steps 5000 \
  --output training-runs/flow-dual
```

`--path both` 출력은 `<output>/<preset>/linear/velocity.pt`, `<output>/<preset>/cosine/velocity.pt`입니다. 단일 path를 선택하면 기존대로 `<output>/<preset>/velocity.pt`입니다. 두 경로 모두 format 3이며 checkpoint의 schedule로 구분합니다. 기존 cosine checkpoint도 그대로 읽습니다.

현재 로컬에는 cosine 5,000 step 모델이 `training-runs/flow-baseline/`, 선형 5,000 step 모델이 `training-runs/flow-linear-baseline/`에 있습니다. 두 모델을 함께 비교하려면:

```sh
python -m training.sample_score \
  --checkpoint training-runs/vp-ve-baseline/separated/vp/score.pt \
               training-runs/vp-ve-baseline/separated/ve/score.pt \
  --flow-checkpoint training-runs/flow-linear-baseline/separated/velocity.pt \
                    training-runs/flow-baseline/separated/velocity.pt --show
```

VP/VE 네 방식 뒤에 FM Linear, FM Cosine/Sine 두 행이 추가됩니다. FM 두 모델만 비교하려면 `--checkpoint` 옵션을 생략합니다. 두 FM 궤적은 같은 y축 범위, 모든 최종 histogram은 같은 bin과 축을 사용합니다. 같은 path의 중복 checkpoint는 혼동을 막기 위해 거부합니다. 기본 score 비교 시 FM도 공통 u=0.999까지 적분하고, FM 단독 비교는 t=1까지 적분합니다.

이하 cosine/sine 구성과 기존 단일 checkpoint 예시는 그대로 사용할 수 있습니다.

## 조건부 학습 경로

FM에서는 학습 정답을 만들기 위한 경로가 필요합니다. 기존 직선 보간 대신 다음 trigonometric 경로를 사용합니다.

- 독립 끝점: z ~ N(0,1), y ~ target mixture
- a(t)=cos(pi t/2), b(t)=sin(pi t/2)
- x_t=a(t)z+b(t)y
- 조건부 속도 u_t=-(pi/2)sin(pi t/2)z+(pi/2)cos(pi t/2)y
- t ~ Uniform(0,1), 시간 방향은 noise 0 → data 1
- L_FM=E[|v_phi(x_t,t)-u_t|^2]

이는 coefficient가 시간에 대해 선형인 `x_t=(1-t)z+t y`를 사용하지 않는 선택입니다. 여전히 끝점 쌍에서 학습 입력을 만드는 보간 규칙은 존재합니다. endpoint 샘플만 주고 아무런 경로 가정 없이 학습하는 방법은 아닙니다. 실제 생성 궤적은 각 학습 경로를 그대로 재현하는 것이 아니라 학습한 조건부 평균 속도장으로 적분한 결과입니다.

두 계수의 합이 1인 직선 보간과는 다르게 a^2+b^2=1이며, score나 정확한 marginal density는 계산하지 않습니다. 이 FM 경로와 기존 VP/VE 스케줄을 일부러 동일하게 맞추지 않습니다. 따라서 중간 분포나 ODE의 속도장이 같아야 하는 실험이 아니라, 같은 target에 도달하는 서로 다른 생성 흐름을 비교하는 실험입니다.

## 학습

프로젝트 루트에서 다음을 실행합니다.

```sh
conda activate diffusion-flow
python -m training.train_flow --preset all --steps 5000 \
  --output training-runs/flow-baseline
```

`--preset separated`로 target 하나만 학습할 수 있습니다. `--means`, `--stds`, `--weights`도 VP/VE와 동일하게 지원합니다. 각 target마다 새 velocity MLP를 학습하고 `velocity.pt`, `config.json`, `loss.csv`, `summary.json`을 저장합니다. 저장 폴더가 이미 있으면 새 경로를 지정합니다.

기본 MLP 구조, batch 크기, optimizer와 학습 횟수는 VP/VE 기본값과 맞췄습니다. 조건부 velocity MSE는 확률적인 끝점 쌍에 대한 오차이므로 최적값이 0일 필요는 없습니다. noise prediction MSE와 숫자 자체를 비교하지 않습니다.

`velocity.pt`는 format 3이고 path 이름을 포함합니다. 기존 format 1의 선형 보간 모델이나 format 2의 VP/VE score 체크포인트와 섞어 로드할 수 없습니다.

## 다섯 방식 비교

```sh
python -m training.sample_score \
  --checkpoint training-runs/vp-ve-baseline/separated/vp/score.pt \
               training-runs/vp-ve-baseline/separated/ve/score.pt \
  --flow-checkpoint training-runs/flow-baseline/separated/velocity.pt \
  --particles 4096 --steps 1000 --show \
  --output training-runs/comparisons/with-flow/separated
```

`--flow-checkpoint`를 생략하면 기존 VP/VE 네 행 비교가 유지됩니다. FM만 확인할 수도 있습니다.

```sh
python -m training.sample_score \
  --flow-checkpoint training-runs/flow-baseline/separated/velocity.pt --show
```

세 모델의 target mixture 파라미터가 같아야 비교를 허용합니다. 같은 이름이라도 평균·표준편차·비중이 다르면 오류를 냅니다. VP와 FM은 같은 z에서, VE는 동일한 z를 VE prior scale로 확대한 위치에서 시작합니다. 입자 ID와 색상은 일치하지만 VE의 실제 초기 위치는 VP/FM과 다릅니다.

FM은 `dx/dt=v_phi(x,t)`를 두 PF ODE와 같은 Heun 방법으로 적분합니다. SDE 난수 seed 변경은 FM 결과에 영향을 주지 않습니다. VP/VE와 함께 비교할 때는 같은 표시·적분 시간 격자를 사용하여 마지막 u=1-epsilon까지 생성하며, FM도 clean endpoint 직전에서 멈추는 근사가 포함됩니다. FM 단독 실행은 기본 t=1까지 생성합니다. 각 시간의 noise 수준이 같다는 의미는 아닙니다.

## 시각화와 결과 파일

- VP 두 행: 전체 시간의 궤적
- VE 두 행: u>=0.2의 확대 궤적과 위쪽 초기 분포 보조 그래프
- FM 행: 전체 시간의 궤적 (선형은 녹색, cosine/sine은 보라색 histogram)
- 최종 histogram: 모든 행에서 공통 bin, 위치 축과 density 축 사용

`comparison.png`, `samples.npz`, `report.json`을 저장합니다. NPZ의 첫 축 methods가 기존 4개에서 5개로 늘어나며, FM만 실행하면 1개입니다. 보고서에는 FM checkpoint, path 이름과 학습 횟수를 별도로 기록합니다. 같은 조건으로 FM을 추가해도 기존 VP/VE의 표본과 궤적은 바뀌지 않습니다.

현재 실험은 각 모델의 학습·prior·적분 근사가 포함된 결과입니다. 한 번의 생성 W1만으로 알고리즘 우열이나 분포 동일성을 주장하지 않습니다.

참고: [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).

## 웹 Chapter 03 인터랙션

Flow Matching 설명 다음에 Linear / Cosine-Sine 결과를, Reflow 설명 다음에 teacher / Reflow 결과를 표시합니다. Chapter 02와 공통인 `PropagationPlot` 차트로 궤적·현재 histogram·목표 밀도를 그립니다. 재샘플링, 시간 탐색, 입자 강조와 궤적 클릭을 지원합니다.

```sh
python -m training.export_browser_flows
npm run dev
```

Exporter는 이미 학습된 `conditional-baseline/{linear,cosine}/model.pt`, `conditional-reflow-custom-3rounds-20261209/`와 세 preset의 `flow-linear-baseline` / `reflow-baseline` 체크포인트를 읽습니다. 새 모델을 학습하거나 기존 checkpoint를 변경하지 않습니다. `public/flow-models`의 가중치 JSON에 원본 checkpoint 상대 경로와 SHA256을 기록합니다. `validation.json`에는 동일한 입력에 대한 PyTorch 출력이 있습니다.

브라우저는 신경망의 velocity를 시간별 385개 위치 격자에서 평가하고 선형 보간하며, 320 step Heun으로 2,048개 입자를 전파합니다. 64개 궤적을 보여주고, 각 모델은 같은 표준정규 초기 입자를 공유합니다. 표시한 histogram은 현재 시간의 입자 분포이고 점선은 최종 target입니다. 최초 접근 시 worker에서 계산하고, 같은 모델·target에서 재샘플링하면 velocity table을 재사용합니다.

조건부 FM과 새 조건부 Reflow 모두 mean −4~4, variance 0.09~1.44, weight 0.1~0.9를 연속 조절합니다. 새 Reflow 모델이 있으면 `reflow.json`에 동일한 조건부 FM teacher와 각 Reflow round를 내보냅니다. 기본 체크포인트는 `training-runs/conditional-reflow-web/round-1/model.pt`입니다. 다른 경로는 exporter의 `--conditional-reflow`로 지정합니다. 기존 고정 target 결과는 별도 `reflow-fixed.json`과 preset 파일에 보존하며 새 조건부 모델이 없을 때만 legacy 선택 UI를 사용합니다. 학습 절차와 검증은 [Reflow 안내](REFLOW.md#조건부-reflow--웹-연속-target-조절)를 참고하세요.

## VP / VE diffusion-path FM (web)

The experiment path selector loads independently trained conditional velocities:
`fm-vp.json`, `fm-ve.json`, or the existing Linear/Cosine pair. Both diffusion-path
models use 20,000 updates and continuous mixture conditions. Reflow keeps its
conditional Cosine teacher.

With generation time u = 1 − τ, the conditional path is
x_u = α(τ)y + σ(τ)z and its velocity is −α′(τ)y − σ′(τ)z.
VP uses vθ = βx/2 + [β/(2σ)]hθ; VE uses vθ = [g²/(2σ)]hθ.
Both regress hθ toward −z. This is physical conditional velocity MSE weighted by
1/k(τ)², where k is the multiplier of hθ. It is mathematically related to noise
regression; weights are initialized and trained independently of the score models.

Train VP with `.venv/bin/python -m training.train_vp_path_flow --device cpu`.
The existing VE training entry point is `training.train_ve_path_flow`.
Export both with `.venv/bin/python -m training.export_browser_diffusion_flows`.
Training scripts refuse to overwrite existing output directories.

The browser integrates with Heun, 320 steps, to u = 0.999 (τ = 0.001), avoiding
the singular endpoint parameterization. VP starts at N(0,1), VE at a Gaussian
with standard deviation approximately 20. These are approximations to the
terminal noised-data distributions. Changing paths preserves the mixture and
standard-normal random seed, while the physical prior scale changes.


The FM panel now has only VP/VE family buttons. Each displays Linear and
Cos/Sin **time progression** graphs together, using u=.999*s or
u=.999*sin²(πs/2), respectively, with the chain-rule velocity multiplier.
These graphs reuse the selected learned diffusion-path velocity; they do not
represent separately trained Linear/Cosine endpoint interpolations. The UI
states this distinction explicitly. Original interpolation checkpoints remain
available on disk. Browser tests verified both VP and VE graph pairs.
