# 1회 Reflow 실험

기존 선형 FM을 frozen teacher로 사용해 Gaussian 초기점 z의 실제 ODE 도착점 y_hat을 생성합니다. 기존 teacher와 실제 target 데이터는 바꾸지 않습니다. Student는 teacher 가중치에서 시작하며 optimizer는 새로 만듭니다.

## 수식

- Teacher endpoint: `y_hat = Phi_teacher(z)` (t=0 → 1, Heun 512 step)
- Paired training input: `x_t = (1-t)z + t*y_hat`
- Regression target: `y_hat-z`
- Loss: `E[|v_student(x_t,t)-(y_hat-z)|^2]`, `t ~ Uniform(0,1)`

기존 FM의 독립적인 `(z,y)` pairing을 teacher의 결정적 `(z,Phi_teacher(z))` pairing으로 바꾸는 것이 핵심입니다. 이 코드는 uniform-time Reflow이며 t=0만 학습하는 별도 one-step distillation은 아닙니다. 1D에서 공간 경로 길이만 비교하면 단조로운 곡선의 시간에 따른 휘어짐을 구분하지 못하므로 시간–위치 직선성을 측정합니다.

## 학습

```sh
conda activate diffusion-flow
python -m training.train_reflow \
  --teacher training-runs/flow-linear-baseline/separated/velocity.pt \
  --steps 5000 --teacher-steps 512 \
  --output training-runs/reflow-new/separated
```

기본 train pair는 16,384개, validation pair는 독립 Gaussian 4,096개입니다. 검증 입력은 별도 pair와 시간 난수로 생성합니다. Batch 512, Adam lr=0.001, seed=2026이며 CPU에서 실행합니다. Pair 생성과 학습 모두 수행하므로 기존 FM 학습만 하는 것보다 teacher 생성 비용이 추가됩니다. `--init fresh`는 teacher 초기화 대신 새 가중치로 시작합니다.

출력은 `velocity.pt`, `pairs.npz`, `config.json`, `loss.csv`, `summary.json`입니다. 체크포인트는 기존 format 3에 `coupling=teacher_flow`, `reflow_round`, teacher 경로·SHA256·생성 step 수를 추가해 기존 독립 FM과 구분합니다. 기존 모델과 폴더를 덮어쓰지 않습니다.

현재 세 프리셋 각각의 1회 Reflow가 `training-runs/reflow-baseline/<preset>/`에 학습되어 있습니다. 모두 teacher pair 생성 512 step, 학생 학습 5,000 step입니다.

## 전용 비교 그림

```sh
python -m training.evaluate_reflow \
  --teacher training-runs/flow-linear-baseline/separated/velocity.pt \
  --reflow training-runs/reflow-baseline/separated/velocity.pt \
  --show
```

같은 unseen Gaussian 4,096개를 사용합니다. 위 두 행은 teacher와 student의 dense Heun 512 step 궤적·최종 histogram입니다. 마지막 행은 Euler 1·2·4·8·16·32 step의 오차와 one-step histogram입니다.

- Chord MSE: 각 경로와 그 자신의 시작·끝점을 일정 속도로 연결한 직선의 시간평균 제곱편차
- Velocity deviation: 유한차분 속도와 전체 변위/시간의 평균 제곱편차
- MAE to own dense endpoint: 같은 초기 입자에서 저step Euler와 해당 모델의 dense 결과의 절대오차
- MAE to teacher dense endpoint: 같은 초기 입자의 teacher 기준 결과와 차이
- Target W1: 최종 경험분포와 독립적인 실제 mixture target 표본 사이의 거리

Heun 512 step도 정확한 해가 아니라 수치적 기준입니다. Dense Heun은 1,024 NFE, K-step Euler는 K NFE이므로 보고서에 평가 횟수를 구분합니다. 생성 정확도 향상은 학습/teacher 생성의 추가 계산 비용과 별개로 해석합니다.

## 전체 sampler에 추가

`training.sample_score --flow-checkpoint`에 기존 Linear, Cosine/Sine, Reflow 체크포인트를 함께 줄 수 있습니다. `Reflow 1`을 별도 행으로 표시합니다. 같은 path라도 기본 FM과 Reflow는 구분하며, 같은 path·같은 Reflow round를 중복 제공하는 것은 거부합니다.

## 해석 범위

Reflow는 실제 target을 새로 학습하는 것이 아니라 teacher의 도착점 분포를 학습합니다. Teacher의 오류도 물려받을 수 있으며 정확한 target W1 향상을 보장하지 않습니다. 유한한 pair와 학생 모델의 회귀 오차, teacher/student의 수치적분 오차도 남습니다. 여러 seed에 대한 일반적인 우월성을 주장하지 않습니다.

참고: [Flow Straight and Fast](https://arxiv.org/abs/2209.03003), [저자 Reflow loss 구현](https://github.com/gnobitab/RectifiedFlow/blob/main/ImageGeneration/losses.py).
