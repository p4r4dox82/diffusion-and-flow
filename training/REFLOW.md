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

## 조건부 Reflow · 웹 연속 target 조절

고정 target Reflow와 별도로, 5개 mixture condition을 입력받는 Reflow를 학습합니다. Teacher와 학생은 같은 condition domain(mean −4~4, variance 0.09~1.44, weight 0.1~0.9)을 사용합니다. 원본 checkpoint는 변경하지 않습니다.

```sh
python -m training.train_conditional_reflow \
  --teacher training-runs/conditional-baseline/cosine/model.pt \
  --output training-runs/conditional-reflow-web --device cpu --rounds 1
python -m training.export_browser_flows \
  --conditional-reflow training-runs/conditional-reflow-web
```

기본값은 서로 다른 condition과 Gaussian z를 사용하는 학습 pair 65,536개, 독립 검증 pair 8,192개, teacher Heun 256 step, 학생 학습 20,000 updates, batch 512입니다. Teacher를 고정하고 (z, Phi_teacher(z,c), c)를 생성하며, 학생은 각 pair의 선형 경로에서 velocity를 회귀합니다. Teacher 가중치로 초기화하되 새로운 Adam optimizer를 사용합니다. 학습률은 0.0003에서 cosine schedule로 0.1배까지 줄입니다. `--rounds`를 늘리면 바로 앞 round를 teacher로 사용합니다. 출력 경로가 이미 있으면 실행을 거부합니다.

이번 1회 학습의 독립 검증 velocity MSE는 0.000723이며 초기 1.095881에서 감소했습니다. 검증 endpoint 512개의 teacher 적분을 Heun 512 step으로 재확인한 평균 차이는 약 0.00000905입니다. 이 값들은 생성 품질 지표나 target 분포에 대한 정확도가 아닙니다. 학생은 teacher의 편향을 물려받을 수 있습니다.

`public/flow-models/reflow-evaluation.json`에는 4개 target condition에 대해 브라우저 보간 적분과 직접 PyTorch Heun 적분을 비교한 오차, teacher와 학생의 dense endpoint 차이, 각 모델의 one-step 오차가 있습니다. 초기 입자 128개와 seed 31415를 공통으로 사용한 수치 검증입니다. 브라우저 추론과 PyTorch 추론의 별도 좌표별 검증값은 `validation.json`에 포함됩니다.


## Four conditional teacher families, three sequential rounds

Run `python -m training.train_reflow_paths`, then
`python -m training.export_reflow_paths`. Each of Linear, Cosine, VP and VE has
its own chain of three conditional students. Each student learns a linear
interpolation between the original physical Gaussian prior and endpoints of
the immediately preceding model, never endpoints of the original teacher
reused for all rounds. The full continuous mixture domain is retained.

Each round uses 65,536 training pairs, 8,192 independent validation pairs,
20,000 updates, batch size 512, and Heun 320 for teacher endpoints. Held-out
step doubling to 640 steps checks integration (mean absolute error <= .01).
The random student is trained with velocity MSE divided by prior variance;
input and output scaling by the prior standard deviation makes VE tractable.
Summaries save validation loss, teacher hash and integration error per round.
Completed checkpoints are reused when resuming; existing checkpoints are not
overwritten.

VP/VE describe the **original teacher path**. Their Reflow students use linear
endpoint interpolation, rather than repeating the VP/VE diffusion kernel. VE
retains the physical prior standard deviation approximately 20 in every round.
Teacher VP/VE integration stops at u=.999. For comparison with students, the
browser displays common progress s in [0,1] with teacher u=.999*s and scales
the teacher velocity by .999. Students reach s=1. Select the teacher family
and toggle Teacher/Reflow 1/2/3 independently in the interaction panel.
More rounds need not improve agreement with the actual target distribution.

Validation results are saved in `public/flow-models/reflow-path-evaluation.json`,
including checkpoint hashes. Browser velocity parity maximum absolute error
was 8.62e-5; direct PyTorch/browser Heun320 endpoint comparison (128 particles
per model, default condition) had maximum mean absolute error 4.09e-4.
All 16 models had finite trajectories for three target conditions with 2,048
particles and identical physical priors within each family. These checks
validate inference, not sample quality. The present VE students broaden the
endpoint distribution over successive rounds; the interface explicitly notes
this observed training error rather than implying monotonic improvement.


### Two-level web controls

The Reflow panel now selects (1) VP/VE teacher family and (2) Linear/Cos-Sin
**time progression**. The four UI combinations reuse the two trained chains;
they are not four independently trained interpolation paths. With q(s)=s or
sin²(πs/2), each velocity is evaluated at q(s) and multiplied by q′(s). The
VP/VE teacher additionally maps its original time to .999*q(s). Student
position grids use the transformed time as well. Round toggles, overlay mode
and selected-particle linearity metrics work for each combination.
