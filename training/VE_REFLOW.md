# VE-path FM에서 Reflow 1회

## 어떤 모델을 학습하는가

Teacher는 `training-runs/ve-path-fm-20000/velocity.pt`의 조건부 VE-path FM이다. Teacher 가중치를 고정하고, 각 mixture 조건 c에 대해 넓은 VE prior에서 초기값 z를 생성한 뒤 teacher를 Heun 320 step으로 u=0부터 u=0.999까지 적분한다.

\[
z\sim N(0,s^2(1)),\qquad \hat y=T_{\mathrm{VE-FM}}(z,c).
\]

c를 그대로 유지하는 학습 pair (z,ŷ,c)를 저장하고, 새 student가 다음 직선 조건부 경로의 속도를 회귀한다.

\[
x_t=(1-t)z+t\hat y,\qquad
\mathcal L=\mathbb E\left[\|v_\psi(x_t,t,c)-(\hat y-z)\|^2\right].
\]

따라서 실제 데이터 y를 student의 직접적인 도착점으로 사용하지 않는다. Teacher 출력의 오차를 물려받을 수 있고, 실제 목표 분포에 대한 W1 개선을 보장하지 않는다. **Student는 원래 VE의 중간 분포를 유지하지 않는다.** 기존 VE-path FM과 달리 직선 coupling 경로를 사용한다.

## 설정

- Reflow round: **1회**. Teacher pair를 새로 만드는 절차 한 번과 student 학습 20,000 updates다.
- 학습 pair 16,384개, 별도 검증 pair 4,096개. 조건은 teacher의 전체 학습 범위에서 샘플링하므로 세 preset 전용 모델이 아니다.
- MLP width 96 × depth 3, batch 512, Adam lr 0.0003, fresh initialization.
- Prior 표준편차 약 20. 입력 위치를 prior 표준편차로 나누고, 예측 velocity도 동일한 상수로 정규화해서 학습한다. 이는 시간별 가중치 변화 없이 원래 MSE 전체에 상수를 곱한 것과 같다.
- 기존 score, VE-path FM, 이전 Reflow 실험을 덮어쓰지 않는다. Teacher SHA-256을 기록하고 학습 후 동일함을 검사한다.

## 비교 방법

VE score PF ODE, VE-path FM teacher, Reflow student에 동일한 평가 초기 입자 2,048개와 목표 조건을 사용한다. 학습 pair와 다른 seed 31415를 사용한다.

Teacher가 u=0..0.999에서 생성한 endpoint를 student는 t=0..1에 생성한다. 비교 그림의 공통 가로축을 t=0..1로 맞추기 위해 teacher 속도를

\[
\tilde v(x,t)=0.999\,v(x,0.999t)
\]

로 변환한다. 이 시간 재매개변수화는 경로나 도착점을 바꾸지 않는다.

- Dense reference: Heun 320 step.
- Few-step: Euler 1, 2, 4, 8, 16, 32 step (각각 NFE도 동일).
- 최종 target W1, student와 teacher 사이 최종 W1, 각 모델의 dense endpoint에 대한 few-step MAE를 계산한다.
- 시간-위치 그래프에서 endpoint chord와의 평균 제곱 차이로 직선성을 계산한다. 1D 위치 자체의 기하학적 길이가 아닌 시간에 따른 이동 패턴을 측정한다.
- close, separated, imbalanced, custom을 비교한다. 단일 seed이므로 일반적인 성능 우열의 근거로 사용하지 않는다.

## 실행

```bash
python -m training.train_ve_reflow
python -m training.evaluate_ve_reflow
```

- Student: `training-runs/ve-path-reflow-1/velocity.pt`
- Pair: 같은 폴더의 `pairs.npz`
- 비교: `training-runs/ve-path-reflow-1-comparison/{case}/comparison.png`, `few-step.png`, `report.json`, `samples.npz`
- 전체 비교: 상위 `summary.json`

이미 존재하는 output은 덮어쓰지 않는다. 다시 실행할 때에는 `--output`으로 새 폴더를 지정한다. 재학습 없이 결과만 다시 그리려면 evaluation 명령만 새 output으로 실행한다.
