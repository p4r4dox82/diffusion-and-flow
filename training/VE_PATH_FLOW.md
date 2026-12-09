# VE 경로 Flow Matching과 VE score PF ODE 비교

## 같은 경로, 다른 학습 출력

현재 VE forward 시간은 데이터에서 noise로 향하는 τ이며,

\[
x_\tau=y+s(\tau)\epsilon,\quad
s^2(\tau)=\sigma_{min}^2(r^{2\tau}-1),\quad
r=\sigma_{max}/\sigma_{min},\quad \epsilon\sim N(0,1)
\]

이다. 모델이 생성할 때 사용하는 시간은 u=1−τ이다. 따라서 FM에 사용할 조건부 경로와 그 미분은

\[
x_u=y+s(1-u)\epsilon,\qquad
\dot x_u=-s'(1-u)\epsilon.
\]

원본 데이터 y와 noise ε는 조건 c=(mean₁,mean₂,variance₁,variance₂,weight₁)마다 독립적으로 뽑는다. 경로는 Linear/Cosine FM에서 쓰던 보간으로 대체하지 않는다.

## 실제 구현한 학습 손실

VE에서는 s'(τ)=g²(τ)/(2s(τ))의 크기가 시간에 따라 크게 변한다. 모델의 입력 위치를 기존 score와 같은 √(1+s²)로 정규화하고, 출력은

\[
v_\phi(x,u,c)=s'(1-u)h_\phi(x,u,c)
\]

로 파라미터화했다. 손실은

\[
\mathcal L=\mathbb E\left[
\frac{|v_\phi(x_u,u,c)+s'(1-u)\epsilon|^2}{s'(1-u)^2}
\right]
=\mathbb E|h_\phi(x_u,u,c)+\epsilon|^2.
\]

이는 시간 가중치를 둔 conditional velocity 회귀다. 정규화되지 않은 raw velocity MSE와 시간별 가중치가 같지는 않다. 특히 이 VE 경로에서는 정규화된 velocity 목표가 −ε이므로, 기존의 +ε 노이즈 예측 손실과 부호·시간 표현을 제외하면 밀접하게 연결된다. **전혀 무관한 학습 목적 두 개를 비교하는 실험이 아니라 같은 경로에 대한 score/velocity 파라미터화의 연결을 확인하는 실험**이다.

FM 네트워크는 무작위로 초기화해서 별도로 학습한다. 기존 score 가중치를 복사하거나 score 출력·teacher 궤적을 회귀하지 않는다. Reflow도 사용하지 않는다. MLP 구조만 재사용하며, 내부 `ConditionalField('linear',...)`는 네트워크 생성용이다. Linear FM 학습 경로나 배치는 호출하지 않는다.

이상적인 해에서는

\[
h^*(x,u,c)=-\mathbb E[\epsilon\mid x_u=x,c],\quad
\nabla_x\log p_{1-u}(x\mid c)=-\mathbb E[\epsilon\mid x_u=x,c]/s(1-u)
\]

이므로

\[
v^*(x,u,c)=\tfrac12 g^2(1-u)\nabla_x\log p_{1-u}(x\mid c).
\]

오른쪽은 VE score PF ODE를 생성 방향 시간으로 쓴 속도장이다. 유한한 학습 오차가 없고 같은 시작 분포에서 적분하면 같은 속도장과 경로를 기대할 수 있다. 실제 두 독립 네트워크의 궤적이 정확히 일치한다고 가정하지 않는다.

## 학습 조건

기준: `training-runs/conditional-baseline/ve/model.pt`.

- 두 모델 모두 mean [−4,4], variance [0.09,1.44], weight [0.1,0.9] 범위의 두 Gaussian 조건부 모델.
- 기준 score checkpoint의 architecture, batch size, learning rate, seed, 조건 샘플링, 시간 cutoff를 읽어 맞춘다.
- 각 20,000 updates, batch 512, hidden width 96 × depth 3, Adam lr 0.001.
- VE σmin=0.01, σmax=20. τ는 [0.001,1]에서 균등 샘플링, 생성 u는 [0,0.999].
- cutoff τ>0을 두는 이유는 clean-start VE의 s'(τ)가 τ→0에서 발산하기 때문이다.

## 샘플링 비교 조건

- 표준정규 z를 한 번 뽑고 xinit=s(1)z를 두 방법에 동일하게 전달.
- Gaussian 초기화는 정확한 종단 noised-data mixture에 대한 공통 근사다. 정확한 VE 경로 시작분포는 y+s(1)ε이므로 이 근사와 학습·solver 오차를 구별해야 한다.
- 같은 목표 조건, 동일한 2,048개 입자, 같은 320개 시간 간격, 같은 Heun solver.
- 초기 seed=31415, 생성 u=0..0.999. 궤적 32개 표시; histogram은 2,048개 전체.
- Python에서는 두 네트워크를 직접 평가한다. 웹에서 사용하던 score 격자 보간은 쓰지 않는다.
- close, separated, imbalanced, custom(mean −2.2/2.7, variance 0.16/0.81, weight 0.65/0.35) 비교.
- 각 case의 target W1, 두 생성 분포 사이 W1, 동일 입자 endpoint RMSE, 표본 추출 오차의 참고값인 target-vs-target W1을 저장.
- 별도의 같은 noisy validation examples에서 두 normalized regression MSE와 normalized field disagreement도 계산.

## 실행

```bash
python -m training.train_ve_path_flow
python -m training.compare_ve_path_flow
```

학습 결과: `training-runs/ve-path-fm-20000/velocity.pt`.

비교 결과: `training-runs/ve-path-fm-comparison/{case}/comparison.png`, `samples.npz`, `report.json` 및 상위 `summary.json`.

기존 score 및 Linear/Cosine FM checkpoint는 덮어쓰지 않는다. 새 실험 output이 이미 존재하면 중단하므로 새 `--output`을 지정한다. `--device cpu|mps|cuda`로 학습 장치를 선택할 수 있다.
