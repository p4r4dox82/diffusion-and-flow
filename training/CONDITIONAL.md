# 평균·분산·비중을 입력받는 조건부 모델

기존 고정 target 모델·Reflow·결과는 그대로 보존합니다. 새 코드는 `conditional.py`, `train_conditional.py`, `sample_conditional.py`이며 기존 trainer와 checkpoint 형식을 바꾸지 않습니다.

## 1. 무엇이 달라졌는가

이전에는 close, separated, imbalanced 각각에 모델을 따로 학습했습니다. 조건부 모델은 Gaussian mixture의 파라미터를 네트워크 입력으로 받아, 하나의 모델이 여러 조합을 구분하도록 학습합니다.

$$
c=(\mu_1,\mu_2,v_1,v_2,w),\qquad
p_{\mathrm{data}}(y\mid c)=w\mathcal N(y;\mu_1,v_1)+(1-w)\mathcal N(y;\mu_2,v_2).
$$

**v는 표준편차가 아니라 분산**입니다. 샘플 생성에는 $\sqrt{v_k}$를 사용합니다. 현재는 Gaussian 성분 두 개를 지원하며 가변 개수의 성분이나 모든 형태의 임의 분포를 지원하는 모델은 아닙니다.

학습 모델은 target별 모델이 아니라 VP score, VE score, FM Linear, FM Cosine/Sine의 **공유 모델 네 개**입니다. 각 score에서 SDE와 PF ODE를 만들므로 생성 방식은 여섯 개입니다. 조건 c는 하나의 생성 궤적을 적분하는 동안 고정합니다.

## 2. 조건의 학습 범위와 표본 추출

기본 범위:

| 항목 | 범위 | 학습 시 추출 |
| --- | --- | --- |
| 두 평균 | [-4,4] | 각각 균등 |
| 두 분산 | [0.09,1.44] | 각각 log-uniform |
| 첫 성분 비중 | [0.1,0.9] | 균등 |

분산 범위는 표준편차 [0.3,1.2]에 해당합니다. 평균을 순서대로 정렬하면서 분산과 비중도 함께 재배열하여 같은 분포를 서로 다른 성분 번호로 표현하는 중복을 줄입니다. CLI에서 평균을 거꾸로 지정해도 같은 분포로 canonicalize됩니다. 평균이 같을 때는 분산·비중을 추가 정렬 기준으로 사용합니다.

매 batch의 **각 표본마다** 조건 c를 새로 뽑고, 그 조건의 mixture에서 y 하나를 뽑습니다. 미리 정한 세 프리셋만 섞는 것이 아닙니다. 조건 분포를 $\rho(c)$라 하면 학습은 이 연속적인 조합 범위 전체에 대한 평균 손실을 줄입니다. 조건을 입력하지 않고 데이터를 섞는 방식과 다릅니다.

평균은 선형 정규화, 분산은 log를 취한 뒤 정규화, 비중은 선형 정규화하여 네트워크에 제공합니다. 원래 조건과 범위는 checkpoint에 함께 저장됩니다.

새 조합에서 재학습 없이 생성은 가능하지만 **학습 범위 안이라는 사실만으로 정확도가 보장되지는 않습니다.** 조합별 검증이 필요합니다. 기본 sampler는 범위 밖 입력을 거부하며, `--allow-extrapolation`을 명시하면 경고와 보고서 표기를 남기고 실행합니다. 입력을 조용히 clamp하지 않습니다. weight 범위는 성분 순서 교환에도 동일하게 유지되도록 기본 구현에서 0.5에 대해 대칭이어야 합니다.

## 3. 조건부 score 학습의 수학

### 이전의 고정 target

$$
y\sim p_{\mathrm{data}},\quad \epsilon\sim\mathcal N(0,1),\quad
x_\tau=\alpha(\tau)y+\sigma(\tau)\epsilon.
$$

모델은 $\epsilon_\theta(x_\tau,\tau)$를 학습하고 $s_\theta=-\epsilon_\theta/\sigma$로 변환했습니다. 하나의 고정 target의 noisy density를 나타냅니다.

### 새로운 조건부 target

$$
c\sim\rho(c),\quad y\sim p_{\mathrm{data}}(\cdot\mid c),\quad
\epsilon\sim\mathcal N(0,1),\quad
x_\tau=\alpha(\tau)y+\sigma(\tau)\epsilon.
$$

$$
\boxed{
\mathcal L_{\mathrm{score,cond}}(\theta)
=\mathbb E_{c,\tau,y,\epsilon}
\left[\left|\epsilon_\theta(x_\tau,\tau,c)-\epsilon\right|^2\right]
}
$$

VP·VE의 forward SDE, alpha/sigma와 조건부 정답 noise는 그대로입니다. **기댓값에 조건 추출이 추가되고 네트워크 입력에 c가 추가된 것**이 핵심 차이입니다. VP/VE noising을 endpoint 선형 보간으로 바꾸지 않습니다.

주어진 c와 y에서 조건부 kernel은 여전히 Gaussian입니다.

$$
p_\tau(x\mid y,c)=\mathcal N(x;\alpha(\tau)y,\sigma(\tau)^2),\qquad
\partial_x\log p_\tau(x_\tau\mid y,c)=-\epsilon/\sigma(\tau).
$$

제곱오차의 이상적 최적해와 score identity에 의해

$$
\epsilon_\theta^*(x,\tau,c)=\mathbb E[\epsilon\mid x_\tau=x,c],
$$

$$
\boxed{
s_\theta(x,\tau,c)=-\frac{\epsilon_\theta(x,\tau,c)}{\sigma(\tau)}
\approx\partial_x\log p_\tau(x\mid c)
}
$$

를 얻습니다. 미분은 조건을 고정한 상태에서 **위치 x에 대해** 합니다. mean이나 variance에 대해 미분하는 score가 아닙니다. noise MSE는 이전과 마찬가지로 sigma² 가중치의 denoising score matching에 대응합니다.

두 조건에서 같은 x, tau라도 score는 다를 수 있습니다. c를 입력하지 않고 여러 target 표본을 합치면, 원하는 target을 선택하는 모델 대신 통합된 mixture family의 주변분포를 학습하게 됩니다.

## 4. 생성 방정식의 변화

선택한 c는 생성 내내 고정합니다. 생성 시간 $u=1-\tau$에서

$$
dX_u=[-f(X_u,1-u)+g(1-u)^2s_\theta(X_u,1-u,c)]du+g(1-u)dW_u,
$$

$$
\frac{dX_u}{du}=-f(X_u,1-u)+\frac12g(1-u)^2s_\theta(X_u,1-u,c).
$$

기존 sampler의 score 평가에 c가 추가될 뿐, Reverse SDE/PF ODE 공식 자체는 바뀌지 않습니다. VP는 N(0,1), VE는 기존 terminal-noise scale의 Gaussian에서 시작합니다. 유한 시간 prior 근사와 endpoint 절단 오차는 조건부 모델에서도 남습니다. 특히 VE의 정확한 terminal law에는 조건에 따른 데이터 평균과 분산이 남으므로 공통 Gaussian 초기화가 정확한 조건부 terminal law라고 주장하지 않습니다.

## 5. 조건부 Flow Matching

$$
c\sim\rho(c),\quad z\sim\mathcal N(0,1),\quad y\sim p_{\mathrm{data}}(\cdot\mid c),\qquad z\perp y\mid c.
$$

각 path의 계수 a,b를 사용하여

$$
x_t=a(t)z+b(t)y,\qquad u_t=\dot a(t)z+\dot b(t)y
$$

를 만들고

$$
\boxed{
\mathcal L_{\mathrm{FM,cond}}(\phi)=\mathbb E_{c,t,z,y}
\left[|v_\phi(x_t,t,c)-u_t|^2\right]
}
$$

를 최소화합니다. 선형은 a=1-t, b=t, 정답 y-z이고 cosine/sine은 기존 삼각함수 경로와 그 미분을 그대로 사용합니다. 이상적 최적해는

$$
v^*(x,t,c)=\mathbb E[u_t\mid x_t=x,c].
$$

생성은 $dX_t/dt=v_\phi(X_t,t,c)$를 적분합니다. Score를 별도로 계산하거나 중간 밀도를 평가하지 않습니다. 선형 FM의 학습용 경로와 실제 생성 궤적은 여전히 다른 개념입니다.

## 6. 실행

환경과 패키지는 기존 `diffusion-flow`, `requirements-training.txt`를 그대로 사용합니다.

```sh
conda activate diffusion-flow

# 네 모델 각각 연속적인 조건 조합에 대해 학습
python -m training.train_conditional \\
  --models vp ve linear cosine --steps 20000 \\
  --output training-runs/conditional-baseline
```

기본 hidden width는96, depth는3입니다. 조건 feature 5개가 위치·시간 feature와 함께 들어갑니다. 학습 범위를 바꾸려면 다음처럼 지정합니다.

```sh
python -m training.train_conditional \\
  --mean-range -4 4 --variance-range 0.09 1.44 --weight-range 0.1 0.9 \\
  --steps 20000 --output training-runs/conditional-custom-domain
```

기존 디렉터리는 덮어쓰지 않습니다. 새 checkpoint는 format4이고 `condition_names`, `condition_domain`, kind, architecture를 포함합니다. 기존 프리셋별 모델과 호환되는 것으로 가장하지 않고 별도 loader로 읽습니다. 저장 경로는 `<output>/vp/model.pt`, `ve/model.pt`, `linear/model.pt`, `cosine/model.pt`입니다.

### 원하는 조합으로 생성

```sh
python -m training.sample_conditional \\
  --checkpoint-dir training-runs/conditional-baseline \\
  --means -2.2 2.7 --variances 0.16 0.81 --weights 0.65 0.35 \\
  --show
```

이 예시의 target은

$$
0.65\mathcal N(-2.2,0.16)+0.35\mathcal N(2.7,0.81)
$$

이며 표준편차는 각각0.4, 0.9입니다. 같은 checkpoint-dir로 파라미터만 바꾸면 모델 재학습 없이 다른 조건을 생성합니다. `--preset close`, `separated`, `imbalanced`도 지원하지만 모델을 선택하는 옵션이 아니라 해당 수치 조건을 기존 공유 모델에 입력하는 옵션입니다. custom이면 `--means`, `--variances`, `--weights`를 모두 지정해야 합니다.

출력은 기존처럼 PNG, NPZ, report.json이며 report에는 canonical condition, 원래 분산 값, 범위 안/밖 여부, 실제 사용한 checkpoint 목록이 기록됩니다. 모델은 매번 바뀌지 않고 조건만 바뀝니다.

## 7. 현재 검증 실행과 한계

코드 검증용으로 네 모델을 CPU에서 **각각2,000 update, width64, batch256** 학습하여 `training-runs/conditional-smoke-2000/`에 저장했습니다. 이는 기본값20,000 update·width96으로 학습한 최종 모델이 아닙니다. 전체 조건 공간에 대해 충분한 품질을 검증한 것으로 보지 않습니다.

같은 네 checkpoint를 고정하고 다음 target들로 생성 결과를 확인합니다.

- 기존 close, separated, imbalanced의 수치 조건
- 기존 프리셋과 다른 평균·분산·비중의 custom 조합

고정 validation batch는 학습과 다른 난수 스트림으로 조건과 데이터를 추출합니다. 평균 validation loss는 일부 어려운 조건의 낮은 품질을 가릴 수 있으므로, 특정 조합의 생성 histogram과 여러 seed도 확인해야 합니다. loss 숫자는 noise/velocity 사이 또는 FM path 사이에 직접 비교하지 않습니다.

재현 가능한 짧은 검증 모델 사용 예:

```sh
python -m training.sample_conditional \\
  --checkpoint-dir training-runs/conditional-smoke-2000 \\
  --means -2.2 2.7 --variances 0.16 0.81 --weights 0.65 0.35 --show
```

## 8. 이전 모델과 Reflow 보존

기존 `vp-ve-baseline`, `flow-baseline`, `flow-linear-baseline`, `reflow-baseline`, 각 비교 이미지와 표본은 수정하거나 덮어쓰지 않습니다. 전환 전 파일의 SHA256 manifest를 남겨 동일성을 확인합니다.

기존 Reflow는 세 개 고정 target에 대한 모델입니다. 새 조건부 Reflow는 아직 구현하지 않았습니다. 이후 확장한다면 조건도 pair에 보존해야 합니다.

$$
\hat y=T_{\mathrm{teacher}}(z;c),\quad
x_t=(1-t)z+t\hat y,\quad
\mathcal L_{\mathrm{reflow,cond}}=\mathbb E_{c,z,t}[|v(x_t,t,c)-(\hat y-z)|^2].
$$

Teacher pair를 만들 때와 학생 학습·생성 시 같은 c를 사용해야 하며, 기존 고정 target의 Reflow checkpoint를 그대로 조건부 모델로 부를 수는 없습니다.

새 코드와 결과도 로컬에만 저장하며 GitHub Pages에는 자동 반영하지 않습니다.

참고: [Score SDE](https://arxiv.org/abs/2011.13456), [Flow Matching](https://arxiv.org/abs/2210.02747).
