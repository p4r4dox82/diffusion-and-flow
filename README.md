# Diffusion & Flow

Reverse SDE, Probability Flow ODE, Flow Matching ODE의 입자 궤적과 분포 변화를 비교하는 **React + Vite** 프로젝트입니다. 현재 웹앱은 배포용 기본 화면입니다. 1D mixture 데이터 생성과 모델 학습은 별도 Python 코드로 구현했으며, 로컬 생성 sampler와 비교 그래프를 지원하며 웹 연결은 아직 구현하지 않았습니다.


## 현재 score 학습 경로

Score는 endpoint 선형 보간 대신 **VP와 VE forward noising**으로 각각 학습합니다. 각 모델을 Reverse SDE와 Probability Flow ODE가 공유하므로 총 네 생성 방식을 비교합니다. VP와 VE는 prior scale이 다르며 중간 분포가 같다고 전제하지 않습니다. 수식·초기화 근사·전체 옵션은 [VP/VE 안내](training/VP_VE.md)를 참조하세요.

```sh
conda activate diffusion-flow
python -m training.train_score --sde both --preset all --steps 5000 \
  --output training-runs/vp-ve-baseline

python -m training.sample_score \
  --checkpoint training-runs/vp-ve-baseline/separated/vp/score.pt \
               training-runs/vp-ve-baseline/separated/ve/score.pt \
  --show
```

로컬 `training-runs/vp-ve-smoke-600/`에는 3개 프리셋 × VP/VE 각각 600 step의 검증용 score 모델이 있습니다. 비교 이미지는 `training-runs/comparisons/vp-ve-smoke-600/separated/comparison.png`입니다. 학습 산출물은 Git에서 제외합니다. 기존 선형 보간 코드와 모델은 과거 실험 재현용으로 보존합니다. Flow Matching은 VP/VE와 별도 학습 경로이며, 현재 웹사이트에는 아직 연결하지 않았습니다.

## Flow Matching 추가

새 FM은 cosine/sine 조건부 경로로 velocity를 직접 학습합니다. VP/VE score 학습은 변경하지 않습니다. [FM 안내](training/FLOW_MATCHING.md)에 수식과 비교 조건을 정리했습니다.

```sh
python -m training.train_flow --preset all --steps 5000 --output training-runs/flow-baseline
python -m training.sample_score \
  --checkpoint training-runs/vp-ve-baseline/separated/vp/score.pt \
               training-runs/vp-ve-baseline/separated/ve/score.pt \
  --flow-checkpoint training-runs/flow-baseline/separated/velocity.pt --show
```

로컬에는 각 프리셋 5,000 step으로 학습한 `training-runs/flow-baseline/`이 이미 있으므로 다시 학습하려면 새로운 output 경로를 지정합니다. 기존 선형 보간 FM과 구분되는 새 체크포인트입니다.

## 조건부 mixture 모델

기존 프리셋별 모델과 Reflow는 보존하며, 별도의 조건부 모델로 평균·분산·비중 조합을 입력할 수 있습니다. 현재는 성분 두 개, 평균 [-4,4], 분산 [0.09,1.44], 비중 [0.1,0.9]가 기본 학습 범위입니다. 수식과 표준편차/분산 구분, 지원 범위는 [조건부 학습 안내](training/CONDITIONAL.md)를 참조하세요.

```sh
python -m training.train_conditional --steps 20000 \
  --output training-runs/conditional-baseline
python -m training.sample_conditional \
  --checkpoint-dir training-runs/conditional-baseline \
  --means -2.2 2.7 --variances 0.16 0.81 --weights 0.65 0.35 --show
```

로컬 `conditional-smoke-2000`은 각 2,000 update의 코드 검증용 모델입니다. 같은 checkpoint로 세 프리셋과 custom target을 생성했지만, 아직 품질을 충분히 검증한 최종 모델은 아닙니다. 새 조건부 Reflow는 포함하지 않습니다. 기존 학습 결과 180개 파일의 SHA256 동일성은 검증용 폴더의 preservation manifest로 확인했습니다.

## 실행

Node.js 22.12 이상이 필요하며, Node.js 24 LTS 사용을 권장합니다.

```sh
npm ci
npm run dev
```

터미널에 표시되는 로컬 주소를 브라우저로 엽니다. 종료는 `Ctrl+C`입니다. Vite 개발 서버를 사용하므로 `index.html` 파일을 직접 여는 방식은 사용하지 않습니다.

## 빌드와 확인

```sh
npm run build
npm run preview
```

배포 파일은 `dist/`에 생성됩니다. `node_modules/`와 `dist/`는 Git에 올리지 않으며 `package-lock.json`은 함께 올립니다.

## 구조

```text
.github/workflows/deploy.yml  # GitHub Pages 자동 빌드·배포
public/                      # 빌드 시 그대로 복사되는 파일
src/
  components/MethodPanel.jsx # 세 생성 방식의 공통 패널
  data/methods.js            # 방식별 설명
  App.jsx                    # 기본 화면 구성
  main.jsx                   # React 진입점
  styles.css                 # 공통 반응형 스타일
index.html
package.json
package-lock.json
vite.config.js
```

## GitHub Pages

1. 이 프로젝트 폴더만 포함하는 전용 저장소에 소스를 올립니다. 상위 연구 저장소 전체를 업로드하지 않습니다.
2. 저장소 **Settings → Pages → Source**에서 **GitHub Actions**를 선택합니다.
3. `main` 브랜치에 push하거나 Actions에서 **Deploy to GitHub Pages**를 수동 실행합니다. 기본 브랜치가 다르면 `deploy.yml`의 `branches`를 수정합니다.
4. 배포 완료 후 Pages 설정 또는 workflow에 표시된 주소를 엽니다.

워크플로는 `npm ci`와 `npm run build` 후 `dist/`만 배포합니다. `base: './'` 설정으로 저장소 하위 경로에서도 정적 asset을 찾습니다. 현재는 단일 페이지와 anchor 탐색을 사용합니다. 향후 client-side 경로를 추가하면 Pages 새로고침 처리도 별도로 구성해야 합니다.

GitHub 저장소: https://github.com/p4r4dox82/diffusion-and-flow

배포 주소: https://p4r4dox82.github.io/diffusion-and-flow/

## 구현 예정

- 동일한 Gaussian 초기 입자로 세 생성 방식 비교
- 시간–위치 궤적, histogram 및 두 ODE의 속도장
- 목표 Gaussian mixture 프리셋
- 재생·일시정지·시간 탐색과 생성 설정 조절

정확한 함수에서의 이론적 관계와 학습·수치적분·표본 오차를 구분합니다.

참고: [Vite GitHub Pages 배포 가이드](https://vite.dev/guide/static-deploy.html#github-pages)

## 기존 선형 보간 실험 코드

Python 학습 코드는 `training/`에 있습니다. 설치, 수학적 손실, 데이터 생성과 체크포인트 사용법은 [학습 안내](training/README.md)를 참조합니다.

```sh
python -m pip install -r requirements-training.txt
python -m training.generate --preset separated --output training-runs/data/separated.npz
python -m training.train --preset all --output training-runs/baseline
```

현재 로컬 `training-runs/smoke-600/`에는 세 기본 프리셋 각각 600 step의 실행 결과가 있습니다. `training-runs/data/unequal-width-50000.npz`는 서로 다른 표준편차의 사용자 정의 데이터 생성 예시입니다. 이 산출물은 Git에서 제외되며, 다른 컴퓨터에서는 위 명령으로 생성합니다. 짧은 실행은 학습 코드 확인용이며 생성 품질 검증 결과는 아닙니다. Score 모델은 noise prediction으로 학습하고 score로 변환하며, velocity 모델은 별도로 직접 회귀합니다. 로컬 sampler는 아래 명령으로 실행하며 웹앱 연결은 아직 구현하지 않았습니다.


## 기존 선형 보간 결과 확인

```sh
python -m pip install -r requirements-training.txt
python -m training.sample --checkpoint training-runs/smoke-600/separated/models.pt
```

출력 폴더의 `comparison.png`에서 세 방식의 궤적과 최종 histogram을 볼 수 있습니다. `samples.npz`와 `report.json`도 함께 저장됩니다. sampler 설정과 endpoint 근사는 [학습 안내](training/README.md#로컬-sampler와-비교-그래프)를 참고하세요. GitHub에 업로드하지 않고 로컬에서만 실행할 수 있습니다.


## FM 두 경로 비교

`training.train_flow --path linear|cosine|both`로 경로를 선택할 수 있습니다. `both`이면 각 target마다 독립 velocity 모델 두 개를 저장합니다. `sample_score --flow-checkpoint`에 선형·cosine 체크포인트를 함께 주면 VP/VE 네 행과 FM 두 행을 비교합니다. 자세한 명령은 [FM 안내](training/FLOW_MATCHING.md#두-경로-선택)를 참조하세요. 기존 `flow-baseline`은 cosine/sine 모델이며 유지합니다.


## Reflow

선형 FM teacher로부터 endpoint pair를 만들고 1회 Reflow를 적용하는 학습·평가 코드를 추가했습니다. 세 target의 로컬 모델은 `training-runs/reflow-baseline/`, 비교 결과는 `training-runs/comparisons/reflow/`에 있습니다. [Reflow 안내](training/REFLOW.md)에 명령과 지표를 정리했습니다.


## 웹 설명과 MNIST Diffusion

왼쪽 목차, 단계별 Diffusion / Flow 비교, MNIST DDPM 소개와 실제 생성 결과를 제공합니다. MNIST 학습과 재현 방법은 [MNIST 안내](training/MNIST.md)를 참고하세요. 기존 1D 학습 실험은 그대로 유지합니다.
