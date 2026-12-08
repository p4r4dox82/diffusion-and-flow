# Diffusion & Flow

Reverse SDE, Probability Flow ODE, Flow Matching ODE의 입자 궤적과 분포 변화를 비교하는 **React + Vite** 프로젝트입니다. 현재는 배포용 기본 화면이며, 모델 학습과 시뮬레이션은 아직 구현하지 않았습니다.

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

Git 초기화, 원격 저장소 생성·연결 및 실제 배포는 아직 수행하지 않았습니다.

## 구현 예정

- 동일한 Gaussian 초기 입자로 세 생성 방식 비교
- 시간–위치 궤적, histogram 및 두 ODE의 속도장
- 목표 Gaussian mixture 프리셋
- 재생·일시정지·시간 탐색과 생성 설정 조절

정확한 함수에서의 이론적 관계와 학습·수치적분·표본 오차를 구분합니다.

참고: [Vite GitHub Pages 배포 가이드](https://vite.dev/guide/static-deploy.html#github-pages)
