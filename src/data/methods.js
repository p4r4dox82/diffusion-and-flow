export const methods = [
  {
    "id": "sde",
    "tag": "SCORE → STOCHASTIC DYNAMICS",
    "title": "Reverse SDE",
    "description": "학습한 score로 drift를 구성하고, 매 단계 무작위 노이즈를 더합니다.",
    "trajectoryLabel": "확률적 입자 궤적",
    "caption": "같은 초기 위치에서도 생성 경로는 달라질 수 있습니다."
  },
  {
    "id": "ode",
    "tag": "SCORE → VELOCITY",
    "title": "Probability Flow ODE",
    "description": "동일한 score로 결정적인 속도장을 구성하여 입자를 이동시킵니다.",
    "trajectoryLabel": "결정적 입자 궤적",
    "caption": "대응하는 SDE와 시간별 분포를 공유합니다."
  },
  {
    "id": "fm",
    "tag": "CONDITIONAL VELOCITY → VELOCITY",
    "title": "Flow Matching ODE",
    "description": "끝점 쌍으로 만든 경로의 조건부 속도를 회귀해 속도장을 배웁니다.",
    "trajectoryLabel": "학습한 흐름의 궤적",
    "caption": "대응 조건에서 score 기반 ODE와 같은 속도장을 얻습니다."
  }
];
