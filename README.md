# gpt2-beam-prediction

- **한 줄 요약**: 동결 GPT-2와 시계열 패치 어텐션·프롬프트 프리픽스를 결합한 mmWave 빔 예측 프로토타입
- **수행 시기 / 형태**: `2025.10 – 2026.01` · 한양대학교 ERICA ICI Lab 학부연구생 개인 프로토타입 구현
- **핵심 스택**: `PyTorch` · `Transformers`

## 연계 논문 및 학술 성과
- **IEEE Transactions on Artificial Intelligence 서베이 공저** (`2026.08` 재투고 심사 중 · 프리프린트 [arXiv:2611.19876](https://arxiv.org/abs/2611.19876) · **7인 중 제4저자**)
  - **논문명**: *Large Language Model-based Optimization for Wireless Communication: A Survey*
  - **담당 및 비교 경계**: 무선통신 LLM 최적화 분류 체계 중 mmWave 빔 예측 절(`Section III.E`) 집필, 공동 사례 연구(`Figure 7`: 동결 백본 기반 `BP-LLM 949.67MB · 4.73ms` vs `Cascaded LSTM 24.73MB · 1.74ms` 추론 자원 비교 — 서베이 원고의 별도 공동 시뮬레이션 수치로 본 저장소 MPS 노트북 프로토타입과 구분) 및 참고문헌 `114건` 검증 참여

## 핵심 기능
- **3채널 시계열 패치 재프로그래밍(`notebooks/`)**: DeepMIMO 과거 `40시점` 3채널(초기 전처리 전력 스냅샷 `argmax` 추출 채널 및 출발 방위각·고각)을 길이 `5` 패치 `8개`(`128차원`)로 분할하고 패치 어텐션·GPT-2 어휘 프로토타입(`256개`) 어텐션으로 `768차원` 표현 정렬
- **동결 GPT-2 + Prompt-as-Prefix 경량 결합**: GPT-2 Small(`~124.4M`) 본체 가중치를 전면 동결(`requires_grad=False`)하고 도메인 통계 텍스트 프리픽스를 결합해 **학습 가능 파라미터를 `339,338개`(약 `0.27%`)**로 제한, 미래 `10시점` 시퀀스 출력

## 핵심 트러블슈팅 및 검증
- **시나리오 유효 경로 편차 처리 및 시계열-LLM 결합 수치 안정화**
  - **원인**: 시나리오별 유효 경로 길이 편차·빈 배열 및 시계열-동결 GPT-2 결합 초기 영분산·수치 발산 위험 존재
  - **해결**: 패치 길이 나누어떨어짐 검사·결측 윈도 스킵, 입력·손실 `NaN`/`Inf` 가드, `1e-8` 표준편차 정규화, 선형 Warmup + Cosine 스케줄 및 Gradient Clipping(`1.0`) 적용
  - **검증 및 설계 경계**: 전체 적재 `84,019개` 윈도 중 Apple MPS `20,000개` 단일 학습 서브셋 `10에폭` 완주 로그(`2,052초`) 및 6개 학습 모듈 파라미터 합계(`339,338개`) 산술 일치 확인(독립 홀드아웃 검증셋 미분리, 초기 `argmax`의 경로 축 참조 한계, 저장 로그 `20,000`과 셀 설정값 `data_subset_size=100000` 차이를 구분한 아키텍처 결합 검증 프로토타입으로 예측 정확도 성과 주장 배제)

## 빠른 실행
```bash
pip install torch numpy scipy pyyaml transformers
jupyter notebook notebooks/gpt2_beam_reprogramming_experiment.ipynb
```

## 디렉터리 구조
```text
├── notebooks/   # 339,338(0.27%) 학습 파라미터 동결 GPT-2 결합 구현 및 MPS 10에폭 실행 로그 노트북
└── scaffold/    # 후속 독립 홀드아웃 재현 확장을 위한 모듈 분리 인터페이스 스켈레톤(핵심 학습 메서드 NotImplementedError 상태)
```
