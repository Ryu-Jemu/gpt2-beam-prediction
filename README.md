# gpt2-beam-prediction

- **한 줄 요약**: 동결 GPT-2와 시계열 패치 어텐션·프롬프트 프리픽스를 결합한 mmWave 빔 예측 프로토타입
- **수행 시기 / 형태**: `2025.10 – 2026.01` · 한양대학교 ERICA ICI Lab 학부연구생 개인 프로토타입 구현
- **핵심 스택**: `PyTorch` · `Transformers`

## 모델 구조 및 실험 실행 결과

| 시계열 패치 재프로그래밍 · 동결 GPT-2 결합 구조 | MPS 10에폭 수렴 로그 & IEEE TAI 추론 자원 비교 |
| :---: | :---: |
| <img src="docs/images/beam-reprogramming-arch.png" width="380" alt="동결 GPT-2 기반 mmWave 빔 예측 아키텍처" /> | <img src="docs/images/gpt2-mps-results.svg" width="440" alt="MPS 10에폭 손실 수렴 로그 및 서베이 추론 자원 비교" /> |

## 내 역할 및 수행 작업
- **역할**: ICI Lab 학부연구생으로서 동결 GPT-2 기반 시계열 재프로그래밍 프로토타입 단독 구현 및 IEEE TAI 서베이 논문 공저(7인 중 제4저자) 집필 참여
- **수행 작업**
  - **DeepMIMO 시계열 패치 전처리 및 어휘 프로토타입 정렬(`notebooks/`)**: 과거 `40시점` 3채널(초기 전처리 전력 스냅샷 `argmax` 추출 채널 및 출발 방위각·고각)을 길이 `5` 패치 `8개`(`128차원`)로 분할하고 GPT-2 어휘 프로토타입(`256개`) 어텐션으로 `768차원` 정렬 구현
  - **동결 GPT-2 + Prompt-as-Prefix 경량 학습 루프 구축**: GPT-2 Small(`~124.4M`) 본체 가중치 전면 동결(`requires_grad=False`) 조건에서 학습 대상 6개 모듈(`339,338개`, 약 `0.27%`)만으로 미래 `10시점`을 회귀 출력하는 학습 파이프라인 구현
  - **IEEE TAI 서베이 `Section III.E` 집필 및 참고문헌 검증**: mmWave 빔 예측 LLM 활용 분류 절 작성, 추론 자원 비교 분석 참여 및 참고문헌 `114건` 전수 검증 수행

## 연계 논문 및 학술 성과
- **IEEE Transactions on Artificial Intelligence 서베이 공저** (`2026.08` 재투고 심사 중 · 프리프린트 [arXiv:2611.19876](https://arxiv.org/abs/2611.19876) · **7인 중 제4저자**)
  - **논문명**: *Large Language Model-based Optimization for Wireless Communication: A Survey*
  - **핵심 분석**: `Section III.E` mmWave 빔 예측 집필 및 공동 사례 연구(`Figure 7`: 동결 백본 기반 `BP-LLM 949.67MB · 4.73ms` vs `Cascaded LSTM 24.73MB · 1.74ms` 추론 메모리·지연 트레이드오프 규명 — 서베이 별도 공동 시뮬레이션 수치로 본 저장소 MPS 프로토타입 노트북과 구분)

## 핵심 기능
- **0.27% 경량 어댑터·프로토타입 재프로그래밍**: 거대 언어모델 본체 미세조정 없이 패치 임베딩·프로토타입 투영·선형 출력 헤드(`339,338개`)만 학습
- **도메인 통계 텍스트 프리픽스 결합**: 배치 평균 통계·도메인 지시문을 토큰 임베딩으로 변환해 시계열 패치 임베딩 앞에 프리픽스로 연결

## 문제 해결 과정 및 성과
- **시나리오별 유효 경로 편차 처리 및 시계열-LLM 결합 학습 안정화 가드 구성**
  - **문제 및 원인**: 무선 시나리오별 유효 경로 길이 편차·빈 배열이 존재하고, 연속 시계열과 동결 언어모델 결합 초기 영분산·그래디언트 폭주로 `NaN` 손실 발산 위험 발생
  - **해결 과정**: 패치 길이 나누어떨어짐 검사·결측 윈도 스킵, 입력·손실 `NaN`/`Inf` 가드, `1e-8` 표준편차 정규화, 선형 Warmup + Cosine 스케줄 및 Gradient Clipping(`1.0`) 적용
  - **검증 및 성과**: 전체 적재 `84,019개` 윈도 중 Apple MPS `20,000개` 단일 학습 서브셋 `10에폭` 완주(`2,052초`, 평균 손실 `2.0826 → 0.0009`) 및 6개 학습 모듈 파라미터 산술 합계(`339,338개`) 일치 검증
  - **설계 경계**: 독립 홀드아웃 검증셋 미분리, 초기 `argmax` 경로 축 참조 한계, 저장 로그(`20,000`)와 셀 설정(`data_subset_size=100000`) 차이를 구분한 아키텍처 결합 검증 프로토타입으로 예측 정확도 우위 주장 배제 및 학습 파라미터 감축과 동결 백본 추론 상주 메모리 비용의 비대칭성 규명

## 빠른 실행
```bash
pip install torch numpy scipy pyyaml transformers
jupyter notebook notebooks/gpt2_beam_reprogramming_experiment.ipynb
```

## 디렉터리 구조
```text
├── notebooks/     # 339,338(0.27%) 학습 파라미터 동결 GPT-2 결합 구현 및 MPS 10에폭 실행 노트북
├── docs/images/   # 재프로그래밍 구조 도식 및 MPS 손실 수렴·추론 메모리 비교 차트
└── scaffold/      # 후속 홀드아웃 재현 확장용 모듈 분리 인터페이스 스켈레톤(핵심 학습 메서드 NotImplementedError 상태)
```
