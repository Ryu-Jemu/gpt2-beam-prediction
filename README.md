# gpt2-beam-prediction

> 동결 GPT-2와 시계열 패치 어텐션·프롬프트 프리픽스를 결합한 mmWave 빔 예측 연구

- **수행 시기 / 형태**: `2025.10 – 2026.01` · 한양대학교 ERICA ICI Lab 학부연구생 개인 프로토타입 구현
- **핵심 스택**: `PyTorch` · `Transformers`

## 연계 논문 및 학술 성과
- **IEEE Transactions on Artificial Intelligence 서베이 공저** (`2026.08` 재투고 심사 중 · 프리프린트 [arXiv:2611.19876](https://arxiv.org/abs/2611.19876) · **7인 중 제4저자**)
  - **논문명**: *Large Language Model-based Optimization for Wireless Communication: A Survey*
  - **담당 및 내용**: 무선통신 LLM 최적화 분류 체계 중 mmWave 빔 예측 절(`Section III.E`) 집필, 공동 사례 연구(`Figure 7`: 동결 백본 기반 `BP-LLM 949.67MB` vs `Cascaded LSTM 24.73MB` 추론 GPU 메모리·지연 트레이드오프 비교) 분석 및 참고문헌 114건 전수 검증 참여

## 핵심 기능
- **3채널 시계열 패치 재프로그래밍(`notebooks/`)**: DeepMIMO 과거 40시점(빔 인덱스·출발 방위각·고각)을 길이 5 패치 8개(128차원)로 분할하고 패치 어텐션 및 GPT-2 어휘 프로토타입(256개) 어텐션으로 768차원 표현 정렬
- **동결 GPT-2 + Prompt-as-Prefix 경량 학습**: GPT-2 Small(`~124.4M`) 본체 가중치를 전면 동결(`requires_grad=False`)하고 도메인 통계 텍스트 프리픽스를 결합해 **학습 대상 파라미터를 `339,338개`(전체의 약 `0.27%`)**로 제한, 미래 10시점 빔 시퀀스 예측
- **모듈형 재현 아키텍처 설계 골격(`scaffold/`)**: 후속 독립 홀드아웃 본실험 확장을 위해 데이터로더·SV 채널·RevIN·재프로그래밍 계층을 분리한 인터페이스 스켈레톤(핵심 학습 메서드는 `NotImplementedError`로 범위 분리)

## 핵심 트러블슈팅 및 검증
- **시계열-언어모델 결합 수치 안정화 및 파라미터 산술 검증**
  - **해결**: 입력·손실 `NaN`/`Inf` 가드, `1e-8` 정규화, 선형 Warmup + Cosine 스케줄 및 Gradient Clipping(`1.0`)을 적용해 Apple MPS 20,000 윈도 서브셋 10에폭 수렴을 확인하고 6개 학습 모듈 파라미터 합계(`339,338개`)와 실행 로그 일치 검증
- **학습 파라미터 축소와 추론 피크 메모리 비용 분리 규명**
  - **검증**: 학습 대상 파라미터를 `0.27%`로 줄이더라도 추론 시에는 동결 GPT-2 백본 전체가 메모리에 상주해야 하는 자원 비용 한계를 구분해 서베이 논문 `Section III.E` 및 경량 모델 대비 배포 트레이드오프 논거 도출

## 빠른 실행
```bash
pip install torch numpy scipy pyyaml transformers
jupyter notebook notebooks/gpt2_beam_reprogramming_experiment.ipynb
```

## 디렉터리 구조
```text
├── notebooks/   # 339,338 학습 파라미터 동결 GPT-2 결합 구현 및 MPS 10에폭 실행 로그 노트북
└── scaffold/    # 후속 홀드아웃 실험용 모듈 분리 인터페이스 스켈레톤 (configs · data · models)
```
