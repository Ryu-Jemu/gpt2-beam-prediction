# gpt2-beam-prediction

> 동결 GPT-2와 시계열 패치 어텐션·프롬프트 프리픽스를 결합한 mmWave 빔 예측 연구

- **수행 시기 / 형태**: `2025.10 – 2026.01` · 한양대학교 ERICA ICI Lab 학부연구생 개인 구현
- **핵심 스택**: `PyTorch` · `Transformers`

## 연계 논문 및 학술 성과
- **국제저널 서베이 공동 연구 (IEEE Transactions on Artificial Intelligence 심사 중 · 공저 제4저자)**
  - **논문명**: 「Large Language Model-based Optimization for Wireless Communication: A Survey」 (`2026.08` 개정 투고 · [arXiv:2611.19876](https://arxiv.org/abs/2611.19876))
  - **담당 및 핵심 내용**: 무선통신 최적화를 위한 LLM 활용 분류·분석 서베이로, 밀리미터파(mmWave) 빔 예측 절(`Section III.E`) 집필, 사례 연구(`Figure 7`) 예측 품질·추론 GPU 메모리 사용량 비교 및 참고문헌 114건 검증 참여(본 저장소는 해당 연구 주제의 선행 개인 프로토타입 구현본)

## 핵심 기능
- **3채널 시계열 패치 재프로그래밍(`notebooks/`)**: DeepMIMO 기반 과거 40시점(빔 인덱스·출발 방위각·고각)을 길이 5 패치 8개(128차원)로 분할하고, 패치 어텐션 및 GPT-2 어휘 프로토타입(256개) 어텐션으로 768차원 표현 정렬
- **동결 GPT-2 + Prompt-as-Prefix 결합**: GPT-2 본체 가중치를 전면 동결(`requires_grad=False`)하고 도메인·평균 통계 텍스트 프리픽스를 결합해 학습 가능 파라미터를 **339,338개**로 제한, 미래 10시점 예측값 출력
- **모듈형 리팩터링 설계 골격(`scaffold/`)**: 데이터로더·SV 채널·RevIN·재프로그래밍·PaP 컴포넌트 분리 아키텍처 설계본

## 핵심 트러블슈팅 및 검증
- **시계열-언어모델 결합 시 수치 발산 방어 및 파라미터 산술 검증**
  - **해결**: 입력·손실 `NaN`/`Inf` 검증, `1e-8` 안정화 정규화, 선형 Warmup + Cosine 스케줄 및 Gradient Clipping(`1.0`)을 적용하고 6개 학습 모듈 산술 합계(`339,338개`)와 실행 로그 일치를 검증(Apple MPS 20,000 윈도 서브셋 10에폭 학습 실행 확인)
- **연구 검증 경계 명시**
  - **한계 구분**: 학습 대상 파라미터 제한(`339,338개`)과 동결 백본을 포함한 전체 추론 메모리 비용을 구분하여 분석했으며, 전처리 스냅샷 축 참조 한계 및 독립 홀드아웃 검증셋 미구현 상태를 명확히 분리(`scaffold/`는 후속 재현용 인터페이스 골격)

## 빠른 실행
```bash
pip install torch numpy scipy pyyaml transformers
jupyter notebook notebooks/gpt2_beam_reprogramming_experiment.ipynb
```

## 디렉터리 구조
```text
├── notebooks/   # 339,338 학습 파라미터 동결 GPT-2 결합 구현 및 MPS 10에폭 실행 기록 노트북
└── scaffold/    # 논문 재현용 모듈 분리 설계 골격 (configs · data · models · scripts · utils)
```
