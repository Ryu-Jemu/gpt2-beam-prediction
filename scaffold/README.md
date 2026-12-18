# Beam Prediction Based on Large Language Models (BP-LLM)

LLM 기반 mmWave 빔 예측 연구 프로젝트

## 📋 프로젝트 개요

이 프로젝트는 IEEE Wireless Communications Letters 논문 "Beam Prediction Based on Large Language Models" (Sheng et al., 2025)을 PyTorch로 구현한 것입니다.

### 핵심 아이디어
- mmWave 빔 예측 문제를 **시계열 예측 문제**로 정의
- 과거 최적 빔 인덱스와 AoD를 입력으로 사용
- **LLM(GPT-2)**의 사전 학습된 지식을 활용하여 미래 빔 예측
- **Prompt-as-Prefix (PaP)** 기법으로 LLM의 무선 데이터 이해력 향상

---

## 🗂 디렉토리 구조

```
beam_prediction_llm/
│
├── configs/
│   └── config.yaml          # 설정 파일 (Version 1/2)
│
├── data/
│   ├── __init__.py
│   ├── dataloader.py        # 데이터 로더 (DeepMIMO 처리)
│   └── deepmimo/            # DeepMIMO 데이터 (별도 배치)
│
├── models/
│   ├── __init__.py
│   ├── bp_llm.py            # 메인 모델 (BPLLM, BPLLMSimple)
│   ├── patch_embed.py       # RevIN, Patch Embedding, Cross-Attention
│   ├── reprogramming.py     # Patch Reprogramming
│   └── pap.py               # Prompt-as-Prefix
│
├── utils/
│   ├── __init__.py
│   ├── channel.py           # SV 채널 모델, DFT 코드북
│   └── metrics.py           # 평가 메트릭
│
├── scripts/
│   ├── __init__.py
│   ├── train.py             # 학습 스크립트
│   └── evaluate.py          # 평가 스크립트
│
├── checkpoints/             # 모델 체크포인트 (자동 생성)
├── logs/                    # 학습 로그 (자동 생성)
└── README.md
```

---

## 📊 데이터 설명

### DeepMIMO o1_28 데이터셋

제공된 데이터는 DeepMIMO의 o1_28 시나리오 일부입니다.

**파일 형식**: `aoa_az_t{time}_tx{transmitter}_r{receiver}.mat`

| 필드 | 설명 | Shape |
|------|------|-------|
| `aoa_az` | AoD azimuth 각도 (degrees) | (num_users, num_paths) |

**현재 데이터**:
- `t003`, `t004`: 2개 시간 인덱스
- `r000` ~ `r019`: 20개 수신기
- 주요 데이터: `r000` (~500K 사용자), `r001` (~200K), `r002` (~488K)

### 데이터 처리 파이프라인

```
DeepMIMO AoD 데이터
    ↓
SV 채널 모델로 채널 벡터 생성
    ↓
DFT 코드북으로 최적 빔 계산
    ↓
시계열 데이터셋 구성 (슬라이딩 윈도우)
    ↓
학습/검증/테스트 분할
```

---

## 🏗 모델 아키텍처

### BP-LLM 전체 구조

```
Input (B, C, U)                    # C=2: [정규화 빔 인덱스, AoD]
    ↓
RevIN (정규화)
    ↓
Patch Embedding (B, P, C, dm)      # P개 패치
    ↓
Cross-Variable Attention (B, P, 1, dm)
    ↓
Patch Reprogramming (B, P, D)      # LLM 차원으로 변환
    ↓
Prompt-as-Prefix                   # [프롬프트; 패치] 결합
    ↓
Frozen LLM (GPT-2)
    ↓
Output Projection (B, H)           # H개 미래 빔 예측
```

### 핵심 컴포넌트

| 컴포넌트 | 파일 | 역할 |
|----------|------|------|
| RevIN | `patch_embed.py` | 분포 변화에 강건한 정규화 |
| Patch Embedding | `patch_embed.py` | 시계열을 패치로 분할 및 임베딩 |
| Cross-Variable Attention | `patch_embed.py` | 빔 인덱스와 AoD 정보 집약 |
| Patch Reprogramming | `reprogramming.py` | 텍스트 프로토타입으로 재프로그래밍 |
| Prompt-as-Prefix | `pap.py` | 도메인 지식, 지시, 통계 프롬프트 |

---

## ⚙️ 설정 파일

### Version 1 (빠른 테스트용)
- 데이터: 10,000개 사용자
- 에폭: 10
- 배치 크기: 32
- d_model: 64

### Version 2 (전체 학습용)
- 데이터: 전체 (~500K)
- 에폭: 50
- 배치 크기: 64
- d_model: 128

설정 파일: `configs/config.yaml`

---

## 🔧 구현 현황

### ✅ 완료 (뼈대)
- [x] 프로젝트 구조 설계
- [x] 설정 파일 (`config.yaml`)
- [x] 데이터 로더 뼈대 (`dataloader.py`)
- [x] 채널 모델 뼈대 (`channel.py`)
- [x] 모델 아키텍처 뼈대 (`bp_llm.py`, `patch_embed.py`, `reprogramming.py`, `pap.py`)
- [x] 학습/평가 스크립트 뼈대 (`train.py`, `evaluate.py`)
- [x] 메트릭 유틸리티 뼈대 (`metrics.py`)

### 🔲 TODO (구현 필요)
- [ ] `dataloader.py`: DeepMIMO 데이터 로드, 시계열 데이터셋 생성
- [ ] `channel.py`: Steering Vector, 채널 벡터 생성, DFT 코드북
- [ ] `patch_embed.py`: RevIN, Patch Embedding, Cross-Attention
- [ ] `reprogramming.py`: 텍스트 프로토타입 선택, Multi-head Attention
- [ ] `pap.py`: 통계 계산, 프롬프트 임베딩 생성
- [ ] `bp_llm.py`: LLM 로드, Forward Pass, 빔 예측
- [ ] `train.py`: 학습 루프, 스케줄러, 체크포인트
- [ ] `evaluate.py`: 평가 메트릭, 시각화, Ablation Study

---

## 📈 핵심 수식

### 채널 모델 (Saleh-Valenzuela)
$$\mathbf{h}_n = \sum_{l=1}^{L} \frac{1}{\sqrt{\rho_n}} \alpha_{n,l} \mathbf{a}^*(\phi_{n,l})$$

### 안테나 응답 벡터
$$\mathbf{a}(\phi) = [1, e^{j2\pi\frac{d}{\lambda}\sin\phi}, ..., e^{j2\pi\frac{(M-1)d}{\lambda}\sin\phi}]^T$$

### DFT 빔
$$\mathbf{f}^{(q)} = \frac{1}{\sqrt{M}}[1, e^{j2\pi q/Q}, ..., e^{j2\pi(M-1)q/Q}]^T$$

### 최적 빔
$$q_n^* = \arg\max_q |\mathbf{h}_n^T \mathbf{f}^{(q)}|^2$$

### 손실 함수
$$\mathcal{L} = \frac{1}{H} \sum_{n=1}^{H} \|\hat{Y}_n - Y_n\|_2^2$$

---

## 🚀 사용법 (구현 완료 후)

### 1. 환경 설정
```bash
pip install torch numpy scipy pyyaml transformers tensorboard matplotlib
```

### 2. 데이터 준비
```bash
# DeepMIMO 데이터를 data/deepmimo/에 배치
cp /path/to/deepmimo/*.mat data/deepmimo/
```

### 3. 학습 실행
```bash
# Version 1 (빠른 테스트)
python scripts/train.py --config configs/config.yaml --version 1

# Version 2 (전체 학습)
python scripts/train.py --config configs/config.yaml --version 2
```

### 4. 평가 실행
```bash
python scripts/evaluate.py --checkpoint checkpoints/v1/best.pth --version 1
```

---

## 📝 참고 논문

```bibtex
@article{sheng2025beam,
  title={Beam Prediction Based on Large Language Models},
  author={Sheng, Yucheng and Huang, Kai and Liang, Le and Liu, Peng and Jin, Shi and Li, Geoffrey Ye},
  journal={IEEE Wireless Communications Letters},
  volume={14},
  number={5},
  pages={1406--1410},
  year={2025}
}
```

---

## 📌 핵심 파라미터

| 파라미터 | 기호 | 값 | 설명 |
|----------|------|-----|------|
| 입력 윈도우 | U | 40 | 과거 타임스텝 수 |
| 예측 지평 | H | 10 | 미래 예측 타임스텝 |
| 안테나 수 | M | 32/64/128 | BS 안테나 |
| 코드북 크기 | Q | M | DFT 빔 수 |
| 패치 길이 | Lp | 8 | 패치 크기 |
| 패치 스트라이드 | S | 4 | 슬라이딩 간격 |
| 경로 수 | L | 3 | 채널 경로 (LOS+NLOS) |
| 타임슬롯 | Ts | 16 ms | 빔 예측 주기 |

---

## ⚠️ 주의사항

1. **GPU 메모리**: GPT-2 사용 시 최소 8GB VRAM 권장
2. **데이터 크기**: 전체 데이터 사용 시 충분한 디스크 공간 필요
3. **LLM 동결**: `freeze_backbone=True`로 GPT-2 파라미터 동결 권장

---

## 📞 다음 단계

1. `TODO` 표시된 함수들 구현
2. 단위 테스트 작성
3. Version 1으로 빠른 검증
4. Version 2로 전체 학습 및 논문 결과 재현
