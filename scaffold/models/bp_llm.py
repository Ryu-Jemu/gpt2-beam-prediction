"""
models/bp_llm.py
================
BP-LLM: Beam Prediction based on Large Language Models

메인 모델 클래스
논문의 전체 아키텍처 구현:
1. Input Preprocessing (정규화)
2. Patch Embedding
3. Cross-Variable Attention
4. Patch Reprogramming
5. Prompt-as-Prefix
6. LLM Backbone (GPT-2)
7. Output Projection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .patch_embed import RevIN, PatchEmbedding, CrossVariableAttention
from .reprogramming import PatchReprogramming
from .pap import PromptAsPrefix


class BPLLM(nn.Module):
    """
    BP-LLM: LLM 기반 빔 예측 모델
    
    Architecture:
    Input (B, C, U) 
        -> RevIN 정규화
        -> Patch Embedding (B, P, C, dm)
        -> Cross-Variable Attention (B, P, 1, dm)
        -> Patch Reprogramming (B, P, D)
        -> Prompt-as-Prefix (B, L_prompt + P, D)
        -> Frozen LLM Backbone (B, L_prompt + P, D)
        -> Output Projection (B, H)
    """
    
    def __init__(
        self,
        # 시퀀스 파라미터
        input_window: int = 40,        # U
        prediction_horizon: int = 10,  # H
        num_variables: int = 2,        # C (빔 인덱스 + AoD)
        
        # 패치 파라미터
        patch_length: int = 8,         # Lp
        patch_stride: int = 4,         # S
        
        # 모델 파라미터
        d_model: int = 64,             # dm
        num_heads: int = 4,
        dropout: float = 0.1,
        
        # LLM 파라미터
        llm_name: str = "gpt2",
        llm_hidden_dim: int = 768,     # D (GPT-2: 768)
        num_prototypes: int = 128,     # V'
        freeze_backbone: bool = True,
        
        # 출력 파라미터
        num_beams: int = 32,           # Q (코드북 크기)
        
        device: str = 'cuda'
    ):
        """
        Args:
            input_window: 입력 윈도우 크기 (U)
            prediction_horizon: 예측 지평 (H)
            num_variables: 입력 변수 수 (C)
            patch_length: 패치 길이 (Lp)
            patch_stride: 패치 스트라이드 (S)
            d_model: 특징 차원 (dm)
            num_heads: 어텐션 헤드 수
            dropout: 드롭아웃 비율
            llm_name: LLM 모델 이름
            llm_hidden_dim: LLM 히든 차원 (D)
            num_prototypes: 텍스트 프로토타입 수 (V')
            freeze_backbone: LLM 백본 동결 여부
            num_beams: 출력 빔 수 (Q)
            device: 디바이스
        """
        super().__init__()
        
        # 파라미터 저장
        self.U = input_window
        self.H = prediction_horizon
        self.C = num_variables
        self.Lp = patch_length
        self.S = patch_stride
        self.dm = d_model
        self.D = llm_hidden_dim
        self.Q = num_beams
        self.device = device
        
        # 패치 수 계산
        self.P = (self.U - self.Lp) // self.S + 2
        
        # 1. RevIN (정규화)
        self.revin = RevIN(num_features=num_variables)
        
        # 2. Patch Embedding
        self.patch_embed = PatchEmbedding(
            input_window=input_window,
            patch_length=patch_length,
            patch_stride=patch_stride,
            num_variables=num_variables,
            d_model=d_model
        )
        
        # 3. Cross-Variable Attention
        self.cross_attn = CrossVariableAttention(
            num_patches=self.P,
            num_variables=num_variables,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 4. Patch Reprogramming
        self.reprogramming = PatchReprogramming(
            d_model=d_model,
            llm_hidden_dim=llm_hidden_dim,
            num_prototypes=num_prototypes,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 5. LLM Backbone (나중에 초기화)
        self.llm = None
        self.tokenizer = None
        self.llm_name = llm_name
        self.freeze_backbone = freeze_backbone
        
        # 6. Prompt-as-Prefix (LLM 초기화 후 설정)
        self.pap = None
        
        # 7. Output Projection
        self.output_proj = nn.Sequential(
            nn.Flatten(start_dim=1),  # (B, P * D)
            nn.Linear(self.P * llm_hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, prediction_horizon)  # (B, H)
        )
        
    def load_llm(self):
        """
        LLM 백본 로드 및 초기화
        """
        # TODO: 구현
        # 1. transformers에서 GPT-2 로드
        # 2. 백본 동결 (freeze_backbone=True일 때)
        # 3. Prompt-as-Prefix 초기화
        raise NotImplementedError("load_llm 구현 필요")
    
    def forward(
        self,
        x: torch.Tensor,  # (B, C, U) 입력 [정규화된 빔 인덱스; AoD]
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        순전파
        
        Args:
            x: (B, C, U) 입력 텐서
                - x[:, 0, :]: 정규화된 빔 인덱스 (q_a = q_s / Q)
                - x[:, 1, :]: AoD 값
            return_attention: 어텐션 가중치 반환 여부
            
        Returns:
            out: (B, H) 예측된 정규화 빔 인덱스
        """
        # TODO: 구현
        # 1. RevIN 정규화
        # 2. Patch Embedding
        # 3. Cross-Variable Attention
        # 4. Patch Reprogramming
        # 5. Prompt-as-Prefix (LLM 입력 준비)
        # 6. LLM Forward (프롬프트 부분 제거)
        # 7. Output Projection
        # 8. RevIN 역정규화 (필요시)
        raise NotImplementedError("BPLLM forward 구현 필요")
    
    def predict_beam_indices(
        self,
        x: torch.Tensor,  # (B, C, U)
        num_beams: int = None
    ) -> torch.Tensor:
        """
        빔 인덱스 예측 (후처리 포함)
        
        Args:
            x: (B, C, U) 입력 텐서
            num_beams: 코드북 크기 (기본: self.Q)
            
        Returns:
            beam_indices: (B, H) 정수 빔 인덱스
        """
        # TODO: 구현
        # 1. forward로 정규화된 예측값 획득
        # 2. 역정규화: q_s = q_a * Q
        # 3. 반올림 및 클리핑: round(), clamp(0, Q-1)
        raise NotImplementedError("predict_beam_indices 구현 필요")
    
    def get_num_trainable_params(self) -> int:
        """학습 가능 파라미터 수 반환"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_num_total_params(self) -> int:
        """전체 파라미터 수 반환"""
        return sum(p.numel() for p in self.parameters())


class BPLLMSimple(nn.Module):
    """
    간소화된 BP-LLM (Version 1용)
    
    LLM 없이 기본 구조만 테스트:
    - Patch Embedding
    - Cross-Variable Attention
    - 간단한 MLP 출력
    """
    
    def __init__(
        self,
        input_window: int = 40,
        prediction_horizon: int = 10,
        num_variables: int = 2,
        patch_length: int = 8,
        patch_stride: int = 4,
        d_model: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.U = input_window
        self.H = prediction_horizon
        self.P = (input_window - patch_length) // patch_stride + 2
        
        # RevIN
        self.revin = RevIN(num_features=num_variables)
        
        # Patch Embedding
        self.patch_embed = PatchEmbedding(
            input_window=input_window,
            patch_length=patch_length,
            patch_stride=patch_stride,
            num_variables=num_variables,
            d_model=d_model
        )
        
        # Cross-Variable Attention
        self.cross_attn = CrossVariableAttention(
            num_patches=self.P,
            num_variables=num_variables,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # 간단한 출력 레이어
        self.output = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.P * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, prediction_horizon)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, U) 입력
            
        Returns:
            out: (B, H) 예측
        """
        # TODO: 구현
        raise NotImplementedError("BPLLMSimple forward 구현 필요")


# ============================================================
# 모델 생성 팩토리 함수
# ============================================================
def create_model(config: Dict, version: int = 1) -> nn.Module:
    """
    설정에 따라 모델 생성
    
    Args:
        config: 설정 딕셔너리
        version: 1 (Simple) 또는 2 (Full)
        
    Returns:
        model: BP-LLM 모델
    """
    # TODO: 구현
    raise NotImplementedError("create_model 구현 필요")


# ============================================================
# 테스트 코드
# ============================================================
if __name__ == "__main__":
    print("BP-LLM 모델 테스트")
    
    # 하이퍼파라미터
    B = 4
    C = 2
    U = 40
    H = 10
    
    # 더미 입력
    x = torch.randn(B, C, U)
    print(f"입력 shape: {x.shape}")
    
    # TODO: 모델 테스트
    pass
