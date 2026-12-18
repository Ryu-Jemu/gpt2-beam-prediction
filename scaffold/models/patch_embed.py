"""
models/patch_embed.py
=====================
Patch Embedding 및 Cross-Variable Attention 모듈

역할:
1. RevIN (Reversible Instance Normalization)
2. Patch Embedding: 시계열을 패치로 분할 및 임베딩
3. Cross-Variable Attention: 변수 간 정보 집약
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class RevIN(nn.Module):
    """
    Reversible Instance Normalization
    
    시계열 데이터의 분포 변화에 강건한 정규화
    - 정규화: x_norm = (x - mean) / std
    - 역정규화: x = x_norm * std + mean
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        """
        Args:
            num_features: 채널(변수) 수 (C)
            eps: 수치 안정성을 위한 작은 값
            affine: 학습 가능한 affine 파라미터 사용 여부
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
            
    def forward(self, x: torch.Tensor, mode: str = 'norm') -> torch.Tensor:
        """
        Args:
            x: (B, C, T) 입력 텐서
            mode: 'norm' (정규화) 또는 'denorm' (역정규화)
            
        Returns:
            출력 텐서 (B, C, T)
        """
        # TODO: 구현
        # 1. mode == 'norm':
        #    - mean = x.mean(dim=-1, keepdim=True)
        #    - std = x.std(dim=-1, keepdim=True)
        #    - x_norm = (x - mean) / (std + eps)
        #    - affine 적용 (선택)
        #    - mean, std 저장 (역정규화용)
        # 2. mode == 'denorm':
        #    - 저장된 mean, std로 역정규화
        raise NotImplementedError("RevIN forward 구현 필요")


class PatchEmbedding(nn.Module):
    """
    패치 임베딩 모듈
    
    시계열을 패치로 분할하고 임베딩:
    1. 패치 분할: (B, C, U) -> (B, P, C, Lp)
    2. 선형 임베딩: (B, P, C, Lp) -> (B, P, C, dm)
    
    패치 수: P = floor((U - Lp) / S) + 2
    """
    
    def __init__(
        self,
        input_window: int = 40,      # U
        patch_length: int = 8,        # Lp
        patch_stride: int = 4,        # S
        num_variables: int = 2,       # C (빔 인덱스 + AoD)
        d_model: int = 64             # dm
    ):
        """
        Args:
            input_window: 입력 시퀀스 길이 (U)
            patch_length: 패치 길이 (Lp)
            patch_stride: 패치 스트라이드 (S)
            num_variables: 변수 수 (C)
            d_model: 임베딩 차원 (dm)
        """
        super().__init__()
        self.U = input_window
        self.Lp = patch_length
        self.S = patch_stride
        self.C = num_variables
        self.dm = d_model
        
        # 패치 수 계산
        self.P = (self.U - self.Lp) // self.S + 2
        
        # 패치 임베딩 레이어
        self.patch_embed = nn.Linear(self.Lp, self.dm)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, U) 입력 텐서
            
        Returns:
            x_embed: (B, P, C, dm) 패치 임베딩
        """
        # TODO: 구현
        # 1. 패딩 (필요시)
        # 2. unfold로 패치 분할: (B, C, U) -> (B, C, P, Lp)
        # 3. 차원 재배열: (B, C, P, Lp) -> (B, P, C, Lp)
        # 4. 선형 임베딩: (B, P, C, Lp) -> (B, P, C, dm)
        raise NotImplementedError("PatchEmbedding forward 구현 필요")


class CrossVariableAttention(nn.Module):
    """
    Cross-Variable Attention
    
    여러 변수의 정보를 학습 가능한 쿼리로 집약:
    B = Attention(R, X̃_P, X̃_P)
    
    - R: (P, 1, dm) 학습 가능한 쿼리 행렬
    - X̃_P: (B, P, C, dm) 패치 임베딩
    - B: (B, P, 1, dm) 집약된 특징
    """
    
    def __init__(
        self,
        num_patches: int,        # P
        num_variables: int,      # C
        d_model: int,            # dm
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        """
        Args:
            num_patches: 패치 수 (P)
            num_variables: 변수 수 (C)
            d_model: 특징 차원 (dm)
            num_heads: 어텐션 헤드 수
            dropout: 드롭아웃 비율
        """
        super().__init__()
        self.P = num_patches
        self.C = num_variables
        self.dm = d_model
        self.num_heads = num_heads
        
        # 학습 가능한 쿼리 행렬 R
        self.R = nn.Parameter(torch.randn(num_patches, 1, d_model))
        nn.init.xavier_uniform_(self.R)
        
        # Multi-head Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer Norm
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, P, C, dm) 패치 임베딩
            
        Returns:
            out: (B, P, 1, dm) 집약된 특징
        """
        # TODO: 구현
        # 1. 각 패치에 대해 Cross-Variable Attention 수행
        # 2. R을 쿼리로, x를 키/값으로 사용
        # 3. 결과를 (B, P, 1, dm)으로 반환
        raise NotImplementedError("CrossVariableAttention forward 구현 필요")


# ============================================================
# 테스트 코드
# ============================================================
if __name__ == "__main__":
    print("Patch Embedding 모듈 테스트")
    
    # 하이퍼파라미터
    B, C, U = 4, 2, 40  # 배치, 변수, 입력 길이
    Lp, S = 8, 4        # 패치 길이, 스트라이드
    dm = 64             # 모델 차원
    
    # 더미 입력
    x = torch.randn(B, C, U)
    print(f"입력 shape: {x.shape}")
    
    # TODO: 각 모듈 테스트
    pass
