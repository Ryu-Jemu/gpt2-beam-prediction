"""
models/reprogramming.py
=======================
Patch Reprogramming 모듈

역할:
LLM의 사전 훈련된 어휘를 활용하여 시계열 패치를
자연어 표현으로 재프로그래밍

Z_k = Attention(Q_k, K_k, V_k)
- Q: B (집약된 특징)
- K, V: E' (텍스트 프로토타입)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class PatchReprogramming(nn.Module):
    """
    패치 재프로그래밍 모듈
    
    시계열 패치를 LLM이 이해할 수 있는 표현으로 변환:
    1. 텍스트 프로토타입 E' 선택 (사전 훈련된 어휘에서)
    2. Multi-head Cross-Attention으로 재프로그래밍
    3. LLM 히든 차원으로 투영
    """
    
    def __init__(
        self,
        d_model: int = 64,           # dm: 입력 특징 차원
        llm_hidden_dim: int = 768,   # D: LLM 히든 차원 (GPT-2: 768)
        num_prototypes: int = 128,   # V': 텍스트 프로토타입 수
        num_heads: int = 8,          # K: 어텐션 헤드 수
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: 입력 특징 차원 (dm)
            llm_hidden_dim: LLM 히든 차원 (D)
            num_prototypes: 텍스트 프로토타입 수 (V')
            num_heads: 어텐션 헤드 수
            dropout: 드롭아웃 비율
        """
        super().__init__()
        self.dm = d_model
        self.D = llm_hidden_dim
        self.V_prime = num_prototypes
        self.num_heads = num_heads
        
        # 헤드당 차원
        self.d_head = d_model // num_heads
        
        # 텍스트 프로토타입 (학습 가능)
        # 실제로는 LLM 어휘에서 선택하지만, 여기서는 학습 가능한 파라미터로 초기화
        self.text_prototypes = nn.Parameter(torch.randn(num_prototypes, llm_hidden_dim))
        nn.init.xavier_uniform_(self.text_prototypes)
        
        # Query 투영 (시계열 -> 쿼리)
        self.W_Q = nn.Linear(d_model, d_model)
        
        # Key, Value 투영 (텍스트 프로토타입 -> 키/값)
        self.W_K = nn.Linear(llm_hidden_dim, d_model)
        self.W_V = nn.Linear(llm_hidden_dim, d_model)
        
        # 출력 투영 (dm -> D)
        self.output_proj = nn.Linear(d_model, llm_hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Layer Norm
        self.norm = nn.LayerNorm(llm_hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, P, 1, dm) 집약된 특징
            
        Returns:
            out: (B, P, D) 재프로그래밍된 패치 임베딩
        """
        # TODO: 구현
        # 1. x를 (B, P, dm)으로 squeeze
        # 2. Query 계산: Q = x @ W_Q
        # 3. Key/Value 계산: K = E' @ W_K, V = E' @ W_V
        # 4. Multi-head Attention: Z = softmax(Q @ K^T / sqrt(d)) @ V
        # 5. 출력 투영: O = Z @ W_O
        # 6. Layer Norm 적용
        raise NotImplementedError("PatchReprogramming forward 구현 필요")
    
    def initialize_from_llm_vocab(self, llm_embeddings: torch.Tensor, prototype_indices: list):
        """
        LLM 어휘에서 텍스트 프로토타입 초기화
        
        Args:
            llm_embeddings: (V, D) LLM 어휘 임베딩
            prototype_indices: 선택할 프로토타입 인덱스 리스트
        """
        # TODO: 구현
        # 특정 단어들의 임베딩을 프로토타입으로 사용
        # 예: "up", "down", "stable", "increase", "decrease" 등
        raise NotImplementedError("initialize_from_llm_vocab 구현 필요")


class TextPrototypeSelector:
    """
    텍스트 프로토타입 선택 유틸리티
    
    LLM 어휘에서 빔 예측에 유용한 프로토타입 선택:
    - 트렌드 관련: "up", "down", "stable", "increase", "decrease"
    - 수치 관련: "high", "low", "medium", "peak", "valley"
    - 변화 관련: "change", "shift", "transition", "constant"
    """
    
    # 빔 예측에 유용한 프로토타입 단어 목록
    PROTOTYPE_WORDS = [
        # 트렌드
        "up", "down", "rise", "fall", "increase", "decrease",
        "growing", "declining", "stable", "steady",
        # 수치
        "high", "low", "medium", "peak", "valley",
        "maximum", "minimum", "average", "normal",
        # 변화
        "change", "shift", "transition", "constant",
        "moving", "static", "dynamic", "fixed",
        # 방향
        "left", "right", "north", "south", "east", "west",
        # 크기
        "large", "small", "big", "tiny", "huge",
        # 속도
        "fast", "slow", "rapid", "gradual",
    ]
    
    @staticmethod
    def get_prototype_indices(tokenizer, num_prototypes: int = 128) -> list:
        """
        토크나이저에서 프로토타입 단어의 인덱스 추출
        
        Args:
            tokenizer: LLM 토크나이저
            num_prototypes: 필요한 프로토타입 수
            
        Returns:
            indices: 프로토타입 토큰 인덱스 리스트
        """
        # TODO: 구현
        raise NotImplementedError("get_prototype_indices 구현 필요")


# ============================================================
# 테스트 코드
# ============================================================
if __name__ == "__main__":
    print("Patch Reprogramming 모듈 테스트")
    
    # 하이퍼파라미터
    B, P = 4, 10      # 배치, 패치 수
    dm = 64           # 입력 차원
    D = 768           # LLM 히든 차원
    
    # 더미 입력
    x = torch.randn(B, P, 1, dm)
    print(f"입력 shape: {x.shape}")
    
    # TODO: 테스트
    pass
