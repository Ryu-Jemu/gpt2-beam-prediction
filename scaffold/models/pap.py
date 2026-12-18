"""
models/pap.py
=============
Prompt-as-Prefix (PaP) 모듈

역할:
LLM의 이해력과 추론 능력을 향상시키기 위한 프롬프트 생성:
1. Domain Knowledge: 빔 예측 도메인 설명
2. Instruction: 예측 태스크 설명
3. Statistics: 입력 시계열의 통계 정보
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple


class PromptAsPrefix(nn.Module):
    """
    Prompt-as-Prefix 모듈
    
    세 가지 유형의 프롬프트를 생성하고 LLM 임베딩으로 변환:
    1. Domain Knowledge: 빔 예측 태스크 설명
    2. Instruction: 예측 지시사항
    3. Statistics: 입력 데이터의 통계적 특성
    """
    
    def __init__(
        self,
        llm_embedder,            # LLM 임베딩 레이어
        tokenizer,               # LLM 토크나이저
        input_window: int = 40,  # U
        prediction_horizon: int = 10,  # H
        device: str = 'cuda'
    ):
        """
        Args:
            llm_embedder: LLM의 토큰 임베딩 레이어
            tokenizer: LLM 토크나이저
            input_window: 입력 윈도우 크기
            prediction_horizon: 예측 지평
            device: 디바이스
        """
        super().__init__()
        self.embedder = llm_embedder
        self.tokenizer = tokenizer
        self.U = input_window
        self.H = prediction_horizon
        self.device = device
        
        # 도메인 지식 프롬프트 (고정)
        self.domain_prompt = self._create_domain_prompt()
        
        # 지시 프롬프트 (고정)
        self.instruction_prompt = self._create_instruction_prompt()
        
    def _create_domain_prompt(self) -> str:
        """도메인 지식 프롬프트 생성"""
        prompt = (
            "[Domain Knowledge] "
            "Beam prediction dataset is a collection of millisecond data "
            "from a multiple-input single-output system, describing the movement of "
            "beam direction over time, which typical remains constant within several time steps."
        )
        return prompt
    
    def _create_instruction_prompt(self) -> str:
        """지시 프롬프트 생성"""
        prompt = (
            f"[Instruction] Predict the next {self.H} steps "
            f"given the previous {self.U} steps information attached."
        )
        return prompt
    
    def _create_statistics_prompt(
        self,
        beam_indices: torch.Tensor,  # (B, U) 정규화된 빔 인덱스
        aod_values: torch.Tensor      # (B, U) AoD 값
    ) -> List[str]:
        """
        통계 프롬프트 생성 (배치별)
        
        Args:
            beam_indices: (B, U) 정규화된 빔 인덱스
            aod_values: (B, U) AoD 값
            
        Returns:
            prompts: 배치 크기만큼의 통계 프롬프트 리스트
        """
        # TODO: 구현
        # 1. 각 배치 샘플에 대해:
        #    - 최소/최대/평균 계산
        #    - 트렌드 계산 (연속 차이의 합)
        #    - 상위 5개 lag (자기상관 기반)
        # 2. 프롬프트 문자열 생성
        # 예: "[Statistics] The input has a minimum of 0.2, a maximum of 0.8, 
        #      and a median of 0.5. The overall trend is upward. 
        #      The top five lags are 1, 2, 4, 8, 16."
        raise NotImplementedError("_create_statistics_prompt 구현 필요")
    
    def _compute_trend(self, x: torch.Tensor) -> str:
        """
        트렌드 계산
        
        Args:
            x: (U,) 시계열
            
        Returns:
            trend: "upward" 또는 "downward"
        """
        # TODO: 구현
        # diff_sum = sum(x[t+1] - x[t] for t in range(U-1))
        # return "upward" if diff_sum > 0 else "downward"
        raise NotImplementedError("_compute_trend 구현 필요")
    
    def _compute_top_lags(self, x: torch.Tensor, k: int = 5) -> List[int]:
        """
        FFT 기반 자기상관으로 상위 k개 lag 계산
        
        Args:
            x: (U,) 시계열
            k: 반환할 lag 수
            
        Returns:
            lags: 상위 k개 lag 리스트
        """
        # TODO: 구현
        # 1. FFT로 자기상관 계산
        # 2. 상위 k개 lag 선택
        raise NotImplementedError("_compute_top_lags 구현 필요")
    
    def get_prompt_embeddings(
        self,
        beam_indices: torch.Tensor,
        aod_values: torch.Tensor
    ) -> torch.Tensor:
        """
        프롬프트 임베딩 생성
        
        Args:
            beam_indices: (B, U) 정규화된 빔 인덱스
            aod_values: (B, U) AoD 값
            
        Returns:
            prompt_embeds: (B, L_prompt, D) 프롬프트 임베딩
        """
        # TODO: 구현
        # 1. 각 프롬프트 문자열 생성
        # 2. 토큰화
        # 3. LLM 임베더로 임베딩
        # 4. 배치로 결합
        raise NotImplementedError("get_prompt_embeddings 구현 필요")
    
    def forward(
        self,
        patch_embeddings: torch.Tensor,  # (B, P, D) 재프로그래밍된 패치
        beam_indices: torch.Tensor,       # (B, U) 정규화된 빔 인덱스
        aod_values: torch.Tensor          # (B, U) AoD 값
    ) -> torch.Tensor:
        """
        프롬프트와 패치 임베딩 결합
        
        Args:
            patch_embeddings: (B, P, D) 재프로그래밍된 패치 임베딩
            beam_indices: (B, U) 원본 빔 인덱스 (통계 계산용)
            aod_values: (B, U) 원본 AoD (통계 계산용)
            
        Returns:
            combined: (B, L_prompt + P, D) 결합된 임베딩
        """
        # TODO: 구현
        # 1. 프롬프트 임베딩 생성
        # 2. [프롬프트; 패치] 순서로 결합
        raise NotImplementedError("PromptAsPrefix forward 구현 필요")


class PromptTemplate:
    """
    프롬프트 템플릿 관리 유틸리티
    """
    
    DOMAIN_TEMPLATE = (
        "[Domain Knowledge] Beam prediction dataset is a collection of "
        "millisecond data from a multiple-input single-output system, "
        "describing the movement of beam direction over time, which typical "
        "remains constant within several time steps."
    )
    
    INSTRUCTION_TEMPLATE = (
        "[Instruction] Predict the next {H} steps given the previous "
        "{U} steps information attached."
    )
    
    STATISTICS_TEMPLATE = (
        "[Statistics] The input has a minimum of {min_val:.3f}, "
        "a maximum of {max_val:.3f}, and a median of {median:.3f}. "
        "The overall trend is {trend}. "
        "The top five lags are {lags}."
    )
    
    @classmethod
    def format_domain(cls) -> str:
        return cls.DOMAIN_TEMPLATE
    
    @classmethod
    def format_instruction(cls, U: int, H: int) -> str:
        return cls.INSTRUCTION_TEMPLATE.format(U=U, H=H)
    
    @classmethod
    def format_statistics(
        cls,
        min_val: float,
        max_val: float,
        median: float,
        trend: str,
        lags: List[int]
    ) -> str:
        lags_str = ", ".join(map(str, lags))
        return cls.STATISTICS_TEMPLATE.format(
            min_val=min_val,
            max_val=max_val,
            median=median,
            trend=trend,
            lags=lags_str
        )


# ============================================================
# 테스트 코드
# ============================================================
if __name__ == "__main__":
    print("Prompt-as-Prefix 모듈 테스트")
    
    # 프롬프트 템플릿 테스트
    print("\n=== 프롬프트 템플릿 ===")
    print(PromptTemplate.format_domain())
    print(PromptTemplate.format_instruction(U=40, H=10))
    print(PromptTemplate.format_statistics(
        min_val=0.2, max_val=0.8, median=0.5,
        trend="upward", lags=[1, 2, 4, 8, 16]
    ))
