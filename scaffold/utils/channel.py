"""
utils/channel.py
================
채널 모델 및 빔포밍 유틸리티

역할:
1. Saleh-Valenzuela (SV) 채널 모델 구현
2. DFT 코드북 생성
3. 최적 빔 인덱스 계산
4. 빔포밍 이득 계산
"""

import numpy as np
from typing import Tuple, Optional


class SVChannelModel:
    """
    Saleh-Valenzuela 채널 모델
    
    채널 벡터: h_n = Σ_{l=1}^{L} (1/√ρ_n) * α_{n,l} * a*(φ_{n,l})
    
    Parameters:
        num_antennas (M): BS 안테나 수
        num_paths (L): 경로 수
        antenna_spacing (d/λ): 안테나 간격 (기본 0.5)
        path_powers: 경로별 전력 분배 [P_1, P_2, ..., P_L]
    """
    
    def __init__(
        self,
        num_antennas: int = 32,
        num_paths: int = 3,
        antenna_spacing: float = 0.5,
        path_powers: Optional[list] = None
    ):
        self.M = num_antennas
        self.L = num_paths
        self.d_lambda = antenna_spacing  # d/λ
        
        # 경로별 전력 (기본: LOS 우세)
        if path_powers is None:
            self.path_powers = [0.8, 0.15, 0.05][:num_paths]
        else:
            self.path_powers = path_powers[:num_paths]
            
        # 전력 정규화
        total_power = sum(self.path_powers)
        self.path_powers = [p / total_power for p in self.path_powers]
    
    def steering_vector(self, phi: float) -> np.ndarray:
        """
        안테나 응답 벡터 (Steering Vector) 계산
        
        a(φ) = [1, e^{j2π(d/λ)sin(φ)}, ..., e^{j2π(M-1)(d/λ)sin(φ)}]^T
        
        Args:
            phi: AoD (degrees)
            
        Returns:
            a: (M,) 복소수 안테나 응답 벡터
        """
        # TODO: 구현
        # 1. phi를 라디안으로 변환
        # 2. m = 0, 1, ..., M-1에 대해 위상 계산
        # 3. a = exp(j * 2π * m * d_lambda * sin(φ))
        raise NotImplementedError("steering_vector 구현 필요")
    
    def generate_channel(
        self,
        aod_paths: np.ndarray,  # (L,) 각 경로의 AoD (degrees)
        path_loss_db: float = 0.0,  # 경로 손실 (dB)
        random_phase: bool = True
    ) -> np.ndarray:
        """
        채널 벡터 생성
        
        h = Σ_{l=1}^{L} (1/√ρ) * α_l * a*(φ_l)
        
        Args:
            aod_paths: 각 경로의 AoD 배열 (degrees)
            path_loss_db: 경로 손실 (dB)
            random_phase: 랜덤 초기 위상 사용 여부
            
        Returns:
            h: (M,) 복소수 채널 벡터
        """
        # TODO: 구현
        # 1. 경로 손실 선형 변환: ρ = 10^(path_loss_db/10)
        # 2. 각 경로에 대해:
        #    - 복소 이득: α_l = √P_l * e^{jθ_l}, θ_l ~ U(0, 2π)
        #    - 안테나 응답: a*(φ_l)
        # 3. 채널 합성: h = Σ (1/√ρ) * α_l * a*(φ_l)
        raise NotImplementedError("generate_channel 구현 필요")
    
    def generate_channel_batch(
        self,
        aod_batch: np.ndarray,  # (N, L) N개 시간의 L개 경로 AoD
        path_loss_db: float = 0.0
    ) -> np.ndarray:
        """
        배치 채널 벡터 생성
        
        Args:
            aod_batch: (N, L) AoD 배열
            path_loss_db: 경로 손실
            
        Returns:
            H: (N, M) 채널 행렬
        """
        # TODO: 구현
        raise NotImplementedError("generate_channel_batch 구현 필요")


class DFTCodebook:
    """
    DFT 빔포밍 코드북
    
    f^(q) = (1/√M) * [1, e^{j2πq/Q}, ..., e^{j2π(M-1)q/Q}]^T
    
    Parameters:
        num_antennas (M): 안테나 수
        num_beams (Q): 코드북 크기 (기본: M)
    """
    
    def __init__(self, num_antennas: int = 32, num_beams: Optional[int] = None):
        self.M = num_antennas
        self.Q = num_beams if num_beams is not None else num_antennas
        
        # 코드북 사전 생성
        self.codebook = self._generate_codebook()
        
    def _generate_codebook(self) -> np.ndarray:
        """
        DFT 코드북 생성
        
        Returns:
            F: (M, Q) 코드북 행렬
        """
        # TODO: 구현
        # 1. q = 0, 1, ..., Q-1에 대해
        # 2. f^(q) = (1/√M) * [1, e^{j2πq/Q}, ..., e^{j2π(M-1)q/Q}]^T
        # 3. F = [f^(0), f^(1), ..., f^(Q-1)]
        raise NotImplementedError("_generate_codebook 구현 필요")
    
    def get_beam(self, q: int) -> np.ndarray:
        """
        특정 빔 벡터 반환
        
        Args:
            q: 빔 인덱스 (0 ~ Q-1)
            
        Returns:
            f: (M,) 빔 벡터
        """
        return self.codebook[:, q]
    
    def compute_beamforming_gain(self, h: np.ndarray, q: int) -> float:
        """
        빔포밍 이득 계산
        
        G = |h^T * f^(q)|^2
        
        Args:
            h: (M,) 채널 벡터
            q: 빔 인덱스
            
        Returns:
            gain: 빔포밍 이득
        """
        # TODO: 구현
        raise NotImplementedError("compute_beamforming_gain 구현 필요")
    
    def compute_all_gains(self, h: np.ndarray) -> np.ndarray:
        """
        모든 빔에 대한 빔포밍 이득 계산
        
        Args:
            h: (M,) 채널 벡터
            
        Returns:
            gains: (Q,) 각 빔의 이득
        """
        # TODO: 구현
        # G_q = |h^T * f^(q)|^2 for all q
        raise NotImplementedError("compute_all_gains 구현 필요")
    
    def find_optimal_beam(self, h: np.ndarray) -> Tuple[int, float]:
        """
        최적 빔 인덱스 탐색
        
        q* = argmax_q |h^T * f^(q)|^2
        
        Args:
            h: (M,) 채널 벡터
            
        Returns:
            optimal_q: 최적 빔 인덱스
            max_gain: 최대 빔포밍 이득
        """
        # TODO: 구현
        raise NotImplementedError("find_optimal_beam 구현 필요")
    
    def find_optimal_beam_batch(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        배치 최적 빔 탐색
        
        Args:
            H: (N, M) 채널 행렬
            
        Returns:
            optimal_q: (N,) 최적 빔 인덱스 배열
            max_gains: (N,) 최대 이득 배열
        """
        # TODO: 구현
        raise NotImplementedError("find_optimal_beam_batch 구현 필요")


def compute_optimal_beams_from_aod(
    aod_sequence: np.ndarray,  # (T, L) 또는 (T,) AoD 시퀀스
    channel_model: SVChannelModel,
    codebook: DFTCodebook
) -> Tuple[np.ndarray, np.ndarray]:
    """
    AoD 시퀀스로부터 최적 빔 인덱스 시퀀스 계산
    
    Args:
        aod_sequence: AoD 시퀀스
        channel_model: SV 채널 모델
        codebook: DFT 코드북
        
    Returns:
        beam_indices: (T,) 최적 빔 인덱스
        gains: (T,) 빔포밍 이득
    """
    # TODO: 구현
    # 1. 각 시간 t에 대해:
    #    - 채널 벡터 생성: h_t = channel_model.generate_channel(aod_t)
    #    - 최적 빔 탐색: q_t* = codebook.find_optimal_beam(h_t)
    # 2. 시퀀스로 반환
    raise NotImplementedError("compute_optimal_beams_from_aod 구현 필요")


# ============================================================
# 테스트 코드
# ============================================================
if __name__ == "__main__":
    print("채널 모델 및 코드북 테스트")
    
    # TODO: 테스트 코드
    # 1. 코드북 생성 및 검증
    # 2. 채널 벡터 생성 테스트
    # 3. 빔포밍 이득 계산 테스트
    # 4. 최적 빔 탐색 테스트
    pass
