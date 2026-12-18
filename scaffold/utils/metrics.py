"""
utils/metrics.py
================
평가 메트릭 유틸리티

역할:
1. Normalized Beamforming Gain 계산
2. 정확도 메트릭 (Top-1, Top-3)
3. MSE, MAE 등 회귀 메트릭
"""

import numpy as np
import torch
from typing import Tuple, Optional


def normalized_beamforming_gain(
    predicted_gains: np.ndarray,
    optimal_gains: np.ndarray
) -> float:
    """
    정규화 빔포밍 이득
    
    NBG = (1/N) * Σ G_pred / G_opt
    
    Args:
        predicted_gains: 예측된 빔의 이득
        optimal_gains: 최적 빔의 이득
        
    Returns:
        nbg: 평균 정규화 빔포밍 이득
    """
    # TODO: 구현
    raise NotImplementedError("normalized_beamforming_gain 구현 필요")


def top_k_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    k: int = 1
) -> float:
    """
    Top-K 정확도
    
    Args:
        predictions: (N, H) 예측 빔 인덱스
        targets: (N, H) 실제 빔 인덱스
        k: Top-K
        
    Returns:
        accuracy: 정확도 (0~1)
    """
    # TODO: 구현
    raise NotImplementedError("top_k_accuracy 구현 필요")


def mean_squared_error(
    predictions: np.ndarray,
    targets: np.ndarray
) -> float:
    """MSE 계산"""
    return np.mean((predictions - targets) ** 2)


def mean_absolute_error(
    predictions: np.ndarray,
    targets: np.ndarray
) -> float:
    """MAE 계산"""
    return np.mean(np.abs(predictions - targets))


def beam_tracking_success_rate(
    predicted_beams: np.ndarray,
    optimal_beams: np.ndarray,
    tolerance: int = 1
) -> float:
    """
    빔 추적 성공률
    
    예측 빔이 최적 빔의 ±tolerance 이내면 성공
    
    Args:
        predicted_beams: 예측 빔 인덱스
        optimal_beams: 최적 빔 인덱스
        tolerance: 허용 오차
        
    Returns:
        success_rate: 성공률 (0~1)
    """
    # TODO: 구현
    raise NotImplementedError("beam_tracking_success_rate 구현 필요")


class MetricTracker:
    """
    학습 중 메트릭 추적
    """
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        """메트릭 초기화"""
        self.metrics = {}
        self.counts = {}
        
    def update(self, name: str, value: float, n: int = 1):
        """메트릭 업데이트"""
        if name not in self.metrics:
            self.metrics[name] = 0.0
            self.counts[name] = 0
        self.metrics[name] += value * n
        self.counts[name] += n
        
    def get_average(self, name: str) -> float:
        """평균 메트릭 반환"""
        if name not in self.metrics or self.counts[name] == 0:
            return 0.0
        return self.metrics[name] / self.counts[name]
    
    def get_all_averages(self) -> dict:
        """모든 평균 메트릭 반환"""
        return {name: self.get_average(name) for name in self.metrics}
