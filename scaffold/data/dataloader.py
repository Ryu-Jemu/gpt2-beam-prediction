"""
data/dataloader.py
==================
DeepMIMO 데이터 로드 및 PyTorch Dataset/DataLoader 구현

역할:
1. DeepMIMO .mat 파일 로드 (aoa_az 데이터)
2. 시계열 데이터셋 구성 (슬라이딩 윈도우)
3. 입력/출력 정규화
4. PyTorch Dataset 및 DataLoader 생성
"""

import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict, Optional


class DeepMIMODataLoader:
    """
    DeepMIMO o1_28 데이터셋 로드 클래스
    
    파일 형식: aoa_az_t{time}_tx{transmitter}_r{receiver}.mat
    데이터 내용: aoa_az - AoD azimuth 각도 (degrees)
    """
    
    def __init__(self, data_dir: str, num_users: int = -1, num_paths: int = 3):
        """
        Args:
            data_dir: DeepMIMO .mat 파일이 있는 디렉토리
            num_users: 사용할 사용자 수 (-1: 전체)
            num_paths: 사용할 경로 수 (기본 3: LOS + 2 NLOS)
        """
        self.data_dir = data_dir
        self.num_users = num_users
        self.num_paths = num_paths
        
    def load_mat_file(self, filepath: str) -> np.ndarray:
        """
        단일 .mat 파일 로드
        
        Args:
            filepath: .mat 파일 경로
            
        Returns:
            aoa_az: (num_users, num_paths) 형태의 AoD 배열
        """
        # TODO: 구현
        # 1. scipy.io.loadmat으로 파일 로드
        # 2. 'aoa_az' 키에서 데이터 추출
        # 3. NaN 처리 (0으로 대체 또는 마스킹)
        # 4. 지정된 경로 수만큼만 사용
        raise NotImplementedError("load_mat_file 구현 필요")
    
    def load_all_data(self) -> Dict[str, np.ndarray]:
        """
        모든 .mat 파일 로드 및 통합
        
        Returns:
            data_dict: {
                't003_r000': aoa_array,
                't003_r001': aoa_array,
                ...
            }
        """
        # TODO: 구현
        # 1. 디렉토리 내 모든 .mat 파일 검색
        # 2. 각 파일 로드
        # 3. 딕셔너리로 정리
        raise NotImplementedError("load_all_data 구현 필요")
    
    def get_aod_sequence(self, time_idx: str = 't003', receiver: str = 'r000') -> np.ndarray:
        """
        특정 시간/수신기의 AoD 시퀀스 추출
        
        Args:
            time_idx: 시간 인덱스 ('t003' 또는 't004')
            receiver: 수신기 인덱스 ('r000', 'r001', ...)
            
        Returns:
            aod_seq: (num_users, num_paths) AoD 시퀀스
        """
        # TODO: 구현
        raise NotImplementedError("get_aod_sequence 구현 필요")


class BeamPredictionDataset(Dataset):
    """
    빔 예측을 위한 PyTorch Dataset
    
    입력 (X): 과거 U 타임스텝의 [정규화된 빔 인덱스, AoD]
    출력 (Y): 미래 H 타임스텝의 빔 인덱스
    """
    
    def __init__(
        self,
        beam_indices: np.ndarray,  # (T,) 최적 빔 인덱스 시퀀스
        aod_values: np.ndarray,    # (T,) LOS AoD 시퀀스
        input_window: int = 40,    # U
        prediction_horizon: int = 10,  # H
        num_beams: int = 32,       # Q (정규화용)
        stride: int = 1
    ):
        """
        Args:
            beam_indices: 시간순 최적 빔 인덱스 배열
            aod_values: 시간순 AoD 값 배열 (degrees)
            input_window: 입력 윈도우 크기 (U)
            prediction_horizon: 예측 지평 (H)
            num_beams: 코드북 크기 (정규화용)
            stride: 슬라이딩 윈도우 스트라이드
        """
        self.beam_indices = beam_indices
        self.aod_values = aod_values
        self.input_window = input_window
        self.prediction_horizon = prediction_horizon
        self.num_beams = num_beams
        self.stride = stride
        
        # 샘플 인덱스 계산
        self.num_samples = self._calculate_num_samples()
        
    def _calculate_num_samples(self) -> int:
        """유효 샘플 수 계산"""
        # TODO: 구현
        # total_length = len(beam_indices)
        # num_samples = (total_length - input_window - prediction_horizon) // stride + 1
        raise NotImplementedError("_calculate_num_samples 구현 필요")
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        단일 샘플 반환
        
        Args:
            idx: 샘플 인덱스
            
        Returns:
            x: (C, U) 입력 텐서 [정규화된 빔 인덱스; AoD]
            y: (H,) 출력 텐서 (미래 빔 인덱스)
        """
        # TODO: 구현
        # 1. 시작 인덱스 계산: start = idx * stride
        # 2. 입력 추출: beam_indices[start:start+U], aod_values[start:start+U]
        # 3. 빔 인덱스 정규화: q_a = q_s / Q
        # 4. 입력 결합: x = stack([q_a, aod]) -> (2, U)
        # 5. 출력 추출: y = beam_indices[start+U:start+U+H]
        # 6. torch.Tensor로 변환
        raise NotImplementedError("__getitem__ 구현 필요")
    
    def get_statistics(self) -> Dict:
        """데이터셋 통계 반환 (RevIN 정규화용)"""
        # TODO: 구현
        # mean, std 계산
        raise NotImplementedError("get_statistics 구현 필요")


def create_dataloaders(
    beam_indices: np.ndarray,
    aod_values: np.ndarray,
    config: Dict,
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Train/Val/Test DataLoader 생성
    
    Args:
        beam_indices: 전체 빔 인덱스 시퀀스
        aod_values: 전체 AoD 시퀀스
        config: 설정 딕셔너리
        split_ratios: (train, val, test) 비율
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # TODO: 구현
    # 1. 데이터 분할 (시간순 유지)
    # 2. 각 분할에 대해 Dataset 생성
    # 3. DataLoader 생성
    raise NotImplementedError("create_dataloaders 구현 필요")


# ============================================================
# 테스트 코드
# ============================================================
if __name__ == "__main__":
    # 테스트용 더미 데이터
    print("DataLoader 모듈 테스트")
    
    # TODO: 테스트 코드 작성
    # 1. 더미 데이터 생성
    # 2. Dataset 생성 테스트
    # 3. DataLoader 생성 테스트
    # 4. 배치 샘플링 테스트
    pass
