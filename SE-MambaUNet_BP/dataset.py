import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import h5py
from utils.preprocess import butter_bandpass_filter, cross_correlation_align, generate_derivatives

class BPRegressionDataset(Dataset):
    """
    Dataset for blood pressure regression from PPG signals.
    
    Args:
        data_dir (str): Directory containing the preprocessed data
        split (str): One of 'train', 'val', or 'test'
        segment_length (int): Length of each segment in samples
        overlap (float): Overlap ratio between consecutive segments (0-1)
        transform: Optional transform to be applied to the samples
    """
    
    def __init__(
        self, 
        data_dir: str,
        split: str = 'train',
        segment_length: int = 1024,
        overlap: float = 0.5,
        transform = None
    ):
        self.data_dir = data_dir
        self.split = split
        self.segment_length = segment_length
        self.overlap = overlap
        self.transform = transform
        
        # Load data paths
        self.data_file = os.path.join(data_dir, f'{split}.h5')
        
        # Check if data file exists
        if not os.path.exists(self.data_file):
            raise FileNotFoundError(f"Data file not found: {self.data_file}")
        
        # Open HDF5 file to get dataset length
        with h5py.File(self.data_file, 'r') as f:
            self.num_segments = 0
            self.segment_indices = []
            
            # Calculate number of segments for each subject
            for subject_id in f.keys():
                ppg_data = f[f'{subject_id}/ppg']
                num_samples = ppg_data.shape[0]
                
                # Calculate number of segments with overlap
                step = int(segment_length * (1 - overlap))
                num_segments = (num_samples - segment_length) // step + 1
                
                # Store segment indices (subject_idx, start_idx)
                for i in range(num_segments):
                    self.segment_indices.append((subject_id, i * step))
                
                self.num_segments += num_segments
    
    def __len__(self) -> int:
        return self.num_segments
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Get segment information
        subject_id, start_idx = self.segment_indices[idx]
        end_idx = start_idx + self.segment_length
        
        # Load data from HDF5
        with h5py.File(self.data_file, 'r') as f:
            # Load PPG and its derivatives (3 channels: PPG, VPG, APG)
            dynamic_x = f[f'{subject_id}/dynamic'][start_idx:end_idx, :].T  # (3, L)
            
            # Load static features
            static_x = f[f'{subject_id}/static_features'][()]  # (153,)
            
            # Load ABP target
            y = f[f'{subject_id}/abp'][start_idx:end_idx]  # (L,)
        
        # Convert to torch tensors
        sample = {
            'dynamic': torch.from_numpy(dynamic_x.astype(np.float32)),
            'static': torch.from_numpy(static_x.astype(np.float32)),
            'label': torch.from_numpy(y.astype(np.float32)).unsqueeze(0),  # (1, L)
            'subject_id': subject_id,
            'segment_idx': idx
        }
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample

class MIMICWithLabelsDataset(Dataset):
    def __init__(
        self,
        file_path: str,
        segment_length: int = 1024,
        fs: int = 125,
    ):
        self.file_path = file_path
        self.segment_length = segment_length
        self.fs = fs

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Data file not found: {self.file_path}")

        with h5py.File(self.file_path, 'r') as f:
            if 'dynamic' in f and 'abp' in f:
                self.length = f['dynamic'].shape[0]
                self.precomputed = True
            else:
                self.length = f['ppg'].shape[0]
                self.precomputed = False

    def __len__(self) -> int:
        return self.length

    def _center_crop(self, x: np.ndarray, L: int) -> np.ndarray:
        if x.shape[-1] == L:
            return x
        if x.shape[-1] < L:
            pad = L - x.shape[-1]
            left = pad // 2
            right = pad - left
            return np.pad(x, (left, right), mode='edge')
        start = (x.shape[-1] - L) // 2
        return x[start:start+L]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        with h5py.File(self.file_path, 'r') as f:
            if getattr(self, 'precomputed', False) and 'dynamic' in f and 'abp' in f:
                dynamic = f['dynamic'][idx].astype(np.float32)  # (3, L)
                abp = f['abp'][idx].astype(np.float32)          # (L,)
                return {
                    'dynamic': torch.from_numpy(dynamic),
                    'label': torch.from_numpy(abp[None, :])
                }
            # Fallback to online preprocessing from raw ppg/abp
            ppg = f['ppg'][idx]
            abp = f['abp'][idx]

        ppg_f = butter_bandpass_filter(ppg, lowcut=0.5, highcut=8, fs=self.fs)
        abp_f = butter_bandpass_filter(abp, lowcut=0.5, highcut=8, fs=self.fs)

        ppg_aligned, _ = cross_correlation_align(ppg_f, abp_f)

        ppg_c = self._center_crop(ppg_aligned, self.segment_length)
        abp_c = self._center_crop(abp_f, self.segment_length)

        vpg, apg = generate_derivatives(ppg_c)
        dynamic = np.stack([ppg_c, vpg, apg], axis=0).astype(np.float32)
        label = abp_c.astype(np.float32)[None, :]

        return {
            'dynamic': torch.from_numpy(dynamic),
            'label': torch.from_numpy(label),
        }

def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    segment_length: int = 1024,
    overlap: float = 0.5,
    num_workers: int = 4,
    pin_memory: bool = True,
    dataset_type: str = 'auto',
    **kwargs
) -> Dict[str, DataLoader]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        data_dir (str): Directory containing train/val/test subdirectories or files
        batch_size (int): Batch size
        segment_length (int): Length of each segment in samples
        overlap (float): Overlap ratio between consecutive segments (0-1)
        num_workers (int): Number of workers for data loading
        pin_memory (bool): Whether to pin memory for faster GPU transfer
        dataset_type (str): Dataset type - 'auto', 'mimic', 'uci_custom', or 'standard'
        **kwargs: Additional arguments to pass to the dataset
        
    Returns:
        dict: Dictionary containing data loaders for 'train', 'val', and 'test' splits
    """
    datasets = {}
    
    # 自动检测数据集类型
    if dataset_type == 'auto':
        # 检查UCI自定义格式
        uci_train = os.path.join(data_dir, 'train_uci_custom.h5')
        uci_val = os.path.join(data_dir, 'val_uci_custom.h5')
        uci_test = os.path.join(data_dir, 'test_uci_custom.h5')
        
        # 检查MIMIC格式
        mimic_train = os.path.join(data_dir, 'train_10s_with_labels.h5')
        mimic_test = os.path.join(data_dir, 'test_10s_with_labels.h5')
        
        # 检查增强MIMIC格式
        mimic_enhanced_train = os.path.join(data_dir, 'train_10s_enhanced.h5')
        mimic_enhanced_test = os.path.join(data_dir, 'test_10s_enhanced.h5')
        
        if os.path.isfile(uci_train) and os.path.isfile(uci_val) and os.path.isfile(uci_test):
            dataset_type = 'uci_custom'
        elif os.path.isfile(mimic_enhanced_train) and os.path.isfile(mimic_enhanced_test):
            dataset_type = 'mimic_enhanced'
        elif os.path.isfile(mimic_train) and os.path.isfile(mimic_test):
            dataset_type = 'mimic'
        else:
            dataset_type = 'standard'
    
    print(f"Using dataset type: {dataset_type}")
    
    # 根据数据集类型创建数据集
    if dataset_type == 'uci_custom':
        # UCI自定义处理格式
        datasets = {
            'train': UCICustomDataset(os.path.join(data_dir, 'train_uci_custom.h5')),
            'val': UCICustomDataset(os.path.join(data_dir, 'val_uci_custom.h5')),
            'test': UCICustomDataset(os.path.join(data_dir, 'test_uci_custom.h5'))
        }
    elif dataset_type == 'mimic_enhanced':
        # 增强MIMIC格式
        datasets = {
            'train': MIMICWithLabelsDataset(
                os.path.join(data_dir, 'train_10s_enhanced.h5'), 
                segment_length=segment_length
            ),
            'val': MIMICWithLabelsDataset(
                os.path.join(data_dir, 'test_10s_enhanced.h5'), 
                segment_length=segment_length
            ),
            'test': MIMICWithLabelsDataset(
                os.path.join(data_dir, 'test_10s_enhanced.h5'), 
                segment_length=segment_length
            )
        }
    elif dataset_type == 'mimic':
        # 原始MIMIC格式
        datasets = {
            'train': MIMICWithLabelsDataset(
                os.path.join(data_dir, 'train_10s_with_labels.h5'), 
                segment_length=segment_length
            ),
            'val': MIMICWithLabelsDataset(
                os.path.join(data_dir, 'test_10s_with_labels.h5'), 
                segment_length=segment_length
            ),
            'test': MIMICWithLabelsDataset(
                os.path.join(data_dir, 'test_10s_with_labels.h5'), 
                segment_length=segment_length
            )
        }
    else:
        # 标准格式（目录结构）
        datasets = {
            split: BPRegressionDataset(
                data_dir=os.path.join(data_dir, split),
                split=split,
                segment_length=segment_length,
                overlap=overlap if split == 'train' else 0.0,
                **kwargs
            )
            for split in ['train', 'val', 'test']
        }
    
    # Create data loaders
    data_loaders = {}
    
    # Training data loader with shuffling
    data_loaders['train'] = DataLoader(
        datasets['train'],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # Drop last batch if it's incomplete
        collate_fn=collate_fn
    )
    
    # Validation and test data loaders without shuffling
    for split in ['val', 'test']:
        data_loaders[split] = DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,  # Keep all data points for evaluation
            collate_fn=collate_fn
        )
    
    return data_loaders

class UCICustomDataset(Dataset):
    """
    加载自定义处理的UCI数据集
    数据格式: HDF5文件，包含预处理好的3通道输入和ABP标签
    """
    
    def __init__(
        self,
        file_path: str,
        transform=None
    ):
        self.file_path = file_path
        self.transform = transform
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Data file not found: {self.file_path}")
        
        # 读取数据长度
        with h5py.File(self.file_path, 'r') as f:
            self.length = f['dynamic'].shape[0]
            print(f"Loaded UCI dataset: {self.length} samples from {file_path}")
    
    def __len__(self) -> int:
        return self.length
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        with h5py.File(self.file_path, 'r') as f:
            # 读取预处理好的数据
            dynamic = f['dynamic'][idx].astype(np.float32)  # (3, 1024)
            abp = f['abp'][idx].astype(np.float32)          # (1024,)
            sbp = float(f['sbp'][idx])
            dbp = float(f['dbp'][idx])
            
            # 可选：读取ID信息
            patient_id = f['patient_ids'][idx].decode('ascii') if 'patient_ids' in f else f'sample_{idx}'
            segment_id = f['segment_ids'][idx].decode('ascii') if 'segment_ids' in f else f'seg_{idx}'
        
        sample = {
            'dynamic': torch.from_numpy(dynamic),           # (3, 1024)
            'label': torch.from_numpy(abp[None, :]),        # (1, 1024)
            'sbp': sbp,
            'dbp': dbp,
            'patient_id': patient_id,
            'segment_id': segment_id
        }
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for the data loader.
    
    Args:
        batch (list): List of samples from the dataset
        
    Returns:
        dict: Batched data
    """
    # Stack all tensors in the batch
    batched_data = {}
    for key in batch[0].keys():
        if key in ['subject_id', 'patient_id', 'segment_id']:
            batched_data[key] = [sample[key] for sample in batch]
        elif torch.is_tensor(batch[0][key]):
            batched_data[key] = torch.stack([sample[key] for sample in batch])
        elif isinstance(batch[0][key], (int, float)):
            batched_data[key] = torch.tensor([sample[key] for sample in batch])
        else:
            batched_data[key] = [sample[key] for sample in batch]
    
    return batched_data
