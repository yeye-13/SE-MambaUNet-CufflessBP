import numpy as np
import pandas as pd
import h5py
import os
from tqdm import tqdm
from scipy.signal import butter, filtfilt
from scipy.stats import zscore
import random
from sklearn.model_selection import train_test_split

# 保留原有的信号处理函数
def butter_bandpass_filter(data, lowcut, highcut, fs, order=2):
    """带通滤波器"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def normalize_signal(signal):
    """信号归一化"""
    return zscore(signal)

def assign_bp_label(sbp, dbp):
    """根据收缩压(SBP)和舒张压(DBP)分配血压标签
    1: 正常血压 (90≤SBP≤140 且 60≤DBP≤90)
    2: 高血压 (SBP>140 或 DBP>90)
    3: 低血压 (其他情况)
    """
    if 90 <= sbp <= 140 and 60 <= dbp <= 90:
        return 1
    elif sbp > 140 or dbp > 90:
        return 2
    else:
        return 3

def find_peaks_valleys(signal):
    """寻找信号的波峰和波谷"""
    peaks = []
    valleys = []
    
    for i in range(1, len(signal)-1):
        if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
            peaks.append(i)
        elif signal[i] < signal[i-1] and signal[i] < signal[i+1]:
            valleys.append(i)
            
    return np.array(peaks), np.array(valleys)

def segment_and_label(ppg, ecg, abp, patient_id, segment_idx, fs=125, segment_size=10):
    """将30s信号分割成10s片段并计算血压标签"""
    points_per_segment = segment_size * fs
    segments = []
    
    for i in range(3):
        start = i * points_per_segment
        end = start + points_per_segment
        
        if end <= len(ppg):
            ppg_seg = ppg[start:end]
            ecg_seg = ecg[start:end]
            abp_seg = abp[start:end]
            
            peaks, valleys = find_peaks_valleys(abp_seg)
            
            if len(peaks) > 0 and len(valleys) > 0:
                sbp = np.median(abp_seg[peaks])
                dbp = np.median(abp_seg[valleys])
                bp_label = assign_bp_label(sbp, dbp)  # 添加血压标签
                
                segments.append({
                    'ppg': ppg_seg,
                    'ecg': ecg_seg,
                    'abp': abp_seg,
                    'sbp': sbp,
                    'dbp': dbp,
                    'bp_label': bp_label,  # 新增血压标签
                    'patient_id': patient_id,
                    'segment_id': f"{patient_id}_{segment_idx}_{i}"
                })
    
    return segments

def main():
    """主函数"""
    # 设置路径
    input_path = '/bp_estimate_data/MIMIC-BP/train_10s.h5'
    output_dir = '/bp_estimate_data/MIMIC-BP'
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置参数
    fs = 125  # 采样频率
    
    print('正在读取数据集...')
    with h5py.File(input_path, 'r') as f:
        ppg_data = f['ppg'][:]
        ecg_data = f['ecg'][:]
        abp_data = f['abp'][:]
        patients = f['patients'][:]
        
        if isinstance(patients[0], bytes):
            patients = [p.decode() for p in patients]
        else:
            patients = [str(p) for p in patients]
    
    # 打印初始统计信息
    unique_patients = len(set(patients))
    print('\n原始数据统计:')
    print(f'总30s片段数: {len(ppg_data)}')
    print(f'总患者数量: {unique_patients}')
    
    # 预处理所有信号
    print('\n正在进行信号预处理和分段...')
    processed_segments = []
    segments_per_patient = {}
    
    for i in tqdm(range(len(ppg_data))):
        current_patient = patients[i]
        
        ppg = butter_bandpass_filter(ppg_data[i], 0.5, 8, fs)
        ppg = normalize_signal(ppg)
        
        ecg = butter_bandpass_filter(ecg_data[i], 0.5, 30, fs)
        ecg = normalize_signal(ecg)
        
        segments = segment_and_label(ppg, ecg, abp_data[i], current_patient, i)
        processed_segments.extend(segments)
        
        if current_patient not in segments_per_patient:
            segments_per_patient[current_patient] = len(segments)
        else:
            segments_per_patient[current_patient] += len(segments)
    
    # 按血压标签统计数据分布
    label_counts = {1: 0, 2: 0, 3: 0}
    for segment in processed_segments:
        label_counts[segment['bp_label']] += 1
    
    print('\n血压标签分布:')
    print(f'正常血压 (标签1): {label_counts[1]} 样本')
    print(f'高血压 (标签2): {label_counts[2]} 样本')
    print(f'低血压 (标签3): {label_counts[3]} 样本')
    
    # 划分数据集
    unique_patients = list(segments_per_patient.keys())
    train_patients, val_patients = train_test_split(unique_patients, test_size=0.2, random_state=42)
    
    train_segments = [seg for seg in processed_segments if seg['patient_id'] in train_patients]
    val_segments = [seg for seg in processed_segments if seg['patient_id'] in val_patients]
    
    def prepare_data(segments):
        return {
            'ppg': np.array([seg['ppg'] for seg in segments]),
            'ecg': np.array([seg['ecg'] for seg in segments]),
            'abp': np.array([seg['abp'] for seg in segments]),
            'sbp': np.array([seg['sbp'] for seg in segments]),
            'dbp': np.array([seg['dbp'] for seg in segments]),
            'bp_label': np.array([seg['bp_label'] for seg in segments]),  # 添加血压标签
            'patient_ids': np.array([seg['patient_id'].encode('ascii') for seg in segments], dtype='S10'),
            'segment_ids': np.array([seg['segment_id'].encode('ascii') for seg in segments], dtype='S20')
        }
    
    # 保存带有血压标签的新数据集
    print('\n正在保存带有血压标签的新数据集...')
    train_data = prepare_data(train_segments)
    val_data = prepare_data(val_segments)
    
    with h5py.File(os.path.join(output_dir, 'train_10s_with_labels.h5'), 'w') as f:
        for key, value in train_data.items():
            f.create_dataset(key, data=value, compression='gzip', compression_opts=9)
    
    with h5py.File(os.path.join(output_dir, 'test_10s_with_labels.h5'), 'w') as f:
        for key, value in val_data.items():
            f.create_dataset(key, data=value, compression='gzip', compression_opts=9)
    
    # 保存数据集统计信息
    stats = {
        'total_patients': len(segments_per_patient),
        'total_segments': len(processed_segments),
        'label_distribution': label_counts,
        'segments_per_patient': segments_per_patient,
        'train_patients': train_patients,
        'val_patients': val_patients,
        'train_segments_count': len(train_segments),
        'val_segments_count': len(val_segments)
    }
    np.save(os.path.join(output_dir, 'dataset_stats_with_labels.npy'), stats)
    
    print('\n数据处理完成！新数据集已保存！')
    print(f'保存路径: {output_dir}')
    print('文件名: train_10s_with_labels.h5 和 test_10s_with_labels.h5')

if __name__ == "__main__":
    main() 