"""
增强版MIMIC数据预处理脚本
整合了标准数据处理流程中的质量控制步骤
"""

import os
import argparse
import h5py
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# 导入增强的预处理函数
from utils.enhanced_preprocess import (
    enhanced_preprocess_segment,
    create_multichannel_input,
    batch_preprocess_with_quality_control
)


def segment_into_10s(ppg, abp, fs=125, segment_size=10):
    """
    将长信号分割成10秒片段
    
    Args:
        ppg: PPG信号
        abp: ABP信号
        fs: 采样频率
        segment_size: 片段长度（秒）
    
    Returns:
        segments: 片段列表
    """
    L = len(ppg)
    seg_len = fs * segment_size
    
    if L < seg_len:
        return []
    
    segments = []
    
    # 如果长度是segment_size的整数倍，直接切分
    if L % seg_len == 0:
        n_segs = L // seg_len
        for i in range(n_segs):
            s = i * seg_len
            e = s + seg_len
            segments.append((ppg[s:e], abp[s:e]))
    else:
        # 否则按步长切分
        n_segs = L // seg_len
        for i in range(n_segs):
            s = i * seg_len
            e = s + seg_len
            segments.append((ppg[s:e], abp[s:e]))
    
    return segments


def center_crop(x, L):
    """中心裁剪或填充到指定长度"""
    if x.shape[-1] == L:
        return x
    if x.shape[-1] < L:
        pad = L - x.shape[-1]
        left = pad // 2
        right = pad - left
        return np.pad(x, (left, right), mode='edge')
    start = (x.shape[-1] - L) // 2
    return x[start:start + L]


def compute_bp_label(sbp, dbp):
    """
    计算血压分类标签
    1: 正常 (90≤SBP≤140 且 60≤DBP≤90)
    2: 高血压 (SBP>140 或 DBP>90)
    3: 低血压 (其他)
    """
    if 90 <= sbp <= 140 and 60 <= dbp <= 90:
        return 1
    elif sbp > 140 or dbp > 90:
        return 2
    else:
        return 3


def save_split_h5(path, data):
    """保存数据到HDF5文件"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        for k, v in data.items():
            f.create_dataset(k, data=v, compression='gzip', compression_opts=9)


def main():
    parser = argparse.ArgumentParser(
        description='增强版MIMIC-BP数据预处理（带质量控制）'
    )
    parser.add_argument('--input_path', type=str, 
                        default='/bp_estimate_data/MIMIC-BP/train_10s.h5',
                        help='输入HDF5文件路径')
    parser.add_argument('--output_dir', type=str, 
                        default='data/processed',
                        help='输出目录')
    parser.add_argument('--fs', type=int, default=125,
                        help='采样频率')
    parser.add_argument('--target_len', type=int, default=1024,
                        help='目标片段长度（样本数）')
    parser.add_argument('--segment_size', type=int, default=10,
                        help='分割片段大小（秒）')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='验证集比例')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--apply_quality_control', action='store_true',
                        help='是否应用质量控制')
    parser.add_argument('--remove_baseline', action='store_true',
                        help='是否去除基线漂移')
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    print(f'读取输入文件: {args.input_path}')
    with h5py.File(args.input_path, 'r') as f:
        ppg_data = f['ppg'][:]
        abp_data = f['abp'][:]
        patients = f['patients'][:]
        
        # 兼容bytes类型
        if isinstance(patients[0], bytes):
            patients = [p.decode() for p in patients]
        else:
            patients = [str(p) for p in patients]
    
    print(f'原始数据: {len(ppg_data)} 条记录')
    
    # 按患者划分训练集和验证集
    unique_patients = sorted(list(set(patients)))
    train_patients, val_patients = train_test_split(
        unique_patients, 
        test_size=args.val_ratio, 
        random_state=args.seed
    )
    train_pat_set = set(train_patients)
    
    print(f'患者划分: 训练集 {len(train_patients)} 人, 验证集 {len(val_patients)} 人')
    
    # 存储处理后的数据
    train_data = {
        'dynamic': [],
        'abp': [],
        'sbp': [],
        'dbp': [],
        'bp_label': [],
        'patient_ids': [],
        'segment_ids': []
    }
    
    val_data = {
        'dynamic': [],
        'abp': [],
        'sbp': [],
        'dbp': [],
        'bp_label': [],
        'patient_ids': [],
        'segment_ids': []
    }
    
    # 统计信息
    total_segments = 0
    valid_segments = 0
    reject_stats = {}
    
    print('\n开始预处理和分割...')
    for i in tqdm(range(len(ppg_data))):
        pid = patients[i]
        ppg = ppg_data[i]
        abp = abp_data[i]
        
        # 分割成10秒片段
        segments = segment_into_10s(ppg, abp, fs=args.fs, segment_size=args.segment_size)
        if not segments:
            continue
        
        for j, (ppg_seg, abp_seg) in enumerate(segments):
            total_segments += 1
            
            # 增强预处理
            result = enhanced_preprocess_segment(
                ppg_seg, abp_seg, 
                fs=args.fs,
                apply_quality_control=args.apply_quality_control,
                remove_baseline=args.remove_baseline,
                normalize=True
            )
            
            # 检查是否通过质量控制
            if not result['is_valid']:
                reason = result['reject_reason']
                reject_stats[reason] = reject_stats.get(reason, 0) + 1
                continue
            
            valid_segments += 1
            
            # 裁剪到目标长度
            ppg_crop = center_crop(result['ppg'], args.target_len)
            abp_crop = center_crop(result['abp'], args.target_len)
            
            # 生成多通道输入
            dynamic = create_multichannel_input(ppg_crop)
            
            # 计算血压标签
            sbp = result['sbp']
            dbp = result['dbp']
            bp_label = compute_bp_label(sbp, dbp)
            
            # 生成片段ID
            seg_id = f"{pid}_{i}_{j}"
            
            # 根据患者分配到训练集或验证集
            target_data = train_data if pid in train_pat_set else val_data
            
            target_data['dynamic'].append(dynamic)
            target_data['abp'].append(abp_crop)
            target_data['sbp'].append(sbp)
            target_data['dbp'].append(dbp)
            target_data['bp_label'].append(bp_label)
            target_data['patient_ids'].append(pid.encode('ascii', 'ignore'))
            target_data['segment_ids'].append(seg_id.encode('ascii', 'ignore'))
    
    # 打印统计信息
    print(f'\n=== 预处理统计 ===')
    print(f'总片段数: {total_segments}')
    print(f'有效片段: {valid_segments} ({valid_segments/total_segments*100:.1f}%)')
    print(f'拒绝片段: {total_segments - valid_segments} ({(total_segments-valid_segments)/total_segments*100:.1f}%)')
    
    if reject_stats:
        print(f'\n拒绝原因分布:')
        for reason, count in sorted(reject_stats.items(), key=lambda x: x[1], reverse=True):
            print(f'  - {reason}: {count} ({count/(total_segments-valid_segments)*100:.1f}%)')
    
    # 转换为numpy数组
    def to_np(lst, dtype=None):
        if len(lst) == 0:
            return np.empty((0,), dtype=dtype) if dtype is not None else np.empty((0,))
        arr = np.array(lst)
        if dtype is not None:
            return arr.astype(dtype)
        return arr
    
    train_data_np = {
        'dynamic': to_np(train_data['dynamic'], dtype=np.float32),
        'abp': to_np(train_data['abp'], dtype=np.float32),
        'sbp': to_np(train_data['sbp'], dtype=np.float32),
        'dbp': to_np(train_data['dbp'], dtype=np.float32),
        'bp_label': to_np(train_data['bp_label'], dtype=np.int32),
        'patient_ids': to_np(train_data['patient_ids']),
        'segment_ids': to_np(train_data['segment_ids']),
    }
    
    val_data_np = {
        'dynamic': to_np(val_data['dynamic'], dtype=np.float32),
        'abp': to_np(val_data['abp'], dtype=np.float32),
        'sbp': to_np(val_data['sbp'], dtype=np.float32),
        'dbp': to_np(val_data['dbp'], dtype=np.float32),
        'bp_label': to_np(val_data['bp_label'], dtype=np.int32),
        'patient_ids': to_np(val_data['patient_ids']),
        'segment_ids': to_np(val_data['segment_ids']),
    }
    
    # 保存数据
    out_train = os.path.join(args.output_dir, 'train_10s_enhanced.h5')
    out_val = os.path.join(args.output_dir, 'test_10s_enhanced.h5')
    
    print(f'\n保存训练集到 {out_train} ({len(train_data_np["abp"])} 样本)')
    save_split_h5(out_train, train_data_np)
    
    print(f'保存验证集到 {out_val} ({len(val_data_np["abp"])} 样本)')
    save_split_h5(out_val, val_data_np)
    
    # 打印数据集统计
    print(f'\n=== 数据集统计 ===')
    print(f'训练集: {len(train_data_np["abp"])} 样本')
    print(f'验证集: {len(val_data_np["abp"])} 样本')
    
    # 血压标签分布
    for split_name, data in [('训练集', train_data_np), ('验证集', val_data_np)]:
        if len(data['bp_label']) > 0:
            labels, counts = np.unique(data['bp_label'], return_counts=True)
            print(f'\n{split_name}血压标签分布:')
            label_names = {1: '正常', 2: '高血压', 3: '低血压'}
            for label, count in zip(labels, counts):
                print(f'  {label_names.get(label, "未知")}: {count} ({count/len(data["bp_label"])*100:.1f}%)')
    
    print('\n完成!')


if __name__ == '__main__':
    main()
