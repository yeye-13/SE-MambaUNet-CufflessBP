"""
UCI数据集自定义处理脚本
按照论文方法处理UCI数据集，生成符合项目要求的数据格式

处理流程：
1. 读取UCI原始数据（Part_1.mat ~ Part_4.mat）
2. 带通滤波（0.5-8 Hz）
3. 10秒非重叠分段（1250个采样点 @ 125Hz）
4. 互相关对齐消除相位差
5. ===== 质量控制（可选） =====
6. 心率范围检查（35-140 BPM）
7. 基线漂移去除
8. 畸变信号检测
9. ===== 继续处理 =====
10. 截取1024个数据点
11. 生成多通道输入 [PPG, VPG, APG]
12. 按Part划分训练/验证/测试集
"""

import os
import argparse
import h5py
import numpy as np
import mat73
from tqdm import tqdm
from scipy.signal import correlate, butter, filtfilt

# 导入质量控制函数
try:
    from utils.enhanced_preprocess import (
        remove_baseline_wander,
        check_heart_rate,
        detect_distorted_signal,
        detect_peaks_valleys
    )
    QUALITY_CONTROL_AVAILABLE = True
except ImportError:
    print("⚠ 警告: 无法导入质量控制函数，将跳过质量控制步骤")
    QUALITY_CONTROL_AVAILABLE = False
from sklearn.model_selection import train_test_split


def butter_bandpass_filter(data, lowcut=0.5, highcut=8, fs=125, order=4):
    """
    带通滤波器
    
    Args:
        data: 输入信号
        lowcut: 低频截止 (Hz)
        highcut: 高频截止 (Hz)
        fs: 采样频率 (Hz)
        order: 滤波器阶数
    
    Returns:
        滤波后的信号
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y


def cross_correlation_align(ppg, abp, fs=125, max_shift_sec=1.0):
    """
    使用互相关函数对齐PPG和ABP信号，消除相位差
    
    Args:
        ppg: PPG信号
        abp: ABP信号
        fs: 采样频率 (Hz)
        max_shift_sec: 最大允许偏移时间 (秒)
    
    Returns:
        aligned_ppg: 对齐后的PPG信号
        aligned_abp: 对齐后的ABP信号
        shift: 偏移量（样本数）
        is_valid: 是否有效（偏移量在合理范围内）
    """
    # 确保信号长度相同
    min_len = min(len(ppg), len(abp))
    ppg = ppg[:min_len]
    abp = abp[:min_len]
    
    # 计算互相关
    correlation = correlate(abp, ppg, mode='same')
    
    # 找到最大相关性对应的偏移量
    center = len(correlation) // 2
    max_shift_samples = int(max_shift_sec * fs)
    
    # 限制搜索范围在±max_shift_samples内
    search_start = max(0, center - max_shift_samples)
    search_end = min(len(correlation), center + max_shift_samples)
    
    # 在限制范围内找最大值
    local_corr = correlation[search_start:search_end]
    local_max_idx = np.argmax(local_corr)
    shift = local_max_idx + search_start - center
    
    # 根据偏移量对齐信号
    if shift > 0:
        # PPG需要向右移动（延迟）
        aligned_ppg = ppg[shift:]
        aligned_abp = abp[:-shift] if shift < len(abp) else abp
    elif shift < 0:
        # PPG需要向左移动（提前）
        aligned_ppg = ppg[:shift]
        aligned_abp = abp[-shift:]
    else:
        # 无需移动
        aligned_ppg = ppg
        aligned_abp = abp
    
    # 确保长度一致
    min_len = min(len(aligned_ppg), len(aligned_abp))
    aligned_ppg = aligned_ppg[:min_len]
    aligned_abp = aligned_abp[:min_len]
    
    # 检查是否有效（偏移量不能太大）
    is_valid = abs(shift) <= max_shift_samples
    
    return aligned_ppg, aligned_abp, shift, is_valid


def center_crop_to_1024(ppg, abp, target_len=1024, max_crop=226):
    """
    从中心裁剪到1024个数据点
    
    Args:
        ppg: PPG信号
        abp: ABP信号
        target_len: 目标长度（默认1024）
        max_crop: 最大允许裁剪的点数（默认226）
    
    Returns:
        cropped_ppg: 裁剪后的PPG
        cropped_abp: 裁剪后的ABP
        is_valid: 是否有效（裁剪量在合理范围内）
    """
    current_len = len(ppg)
    
    if current_len < target_len:
        # 信号太短，无效
        return None, None, False
    
    crop_amount = current_len - target_len
    
    # 检查裁剪量是否超过阈值
    if crop_amount > max_crop:
        # 需要裁剪太多，说明相位差过大或信号异常
        return None, None, False
    
    # 从中心裁剪
    start = crop_amount // 2
    end = start + target_len
    
    cropped_ppg = ppg[start:end]
    cropped_abp = abp[start:end]
    
    return cropped_ppg, cropped_abp, True


def generate_derivatives(signal):
    """
    生成信号的一阶和二阶导数
    
    Args:
        signal: 输入信号
    
    Returns:
        vpg: 一阶导数（速度容积脉搏波）
        apg: 二阶导数（加速度容积脉搏波）
    """
    vpg = np.gradient(signal)
    apg = np.gradient(vpg)
    return vpg, apg

# ===== 全局归一化参数 =====
# 基于生理学常识的ABP范围
ABP_MIN = 40.0   # mmHg - 最低舒张压（考虑极端情况）
ABP_MAX = 200.0  # mmHg - 最高收缩压（考虑极端情况）

def normalize_signal_zscore(signal):
    """Z-score归一化（用于PPG输入信号）"""
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

def normalize_abp_global(abp_signal):
    """
    全局Min-Max归一化ABP信号到[0, 1]
    
    使用固定的生理学范围，保留绝对血压信息
    
    Args:
        abp_signal: ABP信号（mmHg单位）
    
    Returns:
        归一化后的ABP信号 [0, 1]
    """
    return (abp_signal - ABP_MIN) / (ABP_MAX - ABP_MIN)

def denormalize_abp_global(abp_normalized):
    """
    反归一化ABP信号回mmHg
    
    Args:
        abp_normalized: 归一化的ABP信号 [0, 1]
    
    Returns:
        真实的ABP信号（mmHg单位）
    """
    return abp_normalized * (ABP_MAX - ABP_MIN) + ABP_MIN


def extract_sbp_dbp(abp_signal, fs=125):
    """
    从ABP信号中提取收缩压和舒张压
    
    Args:
        abp_signal: ABP信号
        fs: 采样频率
    
    Returns:
        sbp: 收缩压
        dbp: 舒张压
    """
    from scipy.signal import find_peaks
    
    # 找峰值（收缩压）
    peaks, _ = find_peaks(abp_signal, distance=int(fs*0.4))
    
    # 找谷值（舒张压）
    valleys, _ = find_peaks(-abp_signal, distance=int(fs*0.4))
    
    if len(peaks) == 0 or len(valleys) == 0:
        return None, None
    
    # 使用中位数更鲁棒
    sbp = np.median(abp_signal[peaks])
    dbp = np.median(abp_signal[valleys])
    
    return float(sbp), float(dbp)


def segment_10s_non_overlapping(ppg, abp, fs=125, segment_sec=10):
    """
    10秒非重叠分段
    
    Args:
        ppg: PPG信号
        abp: ABP信号
        fs: 采样频率 (Hz)
        segment_sec: 分段长度（秒）
    
    Returns:
        segments: 分段列表 [(ppg_seg, abp_seg), ...]
    """
    segment_len = fs * segment_sec  # 1250个采样点
    signal_len = min(len(ppg), len(abp))
    
    segments = []
    n_segments = signal_len // segment_len
    
    for i in range(n_segments):
        start = i * segment_len
        end = start + segment_len
        
        ppg_seg = ppg[start:end]
        abp_seg = abp[start:end]
        
        segments.append((ppg_seg, abp_seg))
    
    return segments


def process_single_segment(ppg_seg, abp_seg, fs=125, 
                           apply_filter=True,
                           apply_quality_control=False,
                           target_len=1024,
                           max_crop=226):
    """
    处理单个10秒片段
    
    处理流程：
    1. 从原始ABP提取真实血压标签（滤波前）
    2. 带通滤波
    3. 互相关对齐消除相位差
    4. 质量控制（可选）
    5. 中心裁剪到1024点
    6. 计算导数（VPG, APG）
    7. 独立归一化（PPG, VPG, APG分别归一化）
    8. 堆叠为3通道输入
    
    Args:
        ppg_seg: PPG片段（1250个点）
        abp_seg: ABP片段（1250个点）
        fs: 采样频率
        apply_filter: 是否应用带通滤波
        apply_quality_control: 是否应用质量控制（需要utils.enhanced_preprocess）
        target_len: 目标长度
        max_crop: 最大裁剪量
    
    Returns:
        result: 处理结果字典
    """
    result = {
        'dynamic': None,
        'abp': None,
        'sbp': None,
        'dbp': None,
        'is_valid': False,
        'reject_reason': None,
        'shift': 0
    }
    
    # ===== 步骤1: 从原始ABP提取真实血压标签（滤波前）=====
    sbp_original, dbp_original = extract_sbp_dbp(abp_seg, fs=fs)
    
    if sbp_original is None or dbp_original is None:
        result['reject_reason'] = 'Cannot extract BP values from original signal'
        return result
    
    # 保存原始血压值
    result['sbp'] = sbp_original
    result['dbp'] = dbp_original
    
    # ===== 步骤2: 带通滤波 =====
    if apply_filter:
        ppg_filtered = butter_bandpass_filter(ppg_seg, lowcut=0.5, highcut=8, fs=fs, order=4)
        abp_filtered = butter_bandpass_filter(abp_seg, lowcut=0.5, highcut=8, fs=fs, order=4)
    else:
        ppg_filtered = ppg_seg
        abp_filtered = abp_seg
    
    # ===== 步骤3: 互相关对齐消除相位差 =====
    ppg_aligned, abp_aligned, shift, align_valid = cross_correlation_align(
        ppg_filtered, abp_filtered, fs=fs, max_shift_sec=1.0
    )
    
    if not align_valid:
        result['reject_reason'] = 'Alignment shift too large'
        return result
    
    result['shift'] = shift
    
    # ===== 步骤4: 质量控制（可选）=====
    if apply_quality_control and QUALITY_CONTROL_AVAILABLE:
        # 4.1 心率范围检查
        if not check_heart_rate(ppg_aligned, fs, min_bpm=35, max_bpm=140):
            result['reject_reason'] = 'Heart rate out of range (35-140 BPM)'
            return result
        
        # 4.2 畸变信号检测
        if detect_distorted_signal(ppg_aligned, fs, p2p_std_th=30, amp_std_th=0.5):
            result['reject_reason'] = 'Distorted signal detected'
            return result
        
        # 4.3 基线漂移去除
        peaks, valleys = detect_peaks_valleys(ppg_aligned, fs)
        if len(valleys) >= 2:
            ppg_aligned = remove_baseline_wander(ppg_aligned, valleys, add_pts=True)
        # 如果谷值太少，不做基线去除（但不拒绝样本）
    
    # ===== 步骤5: 中心裁剪到1024个点 =====
    ppg_cropped, abp_cropped, crop_valid = center_crop_to_1024(
        ppg_aligned, abp_aligned, 
        target_len=target_len, 
        max_crop=max_crop
    )
    
    if not crop_valid:
        result['reject_reason'] = f'Crop amount exceeds {max_crop} samples'
        return result
    
    # ===== 步骤6: 计算导数（从滤波后的PPG）=====
    vpg_raw = np.gradient(ppg_cropped)
    apg_raw = np.gradient(vpg_raw)
    
    # ===== 步骤7: 独立归一化 =====
    # PPG使用逐样本Z-score归一化（消除个体差异）
    ppg_norm = normalize_signal_zscore(ppg_cropped)
    vpg_norm = normalize_signal_zscore(vpg_raw)
    apg_norm = normalize_signal_zscore(apg_raw)
    
    # ABP使用全局Min-Max归一化（保留绝对血压信息）
    abp_norm = normalize_abp_global(abp_cropped)
    
    # ===== 步骤8: 创建多通道输入 [PPG, VPG, APG] =====
    dynamic = np.stack([ppg_norm, vpg_norm, apg_norm], axis=0).astype(np.float32)
    
    result['dynamic'] = dynamic
    result['abp'] = abp_norm.astype(np.float32)
    result['is_valid'] = True
    
    return result


def load_uci_data(data_dir):
    """
    加载UCI数据集的4个Part
    
    Args:
        data_dir: UCI数据目录
    
    Returns:
        all_data: 所有数据的列表
    """
    import mat73
    
    all_data = []
    
    print("加载UCI数据集...")
    for part_idx in range(1, 5):
        part_name = f'Part_{part_idx}'
        file_path = os.path.join(data_dir, f'{part_name}.mat')
        
        if not os.path.exists(file_path):
            print(f"警告: {file_path} 不存在，跳过")
            continue
        
        print(f"  加载 {part_name}...")
        
        # 使用mat73读取MATLAB v7.3格式
        mat_data = mat73.loadmat(file_path)
        part_data = mat_data[part_name]
        
        n_records = len(part_data)
        print(f"    找到 {n_records} 条记录")
        
        for record_idx in range(n_records):
            record = part_data[record_idx]
            
            # UCI数据格式: record[0]是PPG, record[1]是ABP
            ppg = record[0]  # 第一行是PPG
            abp = record[1]  # 第二行是ABP
            
            all_data.append({
                'ppg': ppg,
                'abp': abp,
                'part': part_name,
                'record_idx': record_idx,
                'patient_id': f'{part_name}_{record_idx}'
            })
    
    print(f"总共加载 {len(all_data)} 条记录")
    return all_data


def _flush_buffer_to_temp(buffer, temp_file):
    """将缓冲区数据追加到临时HDF5文件"""
    if len(buffer['dynamic']) == 0:
        return
    
    # 转换为numpy数组
    dynamic_arr = np.array(buffer['dynamic'], dtype=np.float32)
    abp_arr = np.array(buffer['abp'], dtype=np.float32)
    sbp_arr = np.array(buffer['sbp'], dtype=np.float32)
    dbp_arr = np.array(buffer['dbp'], dtype=np.float32)
    patient_ids_arr = np.array(buffer['patient_ids'])
    segment_ids_arr = np.array(buffer['segment_ids'])
    
    # 追加到HDF5文件
    if os.path.exists(temp_file):
        # 文件已存在，追加数据
        with h5py.File(temp_file, 'a') as f:
            old_size = f['dynamic'].shape[0]
            new_size = old_size + len(dynamic_arr)
            
            # 扩展数据集
            f['dynamic'].resize((new_size, 3, 1024))
            f['abp'].resize((new_size, 1024))
            f['sbp'].resize((new_size,))
            f['dbp'].resize((new_size,))
            f['patient_ids'].resize((new_size,))
            f['segment_ids'].resize((new_size,))
            
            # 写入新数据
            f['dynamic'][old_size:new_size] = dynamic_arr
            f['abp'][old_size:new_size] = abp_arr
            f['sbp'][old_size:new_size] = sbp_arr
            f['dbp'][old_size:new_size] = dbp_arr
            f['patient_ids'][old_size:new_size] = patient_ids_arr
            f['segment_ids'][old_size:new_size] = segment_ids_arr
    else:
        # 创建新文件
        with h5py.File(temp_file, 'w') as f:
            f.create_dataset('dynamic', data=dynamic_arr, maxshape=(None, 3, 1024), 
                           compression='gzip', compression_opts=9)
            f.create_dataset('abp', data=abp_arr, maxshape=(None, 1024), 
                           compression='gzip', compression_opts=9)
            f.create_dataset('sbp', data=sbp_arr, maxshape=(None,))
            f.create_dataset('dbp', data=dbp_arr, maxshape=(None,))
            f.create_dataset('patient_ids', data=patient_ids_arr, maxshape=(None,))
            f.create_dataset('segment_ids', data=segment_ids_arr, maxshape=(None,))
    
    # 清理内存
    del dynamic_arr, abp_arr, sbp_arr, dbp_arr, patient_ids_arr, segment_ids_arr


def process_uci_dataset(data_dir, output_dir, fs=125, 
                        apply_quality_control=False,
                        train_parts=['Part_1', 'Part_2'],
                        val_parts=['Part_3'],
                        test_parts=['Part_4']):
    """
    处理完整的UCI数据集
    
    Args:
        data_dir: UCI原始数据目录
        output_dir: 输出目录
        fs: 采样频率
        apply_quality_control: 是否应用质量控制
        train_parts: 训练集Part列表
        val_parts: 验证集Part列表
        test_parts: 测试集Part列表
    """
    # 加载数据
    all_data = load_uci_data(data_dir)
    
    # 打印质量控制状态
    if apply_quality_control:
        if QUALITY_CONTROL_AVAILABLE:
            print("✓ 质量控制已启用")
            print("  - 心率范围检查: 35-140 BPM")
            print("  - 基线漂移去除: 三次样条插值")
            print("  - 畸变信号检测: p2p_std<30, amp_std<0.5")
        else:
            print("⚠ 警告: 质量控制已请求但不可用（缺少依赖）")
            apply_quality_control = False
    else:
        print("ℹ 质量控制未启用（使用 --apply_quality_control 启用）")
    
    # 初始化临时存储（使用较小的缓冲区）
    buffer_size = 5000  # 减小缓冲区大小
    splits = {
        'train': {'dynamic': [], 'abp': [], 'sbp': [], 'dbp': [], 
                  'patient_ids': [], 'segment_ids': [], 'count': 0},
        'val': {'dynamic': [], 'abp': [], 'sbp': [], 'dbp': [], 
                'patient_ids': [], 'segment_ids': [], 'count': 0},
        'test': {'dynamic': [], 'abp': [], 'sbp': [], 'dbp': [], 
                 'patient_ids': [], 'segment_ids': [], 'count': 0}
    }
    
    # 统计信息
    stats = {
        'total_records': len(all_data),
        'total_segments': 0,
        'valid_segments': 0,
        'reject_reasons': {},
        'shift_distribution': []
    }
    
    # 创建临时HDF5文件用于增量写入
    temp_files = {}
    for split_name in ['train', 'val', 'test']:
        temp_file = os.path.join(output_dir, f'{split_name}_uci_custom_temp.h5')
        temp_files[split_name] = temp_file
    
    print("\n开始处理数据...")
    for data_item in tqdm(all_data):
        ppg = data_item['ppg']
        abp = data_item['abp']
        part = data_item['part']
        patient_id = data_item['patient_id']
        
        # 确定属于哪个split
        if part in train_parts:
            split_name = 'train'
        elif part in val_parts:
            split_name = 'val'
        elif part in test_parts:
            split_name = 'test'
        else:
            continue
        
        # 10秒非重叠分段
        segments = segment_10s_non_overlapping(ppg, abp, fs=fs, segment_sec=10)
        
        for seg_idx, (ppg_seg, abp_seg) in enumerate(segments):
            stats['total_segments'] += 1
            
            # 处理单个片段（带质量控制选项）
            result = process_single_segment(
                ppg_seg, abp_seg, fs=fs,
                apply_filter=True,
                apply_quality_control=apply_quality_control,
                target_len=1024,
                max_crop=226
            )
            
            if not result['is_valid']:
                reason = result['reject_reason']
                stats['reject_reasons'][reason] = stats['reject_reasons'].get(reason, 0) + 1
                continue
            
            stats['valid_segments'] += 1
            stats['shift_distribution'].append(result['shift'])
            
            # 添加到对应的split缓冲区
            segment_id = f"{patient_id}_seg{seg_idx}"
            splits[split_name]['dynamic'].append(result['dynamic'])
            splits[split_name]['abp'].append(result['abp'])
            splits[split_name]['sbp'].append(result['sbp'])
            splits[split_name]['dbp'].append(result['dbp'])
            splits[split_name]['patient_ids'].append(patient_id.encode('ascii'))
            splits[split_name]['segment_ids'].append(segment_id.encode('ascii'))
            
            # 当缓冲区满时，写入临时文件并清空缓冲区
            if len(splits[split_name]['dynamic']) >= buffer_size:
                _flush_buffer_to_temp(splits[split_name], temp_files[split_name])
                # 清空缓冲区
                for key in ['dynamic', 'abp', 'sbp', 'dbp', 'patient_ids', 'segment_ids']:
                    splits[split_name][key] = []
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("处理统计")
    print("=" * 60)
    print(f"总记录数: {stats['total_records']}")
    print(f"总片段数: {stats['total_segments']}")
    print(f"有效片段: {stats['valid_segments']} ({stats['valid_segments']/stats['total_segments']*100:.1f}%)")
    print(f"拒绝片段: {stats['total_segments'] - stats['valid_segments']} ({(stats['total_segments']-stats['valid_segments'])/stats['total_segments']*100:.1f}%)")
    
    if stats['reject_reasons']:
        print("\n拒绝原因分布:")
        for reason, count in sorted(stats['reject_reasons'].items(), key=lambda x: x[1], reverse=True):
            print(f"  - {reason}: {count} ({count/(stats['total_segments']-stats['valid_segments'])*100:.1f}%)")
    
    if stats['shift_distribution']:
        shifts = np.array(stats['shift_distribution'])
        print(f"\n相位差分布:")
        print(f"  均值: {np.mean(shifts):.1f} 样本")
        print(f"  标准差: {np.std(shifts):.1f} 样本")
        print(f"  范围: [{np.min(shifts)}, {np.max(shifts)}] 样本")
    
    # 刷新剩余缓冲区数据到临时文件
    print("\n正在保存剩余数据...")
    for split_name in ['train', 'val', 'test']:
        if len(splits[split_name]['dynamic']) > 0:
            _flush_buffer_to_temp(splits[split_name], temp_files[split_name])
    
    # 将临时文件重命名为最终文件
    os.makedirs(output_dir, exist_ok=True)
    
    for split_name in ['train', 'val', 'test']:
        temp_file = temp_files[split_name]
        output_file = os.path.join(output_dir, f'{split_name}_uci_custom.h5')
        
        if not os.path.exists(temp_file):
            print(f"\n警告: {split_name} 集为空，跳过保存")
            continue
        
        # 重命名临时文件为最终文件
        if os.path.exists(output_file):
            os.remove(output_file)
        os.rename(temp_file, output_file)
        
        # 添加归一化元数据
        with h5py.File(output_file, 'a') as f:
            # 保存归一化参数作为属性
            f.attrs['abp_min'] = ABP_MIN
            f.attrs['abp_max'] = ABP_MAX
            f.attrs['abp_normalization'] = 'global_minmax'
            f.attrs['ppg_normalization'] = 'per_sample_zscore'
            f.attrs['description'] = 'UCI dataset with global ABP normalization'
        
        # 打印数据集统计
        with h5py.File(output_file, 'r') as f:
            n_samples = f['dynamic'].shape[0]
            print(f"\n保存 {split_name} 集到 {output_file} ({n_samples} 样本)")
            print(f"  形状: dynamic={f['dynamic'].shape}, abp={f['abp'].shape}")
            print(f"  SBP范围: [{f['sbp'][:].min():.1f}, {f['sbp'][:].max():.1f}] mmHg")
            print(f"  DBP范围: [{f['dbp'][:].min():.1f}, {f['dbp'][:].max():.1f}] mmHg")
            
            # 打印归一化后的ABP范围
            abp_norm_min = f['abp'][:].min()
            abp_norm_max = f['abp'][:].max()
            print(f"  ABP归一化范围: [{abp_norm_min:.3f}, {abp_norm_max:.3f}]")
            print(f"  归一化参数: ABP_MIN={ABP_MIN}, ABP_MAX={ABP_MAX}")
    
    print("\n处理完成!")
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='UCI数据集自定义处理脚本'
    )
    parser.add_argument('--data_dir', type=str,
                        default=r'F:\BP_ABP\dataset\UCI_raw',
                        help='UCI原始数据目录（包含Part_1.mat ~ Part_4.mat）')
    parser.add_argument('--output_dir', type=str,
                        default=r'F:\BP_ABP\dataset',
                        help='输出目录')
    parser.add_argument('--fs', type=int, default=125,
                        help='采样频率 (Hz)')
    parser.add_argument('--train_parts', nargs='+',
                        default=['Part_1', 'Part_2'],
                        help='训练集Part列表')
    parser.add_argument('--val_parts', nargs='+',
                        default=['Part_3'],
                        help='验证集Part列表')
    parser.add_argument('--test_parts', nargs='+',
                        default=['Part_4'],
                        help='测试集Part列表')
    parser.add_argument('--apply_quality_control', action='store_true',
                        default=True,
                        help='是否应用质量控制（心率检查、基线去除、畸变检测）')
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not os.path.exists(args.data_dir):
        print(f"错误: 数据目录不存在: {args.data_dir}")
        print("请确保UCI数据集的Part_1.mat ~ Part_4.mat文件在该目录下")
        return
    
    # 处理数据集
    stats = process_uci_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        fs=args.fs,
        apply_quality_control=args.apply_quality_control,
        train_parts=args.train_parts,
        val_parts=args.val_parts,
        test_parts=args.test_parts
    )
    
    # 保存统计信息
    stats_file = os.path.join(args.output_dir, 'processing_stats.txt')
    with open(stats_file, 'w') as f:
        f.write("UCI数据集处理统计\n")
        f.write("=" * 60 + "\n")
        f.write(f"总记录数: {stats['total_records']}\n")
        f.write(f"总片段数: {stats['total_segments']}\n")
        f.write(f"有效片段: {stats['valid_segments']}\n")
        f.write(f"拒绝片段: {stats['total_segments'] - stats['valid_segments']}\n")
        f.write("\n拒绝原因:\n")
        for reason, count in stats['reject_reasons'].items():
            f.write(f"  {reason}: {count}\n")
    
    print(f"\n统计信息已保存到: {stats_file}")


if __name__ == '__main__':
    main()
