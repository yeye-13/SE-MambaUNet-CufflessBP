"""
增强的预处理模块
整合了标准数据处理流程中的关键质量控制步骤
"""

import numpy as np
from scipy.signal import find_peaks, butter, filtfilt
from scipy.interpolate import CubicSpline
from scipy.stats import skew, kurtosis
import math


def butter_bandpass_filter(data, lowcut=0.5, highcut=8, fs=125, order=4):
    """
    带通滤波器
    
    Args:
        data: 输入信号
        lowcut: 低频截止频率 (Hz)
        highcut: 高频截止频率 (Hz)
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


def normalize_minmax(signal):
    """Min-max归一化到[0, 1]"""
    return (signal - signal.min()) / (signal.max() - signal.min() + 1e-10)


def remove_baseline_wander(ppg, valleys, add_pts=True):
    """
    使用三次样条插值去除基线漂移
    
    Args:
        ppg: PPG信号
        valleys: 谷值索引
        add_pts: 是否在首尾添加点以覆盖整个信号
    
    Returns:
        去除基线漂移后的信号
    """
    if len(valleys) < 2:
        return ppg  # 谷值太少，无法插值
    
    rollingmin_idx = valleys
    rollingmin = ppg[valleys]
    
    mean = np.mean(rollingmin)
    
    if add_pts:
        dist = np.median(np.diff(rollingmin_idx))
        med = np.median(rollingmin)
        
        # 在开头添加点
        add_pts_head = math.ceil(rollingmin_idx[0] / dist)
        head_d = [rollingmin_idx[0] - i * dist for i in reversed(range(1, add_pts_head + 1))]
        head_m = [med] * add_pts_head
        
        # 在结尾添加点
        add_pts_tail = math.ceil((len(ppg) - rollingmin_idx[-1]) / dist)
        tail_d = [rollingmin_idx[-1] + i * dist for i in range(1, add_pts_tail + 1)]
        tail_m = [med] * add_pts_tail
        
        rollingmin_idx = np.concatenate((head_d, rollingmin_idx, tail_d))
        rollingmin = np.concatenate((head_m, rollingmin, tail_m))
    
    # 三次样条插值
    cs = CubicSpline(rollingmin_idx, rollingmin)
    baseline = cs(np.arange(len(ppg)))
    
    # 减去基线（保持均值）
    rem_line = ppg - (baseline - mean)
    
    return rem_line


def detect_peaks_valleys(signal, fs=125, min_distance=None):
    """
    检测信号的峰值和谷值
    
    Args:
        signal: 输入信号
        fs: 采样频率
        min_distance: 峰值之间的最小距离（样本数）
    
    Returns:
        peaks: 峰值索引
        valleys: 谷值索引
    """
    if min_distance is None:
        # 默认最小距离对应140 BPM
        min_distance = int(fs * 60 / 140)
    
    peaks, _ = find_peaks(signal, distance=min_distance, prominence=0.1)
    valleys, _ = find_peaks(-signal, distance=min_distance, prominence=0.1)
    
    return peaks, valleys


def check_heart_rate(signal, fs=125, min_bpm=35, max_bpm=140):
    """
    检查心率是否在正常范围内
    
    Args:
        signal: PPG或ABP信号
        fs: 采样频率
        min_bpm: 最小心率 (BPM)
        max_bpm: 最大心率 (BPM)
    
    Returns:
        bool: True表示心率正常，False表示异常
    """
    peaks, _ = detect_peaks_valleys(signal, fs)
    
    if len(peaks) < 2:
        return False
    
    # 计算峰峰间距
    p2p_intervals = np.diff(peaks)
    median_interval = np.median(p2p_intervals)
    
    # 转换为BPM
    bpm = 60 * fs / median_interval
    
    return min_bpm <= bpm <= max_bpm


def detect_distorted_signal(signal, fs=125, p2p_std_th=30, amp_std_th=0.5):
    """
    检测畸变信号
    
    Args:
        signal: PPG信号
        fs: 采样频率
        p2p_std_th: 峰峰间距标准差阈值
        amp_std_th: 峰值幅度标准差阈值
    
    Returns:
        bool: True表示信号畸变，False表示正常
    """
    peaks, valleys = detect_peaks_valleys(signal, fs)
    
    if len(peaks) < 2 or len(valleys) < 2:
        return True  # 峰谷太少，标记为畸变
    
    # 检查峰峰间距的标准差
    p2p_intervals = np.diff(peaks)
    p2p_std = np.std(p2p_intervals)
    
    if p2p_std > p2p_std_th:
        return True
    
    # 检查峰值幅度的标准差
    peak_amplitudes = signal[peaks]
    amp_std = np.std(peak_amplitudes)
    
    if amp_std > amp_std_th:
        return True
    
    return False


def check_blood_pressure_range(sbp, dbp, max_sbp=220, min_dbp=30, min_pulse_pressure=10):
    """
    检查血压值是否在正常范围内
    
    Args:
        sbp: 收缩压
        dbp: 舒张压
        max_sbp: 最大收缩压
        min_dbp: 最小舒张压
        min_pulse_pressure: 最小脉压
    
    Returns:
        bool: True表示正常，False表示异常
    """
    if sbp > max_sbp:
        return False
    if dbp < min_dbp:
        return False
    if (sbp - dbp) < min_pulse_pressure:
        return False
    return True


def extract_sbp_dbp_robust(abp_signal, fs=125):
    """
    鲁棒地提取收缩压和舒张压
    
    Args:
        abp_signal: ABP信号
        fs: 采样频率
    
    Returns:
        sbp: 收缩压（使用中位数）
        dbp: 舒张压（使用中位数）
    """
    peaks, valleys = detect_peaks_valleys(abp_signal, fs)
    
    if len(peaks) == 0 or len(valleys) == 0:
        return None, None
    
    # 使用中位数而不是均值，更鲁棒
    sbp = np.median(abp_signal[peaks])
    dbp = np.median(abp_signal[valleys])
    
    return float(sbp), float(dbp)


def enhanced_preprocess_segment(ppg, abp, fs=125, 
                                 apply_quality_control=True,
                                 remove_baseline=True,
                                 normalize=True):
    """
    增强的单片段预处理流程
    
    Args:
        ppg: PPG信号
        abp: ABP信号
        fs: 采样频率
        apply_quality_control: 是否应用质量控制
        remove_baseline: 是否去除基线漂移
        normalize: 是否归一化
    
    Returns:
        dict: 包含处理后的信号和质量标志
            - 'ppg': 处理后的PPG
            - 'abp': 处理后的ABP
            - 'sbp': 收缩压
            - 'dbp': 舒张压
            - 'is_valid': 是否通过质量控制
            - 'reject_reason': 拒绝原因（如果被拒绝）
    """
    result = {
        'ppg': None,
        'abp': None,
        'sbp': None,
        'dbp': None,
        'is_valid': True,
        'reject_reason': None
    }
    
    # 1. 带通滤波
    ppg_filtered = butter_bandpass_filter(ppg, lowcut=0.5, highcut=8, fs=fs, order=4)
    abp_filtered = butter_bandpass_filter(abp, lowcut=0.5, highcut=8, fs=fs, order=4)
    
    # 2. 质量控制（如果启用）
    if apply_quality_control:
        # 2.1 检查PPG心率
        if not check_heart_rate(ppg_filtered, fs, min_bpm=35, max_bpm=140):
            result['is_valid'] = False
            result['reject_reason'] = 'PPG heart rate out of range'
            return result
        
        # 2.2 检查ABP心率
        if not check_heart_rate(abp_filtered, fs, min_bpm=35, max_bpm=140):
            result['is_valid'] = False
            result['reject_reason'] = 'ABP heart rate out of range'
            return result
        
        # 2.3 检测PPG畸变
        if detect_distorted_signal(ppg_filtered, fs):
            result['is_valid'] = False
            result['reject_reason'] = 'PPG signal distorted'
            return result
        
        # 2.4 提取血压值并检查范围
        sbp, dbp = extract_sbp_dbp_robust(abp_filtered, fs)
        if sbp is None or dbp is None:
            result['is_valid'] = False
            result['reject_reason'] = 'Cannot extract BP values'
            return result
        
        if not check_blood_pressure_range(sbp, dbp):
            result['is_valid'] = False
            result['reject_reason'] = 'BP values out of range'
            return result
        
        result['sbp'] = sbp
        result['dbp'] = dbp
    else:
        # 不做质量控制，直接提取血压值
        sbp, dbp = extract_sbp_dbp_robust(abp_filtered, fs)
        result['sbp'] = sbp if sbp is not None else 0.0
        result['dbp'] = dbp if dbp is not None else 0.0
    
    # 3. 去除基线漂移（如果启用）
    if remove_baseline:
        peaks, valleys = detect_peaks_valleys(ppg_filtered, fs)
        if len(valleys) >= 2:
            ppg_filtered = remove_baseline_wander(ppg_filtered, valleys, add_pts=True)
    
    # 4. 归一化（如果启用）
    if normalize:
        ppg_filtered = normalize_minmax(ppg_filtered)
        abp_filtered = normalize_minmax(abp_filtered)
    
    result['ppg'] = ppg_filtered
    result['abp'] = abp_filtered
    
    return result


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


def create_multichannel_input(ppg, normalize_derivatives=True):
    """
    创建多通道输入 [PPG, VPG, APG]
    
    Args:
        ppg: PPG信号
        normalize_derivatives: 是否归一化导数
    
    Returns:
        multichannel: (3, L) 的多通道信号
    """
    vpg, apg = generate_derivatives(ppg)
    
    if normalize_derivatives:
        vpg = normalize_minmax(vpg)
        apg = normalize_minmax(apg)
    
    return np.stack([ppg, vpg, apg], axis=0).astype(np.float32)


# ============ 批量处理函数 ============

def batch_preprocess_with_quality_control(ppg_list, abp_list, fs=125, 
                                          verbose=True):
    """
    批量预处理并进行质量控制
    
    Args:
        ppg_list: PPG信号列表
        abp_list: ABP信号列表
        fs: 采样频率
        verbose: 是否打印统计信息
    
    Returns:
        valid_data: 通过质量控制的数据列表
        stats: 统计信息字典
    """
    valid_data = []
    reject_reasons = {}
    
    for i, (ppg, abp) in enumerate(zip(ppg_list, abp_list)):
        result = enhanced_preprocess_segment(
            ppg, abp, fs=fs,
            apply_quality_control=True,
            remove_baseline=True,
            normalize=True
        )
        
        if result['is_valid']:
            # 生成多通道输入
            dynamic = create_multichannel_input(result['ppg'])
            valid_data.append({
                'dynamic': dynamic,
                'abp': result['abp'],
                'sbp': result['sbp'],
                'dbp': result['dbp'],
                'original_idx': i
            })
        else:
            reason = result['reject_reason']
            reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
    
    stats = {
        'total': len(ppg_list),
        'valid': len(valid_data),
        'rejected': len(ppg_list) - len(valid_data),
        'rejection_rate': (len(ppg_list) - len(valid_data)) / len(ppg_list) * 100,
        'reject_reasons': reject_reasons
    }
    
    if verbose:
        print(f"\n=== 预处理统计 ===")
        print(f"总样本数: {stats['total']}")
        print(f"有效样本: {stats['valid']} ({stats['valid']/stats['total']*100:.1f}%)")
        print(f"拒绝样本: {stats['rejected']} ({stats['rejection_rate']:.1f}%)")
        print(f"\n拒绝原因分布:")
        for reason, count in reject_reasons.items():
            print(f"  - {reason}: {count} ({count/stats['rejected']*100:.1f}%)")
    
    return valid_data, stats


if __name__ == "__main__":
    # 测试代码
    print("增强预处理模块测试")
    
    # 生成测试信号
    fs = 125
    t = np.linspace(0, 10, fs * 10)
    
    # 模拟PPG信号（心率60 BPM）
    ppg = np.sin(2 * np.pi * 1.0 * t) + 0.1 * np.random.randn(len(t))
    
    # 模拟ABP信号
    abp = 80 + 40 * np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.random.randn(len(t))
    
    # 测试预处理
    result = enhanced_preprocess_segment(ppg, abp, fs=fs)
    
    print(f"\n处理结果:")
    print(f"  是否有效: {result['is_valid']}")
    print(f"  收缩压: {result['sbp']:.1f} mmHg")
    print(f"  舒张压: {result['dbp']:.1f} mmHg")
    
    if result['is_valid']:
        # 生成多通道输入
        dynamic = create_multichannel_input(result['ppg'])
        print(f"  多通道输入形状: {dynamic.shape}")
