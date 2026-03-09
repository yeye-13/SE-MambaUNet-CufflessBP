"""
测试带通滤波对ABP信号的影响
"""
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """带通滤波"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

# 读取UCI数据
data_file = r'F:\BP_ABP\dataset\UCI_raw\Part_1.mat'
with h5py.File(data_file, 'r') as f:
    record_ref = f['Part_1'][0, 0]
    record = f[record_ref][:]
    if record.shape[0] < record.shape[1]:
        record = record.T
    
    abp_original = record[:, 1]

# 取前10秒
fs = 125
abp_10s = abp_original[:1250]

print("=" * 60)
print("原始ABP信号（10秒）")
print("=" * 60)
print(f"范围: [{abp_10s.min():.2f}, {abp_10s.max():.2f}]")
print(f"均值: {abp_10s.mean():.2f}")
print(f"标准差: {abp_10s.std():.2f}")

# 提取原始SBP/DBP
peaks, _ = find_peaks(abp_10s, distance=50)
valleys, _ = find_peaks(-abp_10s, distance=50)
if len(peaks) > 0 and len(valleys) > 0:
    sbp_orig = np.median(abp_10s[peaks])
    dbp_orig = np.median(abp_10s[valleys])
    print(f"原始SBP: {sbp_orig:.2f} mmHg")
    print(f"原始DBP: {dbp_orig:.2f} mmHg")
    print(f"原始PP: {sbp_orig - dbp_orig:.2f} mmHg")

# 应用带通滤波
abp_filtered = butter_bandpass_filter(abp_10s, lowcut=0.5, highcut=8, fs=fs, order=4)

print("\n" + "=" * 60)
print("带通滤波后的ABP信号")
print("=" * 60)
print(f"范围: [{abp_filtered.min():.2f}, {abp_filtered.max():.2f}]")
print(f"均值: {abp_filtered.mean():.2f}")
print(f"标准差: {abp_filtered.std():.2f}")

# 提取滤波后的SBP/DBP
peaks_f, _ = find_peaks(abp_filtered, distance=50)
valleys_f, _ = find_peaks(-abp_filtered, distance=50)
if len(peaks_f) > 0 and len(valleys_f) > 0:
    sbp_filt = np.median(abp_filtered[peaks_f])
    dbp_filt = np.median(abp_filtered[valleys_f])
    print(f"滤波后SBP: {sbp_filt:.2f}")
    print(f"滤波后DBP: {dbp_filt:.2f} ⚠️ 负值！")
    print(f"滤波后PP: {sbp_filt - dbp_filt:.2f}")

print("\n" + "=" * 60)
print("结论")
print("=" * 60)
print("带通滤波去除了直流分量（DC），导致信号中心化到0附近")
print("这使得峰值变成正值，谷值变成负值")
print("因此，从滤波后的信号提取的DBP会是负值！")
print("\n解决方案：")
print("1. 从原始信号（滤波前）提取SBP/DBP标签")
print("2. 或者，保存滤波前后的偏移量，用于还原真实血压值")
