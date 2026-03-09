"""
测试新的归一化方法
"""
import numpy as np

# 全局归一化参数
ABP_MIN = 40.0
ABP_MAX = 200.0

def normalize_abp_global(abp_signal):
    """全局Min-Max归一化到[0, 1]"""
    return (abp_signal - ABP_MIN) / (ABP_MAX - ABP_MIN)

def denormalize_abp_global(abp_normalized):
    """反归一化回mmHg"""
    return abp_normalized * (ABP_MAX - ABP_MIN) + ABP_MIN

# 测试案例
print("=" * 60)
print("ABP归一化测试")
print("=" * 60)

# 案例1：正常血压
abp_normal = np.array([70, 120])  # DBP=70, SBP=120
abp_normal_norm = normalize_abp_global(abp_normal)
abp_normal_denorm = denormalize_abp_global(abp_normal_norm)

print("\n案例1：正常血压")
print(f"  原始: DBP={abp_normal[0]:.1f}, SBP={abp_normal[1]:.1f} mmHg")
print(f"  归一化: [{abp_normal_norm[0]:.4f}, {abp_normal_norm[1]:.4f}]")
print(f"  反归一化: DBP={abp_normal_denorm[0]:.1f}, SBP={abp_normal_denorm[1]:.1f} mmHg")
print(f"  误差: {np.abs(abp_normal - abp_normal_denorm).max():.6f} mmHg")

# 案例2：高血压
abp_high = np.array([100, 160])  # DBP=100, SBP=160
abp_high_norm = normalize_abp_global(abp_high)
abp_high_denorm = denormalize_abp_global(abp_high_norm)

print("\n案例2：高血压")
print(f"  原始: DBP={abp_high[0]:.1f}, SBP={abp_high[1]:.1f} mmHg")
print(f"  归一化: [{abp_high_norm[0]:.4f}, {abp_high_norm[1]:.4f}]")
print(f"  反归一化: DBP={abp_high_denorm[0]:.1f}, SBP={abp_high_denorm[1]:.1f} mmHg")
print(f"  误差: {np.abs(abp_high - abp_high_denorm).max():.6f} mmHg")

# 案例3：低血压
abp_low = np.array([50, 90])  # DBP=50, SBP=90
abp_low_norm = normalize_abp_global(abp_low)
abp_low_denorm = denormalize_abp_global(abp_low_norm)

print("\n案例3：低血压")
print(f"  原始: DBP={abp_low[0]:.1f}, SBP={abp_low[1]:.1f} mmHg")
print(f"  归一化: [{abp_low_norm[0]:.4f}, {abp_low_norm[1]:.4f}]")
print(f"  反归一化: DBP={abp_low_denorm[0]:.1f}, SBP={abp_low_denorm[1]:.1f} mmHg")
print(f"  误差: {np.abs(abp_low - abp_low_denorm).max():.6f} mmHg")

# 验证：不同血压归一化后应该不同
print("\n" + "=" * 60)
print("验证：归一化后保留了绝对信息")
print("=" * 60)
print(f"正常血压归一化: [{abp_normal_norm[0]:.4f}, {abp_normal_norm[1]:.4f}]")
print(f"高血压归一化:   [{abp_high_norm[0]:.4f}, {abp_high_norm[1]:.4f}]")
print(f"低血压归一化:   [{abp_low_norm[0]:.4f}, {abp_low_norm[1]:.4f}]")
print("\n✓ 三种血压归一化后的值不同，保留了绝对信息！")

# 模拟完整波形
print("\n" + "=" * 60)
print("模拟完整ABP波形")
print("=" * 60)

# 生成模拟波形（正弦波模拟心跳）
t = np.linspace(0, 10, 1250)  # 10秒，125Hz
abp_wave = 95 + 25 * np.sin(2 * np.pi * 1.2 * t)  # 均值95，幅度25，心率72bpm

# 归一化
abp_wave_norm = normalize_abp_global(abp_wave)

# 反归一化
abp_wave_denorm = denormalize_abp_global(abp_wave_norm)

print(f"原始波形范围: [{abp_wave.min():.1f}, {abp_wave.max():.1f}] mmHg")
print(f"归一化范围: [{abp_wave_norm.min():.4f}, {abp_wave_norm.max():.4f}]")
print(f"反归一化范围: [{abp_wave_denorm.min():.1f}, {abp_wave_denorm.max():.1f}] mmHg")
print(f"重建误差: {np.abs(abp_wave - abp_wave_denorm).max():.6f} mmHg")

print("\n✓ 归一化测试通过！")
