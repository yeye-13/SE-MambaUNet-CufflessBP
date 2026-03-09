# 血压标签提取问题修复说明

## 问题描述

处理后的数据集显示：
- **SBP范围**: [0.2, 96.5] 
- **DBP范围**: [-61.1, 2.9] ⚠️ **出现负值！**

这是不合理的，因为舒张压（DBP）不应该是负值。

## 问题根源

### 原因分析

1. **UCI原始数据的ABP信号是真实mmHg值**
   - 范围：50-160 mmHg
   - 正常SBP：~120-130 mmHg
   - 正常DBP：~65-75 mmHg

2. **带通滤波去除了直流分量（DC component）**
   - 滤波器：0.5-8 Hz带通滤波
   - 效果：去除信号的平均值（直流分量）
   - 结果：信号中心化到0附近

3. **原代码在滤波后提取标签**
   ```
   原始ABP: [65, 127] mmHg → SBP=123, DBP=68 ✓
   滤波后ABP: [-33, 55] → SBP=36, DBP=-22 ❌
   ```

### 实验验证

```python
# 原始信号
原始ABP范围: [65.60, 127.43]
原始SBP: 123.04 mmHg
原始DBP: 67.84 mmHg

# 带通滤波后（0.5-8 Hz）
滤波后ABP范围: [-33.01, 54.84]
滤波后SBP: 36.05
滤波后DBP: -22.07 ⚠️ 负值！
```

**结论**：带通滤波去除了DC分量，导致峰值变正、谷值变负。

## 解决方案

### 修改后的处理流程

```
旧流程（错误）：
1. 带通滤波
2. 对齐
3. 裁剪
4. 提取标签 ❌ 从滤波后的信号提取
5. 归一化

新流程（正确）：
1. 提取标签 ✓ 从原始信号提取真实mmHg值
2. 带通滤波
3. 对齐
4. 质量控制
5. 裁剪
6. 归一化
```

### 代码修改

修改了 `process_single_segment()` 函数：

```python
def process_single_segment(ppg_seg, abp_seg, fs=125, ...):
    # ===== 步骤1: 从原始ABP提取真实血压标签（滤波前）=====
    sbp_original, dbp_original = extract_sbp_dbp(abp_seg, fs=fs)
    
    # 保存原始血压值
    result['sbp'] = sbp_original
    result['dbp'] = dbp_original
    
    # ===== 步骤2: 带通滤波 =====
    ppg_filtered = butter_bandpass_filter(ppg_seg, ...)
    abp_filtered = butter_bandpass_filter(abp_seg, ...)
    
    # ... 后续处理 ...
```

## 预期结果

修复后，血压标签应该显示真实的mmHg值：
- **SBP范围**: 约 90-180 mmHg
- **DBP范围**: 约 50-100 mmHg
- **PP范围**: 约 30-80 mmHg

## 重要说明

### 为什么这样做是正确的？

1. **标签应该是真实血压值**
   - 模型训练时需要真实的血压值作为监督信号
   - 滤波后的值失去了物理意义

2. **滤波是为了信号质量，不是为了标签**
   - 滤波去除噪声，改善信号质量
   - 但标签应该反映真实的生理参数

3. **归一化只影响输入，不影响标签**
   - 输入信号归一化是为了模型训练稳定
   - 标签保持原始单位（mmHg）

### 训练时的注意事项

- **输入**: 归一化的PPG/VPG/APG和ABP波形（均值0，标准差1）
- **标签**: 真实的SBP/DBP值（mmHg单位）
- **损失函数**: 可以直接使用MSE或MAE计算血压预测误差

## 如何重新处理数据

```bash
# 删除旧的处理结果
del F:\BP_ABP\dataset\train_uci_custom.h5
del F:\BP_ABP\dataset\val_uci_custom.h5
del F:\BP_ABP\dataset\test_uci_custom.h5

# 重新运行处理脚本
python SE-MambaUNet_BP/process_uci_custom.py
```

## 验证方法

处理完成后，检查统计信息：

```python
import h5py

with h5py.File('F:/BP_ABP/dataset/train_uci_custom.h5', 'r') as f:
    sbp = f['sbp'][:]
    dbp = f['dbp'][:]
    
    print(f"SBP范围: [{sbp.min():.1f}, {sbp.max():.1f}] mmHg")
    print(f"DBP范围: [{dbp.min():.1f}, {dbp.max():.1f}] mmHg")
    print(f"SBP均值: {sbp.mean():.1f} ± {sbp.std():.1f} mmHg")
    print(f"DBP均值: {dbp.mean():.1f} ± {dbp.std():.1f} mmHg")
```

预期输出：
```
SBP范围: [90, 180] mmHg  ✓
DBP范围: [50, 100] mmHg  ✓
SBP均值: 120 ± 15 mmHg   ✓
DBP均值: 70 ± 10 mmHg    ✓
```
