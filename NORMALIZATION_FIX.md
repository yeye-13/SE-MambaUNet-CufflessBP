# ABP归一化方法修正说明

## 问题描述

之前的数据处理使用了**逐样本Z-score归一化**，导致训练时出现虚假的低MAE：

```python
# 旧方法（错误）
def normalize_signal(signal):
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

# 对每个样本都这样处理
abp_norm = normalize_signal(abp_cropped)
```

### 问题根源

1. **丢失绝对血压信息**
   - 高血压患者 [100, 160] mmHg → 归一化后 [-1.0, 1.0]
   - 正常血压患者 [70, 120] mmHg → 归一化后 [-1.0, 1.0]
   - 两个完全不同的血压，归一化后变成相同的模式！

2. **训练时的虚假低MAE**
   - 模型预测归一化值：~2.5
   - 真实归一化值：~2.5
   - MAE = 0.5（归一化空间）
   - 但这不是真实的mmHg误差！

## 解决方案

### 修改后的归一化策略

```python
# 全局归一化参数（基于生理学常识）
ABP_MIN = 40.0   # mmHg - 最低舒张压
ABP_MAX = 200.0  # mmHg - 最高收缩压

def normalize_abp_global(abp_signal):
    """全局Min-Max归一化到[0, 1]"""
    return (abp_signal - ABP_MIN) / (ABP_MAX - ABP_MIN)

def denormalize_abp_global(abp_normalized):
    """反归一化回mmHg"""
    return abp_normalized * (ABP_MAX - ABP_MIN) + ABP_MIN
```

### 为什么这样是正确的？

1. **保留绝对信息**
   - 高血压 [100, 160] → [0.375, 0.75]
   - 正常血压 [70, 120] → [0.1875, 0.5]
   - 归一化后仍然保持差异！

2. **可反归一化**
   - 训练时可以轻松转换回真实mmHg值
   - 计算真实的BP MAE

3. **一致性**
   - 所有样本使用相同的归一化参数
   - 模型学习的是真实的血压关系

## 修改内容

### 1. process_uci_custom.py

**修改的函数：**

```python
# 新增全局归一化函数
def normalize_abp_global(abp_signal):
    """全局Min-Max归一化"""
    return (abp_signal - ABP_MIN) / (ABP_MAX - ABP_MIN)

def denormalize_abp_global(abp_normalized):
    """反归一化"""
    return abp_normalized * (ABP_MAX - ABP_MIN) + ABP_MIN

# 重命名原函数
def normalize_signal_zscore(signal):
    """Z-score归一化（仅用于PPG）"""
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
```

**修改的处理流程：**

```python
# 步骤6: 归一化
ppg_norm = normalize_signal_zscore(ppg_cropped)  # PPG: 逐样本Z-score
abp_norm = normalize_abp_global(abp_cropped)     # ABP: 全局Min-Max
```

**保存的元数据：**

```python
f.attrs['abp_min'] = 40.0
f.attrs['abp_max'] = 200.0
f.attrs['abp_normalization'] = 'global_minmax'
f.attrs['ppg_normalization'] = 'per_sample_zscore'
```

### 2. 需要重新生成数据集

```bash
# 删除旧数据
del F:\BP_ABP\dataset\train_uci_custom.h5
del F:\BP_ABP\dataset\val_uci_custom.h5
del F:\BP_ABP\dataset\test_uci_custom.h5

# 重新处理
python SE-MambaUNet_BP/process_uci_custom.py
```

### 3. 训练脚本需要修改

训练时需要反归一化来计算真实BP MAE：

```python
# 从HDF5读取归一化参数
with h5py.File(data_file, 'r') as f:
    ABP_MIN = f.attrs['abp_min']
    ABP_MAX = f.attrs['abp_max']

# 验证时反归一化
def validate(model, val_loader, device):
    # ... 模型预测 ...
    output_norm = model(dynamic)  # 归一化的ABP [0, 1]
    
    # 反归一化到真实mmHg
    output_mmhg = output_norm * (ABP_MAX - ABP_MIN) + ABP_MIN
    target_mmhg = target_norm * (ABP_MAX - ABP_MIN) + ABP_MIN
    
    # 提取BP值
    pred_sbp = torch.max(output_mmhg, dim=-1)[0]  # 真实mmHg
    pred_dbp = torch.min(output_mmhg, dim=-1)[0]  # 真实mmHg
    
    # 使用存储的真实标签
    true_sbp = batch['sbp']  # 真实mmHg
    true_dbp = batch['dbp']  # 真实mmHg
    
    # 计算真实MAE
    sbp_mae = torch.mean(torch.abs(pred_sbp - true_sbp))  # 真实mmHg误差
    dbp_mae = torch.mean(torch.abs(pred_dbp - true_dbp))  # 真实mmHg误差
```

## 预期结果

### 修改前（错误）

```
训练 - Loss: 0.3818, MAE: 0.4207
验证 - Loss: 0.3540, MAE: 0.3992
BP指标:
  SBP MAE: 0.54 ± 0.24 mmHg  ← 虚假的低误差！
  DBP MAE: 0.33 ± 0.20 mmHg  ← 虚假的低误差！
```

### 修改后（正确）

```
训练 - Loss: 0.XXXX, MAE: X.XXXX
验证 - Loss: 0.XXXX, MAE: X.XXXX
BP指标:
  SBP MAE: 8-15 mmHg  ← 真实的误差
  DBP MAE: 5-10 mmHg  ← 真实的误差
```

## 归一化策略总结

| 信号类型 | 归一化方法 | 原因 |
|---------|-----------|------|
| **PPG输入** | 逐样本Z-score | 消除个体差异（皮肤、传感器），帮助泛化 |
| **ABP标签** | 全局Min-Max | 保留绝对血压信息，可反归一化 |

## 重要提醒

1. **必须重新生成数据集**：旧数据集使用了错误的归一化方法
2. **必须修改训练脚本**：需要反归一化来计算真实BP MAE
3. **保存归一化参数**：ABP_MIN=40, ABP_MAX=200 已保存在HDF5文件的属性中

## 参考

- 生理学血压范围：
  - 正常：SBP 90-120 mmHg, DBP 60-80 mmHg
  - 高血压：SBP >140 mmHg, DBP >90 mmHg
  - 低血压：SBP <90 mmHg, DBP <60 mmHg
  - 极端情况：SBP 40-200 mmHg, DBP 30-130 mmHg

- 选择 [40, 200] 作为归一化范围可以覆盖几乎所有临床情况
