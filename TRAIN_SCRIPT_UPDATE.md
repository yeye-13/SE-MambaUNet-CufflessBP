# 训练脚本修改说明

## 修改目的

修改 `train_simple.py` 以正确处理全局归一化的数据，并计算真实的BP MAE（mmHg单位）。

## 主要修改

### 1. UCICustomDataset 类

**新增功能：读取归一化参数**

```python
def __init__(self, file_path: str, transform=None, max_samples=None):
    # ... 原有代码 ...
    
    # 读取归一化参数
    with h5py.File(self.file_path, 'r') as f:
        if 'abp_min' in f.attrs and 'abp_max' in f.attrs:
            self.abp_min = float(f.attrs['abp_min'])
            self.abp_max = float(f.attrs['abp_max'])
            self.abp_normalization = f.attrs.get('abp_normalization', 'unknown')
        else:
            # 兼容旧数据
            self.abp_min = None
            self.abp_max = None
            print("⚠ 警告: 未找到归一化参数")
```

**作用：**
- 从HDF5文件属性中读取 `abp_min` 和 `abp_max`
- 兼容旧数据（没有归一化参数的情况）
- 打印归一化信息供用户确认

### 2. 新增反归一化函数

```python
def denormalize_abp(abp_normalized, abp_min, abp_max):
    """
    反归一化ABP信号
    
    Args:
        abp_normalized: 归一化的ABP [0, 1]
        abp_min: 归一化最小值 (40.0)
        abp_max: 归一化最大值 (200.0)
    
    Returns:
        真实的ABP信号（mmHg）
    """
    return abp_normalized * (abp_max - abp_min) + abp_min
```

**作用：**
- 将归一化的ABP波形 [0, 1] 转换回真实mmHg值
- 公式：`ABP_mmHg = ABP_norm * (200 - 40) + 40`

### 3. 修改 calculate_bp_from_waveform 函数

```python
def calculate_bp_from_waveform(waveform, abp_min=None, abp_max=None):
    """
    从ABP波形中提取SBP和DBP
    
    Args:
        waveform: [B, L] 或 [B, 1, L] - 归一化的ABP波形
        abp_min: 归一化最小值（如果提供，则反归一化）
        abp_max: 归一化最大值（如果提供，则反归一化）
    
    Returns:
        sbp, dbp: [B] - 真实mmHg值
    """
    if waveform.dim() == 3:
        waveform = waveform.squeeze(1)
    
    # 如果提供了归一化参数，先反归一化
    if abp_min is not None and abp_max is not None:
        waveform = denormalize_abp(waveform, abp_min, abp_max)
    
    # 提取SBP和DBP
    sbp = torch.max(waveform, dim=1)[0]
    dbp = torch.min(waveform, dim=1)[0]
    
    return sbp, dbp
```

**关键改进：**
- 在提取BP之前先反归一化
- 返回真实mmHg值，而不是归一化值

### 4. 修改 train_epoch 函数

```python
def train_epoch(model, train_loader, criterion, optimizer, device, epoch, 
                abp_min=None, abp_max=None):
    # ... 训练代码 ...
    
    # 计算归一化空间的MAE
    mae = torch.mean(torch.abs(output - target)).item()
    total_mae += mae
    
    # 计算真实mmHg空间的MAE
    if abp_min is not None and abp_max is not None:
        output_mmhg = denormalize_abp(output, abp_min, abp_max)
        target_mmhg = denormalize_abp(target, abp_min, abp_max)
        mae_mmhg = torch.mean(torch.abs(output_mmhg - target_mmhg)).item()
        total_mae_mmhg += mae_mmhg
    
    return avg_loss, avg_mae, avg_mae_mmhg
```

**新增功能：**
- 同时计算归一化空间和真实mmHg空间的MAE
- 返回两个MAE值供对比

### 5. 修改 validate 函数

```python
def validate(model, val_loader, criterion, device, abp_min=None, abp_max=None):
    # ... 验证代码 ...
    
    # 使用真实标签（更准确）
    true_sbp = batch['sbp']  # 真实mmHg值
    true_dbp = batch['dbp']  # 真实mmHg值
    
    # 从预测波形中提取BP（反归一化）
    pred_sbp, pred_dbp = calculate_bp_from_waveform(output, abp_min, abp_max)
    
    # 计算真实BP MAE
    sbp_mae = torch.mean(torch.abs(all_pred_sbp - all_true_sbp)).item()
    dbp_mae = torch.mean(torch.abs(all_pred_dbp - all_true_dbp)).item()
    
    return {
        'loss': avg_loss,
        'mae': avg_mae,              # 归一化空间
        'mae_mmhg': avg_mae_mmhg,    # 真实mmHg空间
        'sbp_mae': sbp_mae,          # 真实mmHg
        'dbp_mae': dbp_mae,          # 真实mmHg
        'sbp_std': sbp_std,
        'dbp_std': dbp_std
    }
```

**关键改进：**
- 使用存储的真实BP标签（`batch['sbp']`, `batch['dbp']`）
- 从预测波形提取BP时先反归一化
- 返回归一化空间和真实空间的两个MAE

### 6. 修改 main 函数

```python
# 获取归一化参数
abp_min = train_dataset.abp_min
abp_max = train_dataset.abp_max

if abp_min is None or abp_max is None:
    print("⚠ 警告: 数据集使用旧的归一化方法")
    print("   建议重新运行 process_uci_custom.py")

# 训练时传入归一化参数
train_loss, train_mae, train_mae_mmhg = train_epoch(
    model, train_loader, criterion, optimizer, device, epoch, 
    abp_min, abp_max
)

val_metrics = validate(
    model, val_loader, criterion, device, 
    abp_min, abp_max
)
```

**新增功能：**
- 从数据集读取归一化参数
- 传递给训练和验证函数
- 检测旧数据并给出警告

## 输出格式变化

### 修改前（错误）

```
Epoch 1/5:
  训练 - Loss: 0.3818, MAE: 0.4207
  验证 - Loss: 0.3540, MAE: 0.3992
  BP指标:
    SBP MAE: 0.54 ± 0.24 mmHg  ← 虚假的低误差！
    DBP MAE: 0.33 ± 0.20 mmHg  ← 虚假的低误差！
```

### 修改后（正确）

```
Epoch 1/5:
  训练 - Loss: 0.XXXX, MAE(归一化): 0.XXXX, MAE(mmHg): XX.XX
  验证 - Loss: 0.XXXX, MAE(归一化): 0.XXXX, MAE(mmHg): XX.XX
  BP指标 (真实mmHg):
    SBP MAE: 8-15 ± X.XX mmHg  ← 真实误差
    DBP MAE: 5-10 ± X.XX mmHg  ← 真实误差
```

## 兼容性

### 新数据集（全局归一化）

- ✅ 自动读取归一化参数
- ✅ 计算真实mmHg空间的MAE
- ✅ BP MAE准确

### 旧数据集（逐样本归一化）

- ✅ 检测到缺少归一化参数
- ⚠️ 显示警告信息
- ⚠️ BP MAE不准确（但不会崩溃）
- 💡 建议重新生成数据集

## 使用方法

### 1. 使用新数据集训练

```bash
# 确保已经用新的 process_uci_custom.py 生成数据
python SE-MambaUNet_BP/train_simple.py --epochs 10
```

### 2. 快速测试（少量数据）

```bash
python SE-MambaUNet_BP/train_simple.py \
    --max_train_samples 1000 \
    --max_val_samples 500 \
    --max_test_samples 500 \
    --epochs 2
```

### 3. 检查数据集是否使用新归一化

```python
import h5py

with h5py.File('F:/BP_ABP/dataset/train_uci_custom.h5', 'r') as f:
    if 'abp_min' in f.attrs:
        print(f"✓ 使用全局归一化")
        print(f"  ABP_MIN = {f.attrs['abp_min']}")
        print(f"  ABP_MAX = {f.attrs['abp_max']}")
    else:
        print("✗ 使用旧的归一化方法，需要重新生成数据")
```

## 预期结果

### 合理的BP MAE范围

根据文献和临床经验：

| 指标 | 优秀 | 良好 | 可接受 | 需改进 |
|------|------|------|--------|--------|
| **SBP MAE** | < 5 mmHg | 5-8 mmHg | 8-15 mmHg | > 15 mmHg |
| **DBP MAE** | < 3 mmHg | 3-5 mmHg | 5-10 mmHg | > 10 mmHg |

### 第一个epoch的典型结果

```
训练 - MAE(mmHg): 15-25 mmHg  ← 初始较高
验证 - MAE(mmHg): 15-25 mmHg
BP指标:
  SBP MAE: 12-18 mmHg  ← 合理范围
  DBP MAE: 8-12 mmHg   ← 合理范围
```

### 训练收敛后的预期结果

```
训练 - MAE(mmHg): 8-12 mmHg
验证 - MAE(mmHg): 8-12 mmHg
BP指标:
  SBP MAE: 6-10 mmHg  ← 良好性能
  DBP MAE: 4-7 mmHg   ← 良好性能
```

## 总结

### 关键改进

1. ✅ 读取归一化参数
2. ✅ 反归一化预测结果
3. ✅ 使用真实BP标签
4. ✅ 计算真实mmHg空间的MAE
5. ✅ 兼容旧数据集

### 下一步

1. 重新生成数据集（如果还没做）
2. 运行训练脚本
3. 验证BP MAE是否在合理范围内
4. 如果结果不理想，考虑调整模型或超参数
