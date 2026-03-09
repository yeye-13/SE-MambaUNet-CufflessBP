# UCI数据集处理指南

## 📋 概述

本指南说明如何使用自定义方法处理UCI数据集，生成符合项目要求的数据格式。

---

## 🎯 处理流程

### 完整流程图

```
UCI原始数据 (Part_1.mat ~ Part_4.mat)
    ↓
1. 读取原始数据
    ↓
2. 带通滤波 (0.5-8 Hz, 4阶Butterworth)
    ↓
3. 10秒非重叠分段 (1250个采样点 @ 125Hz)
    ↓
4. 互相关对齐消除相位差 (最大偏移±1秒)
    ↓
5. 中心裁剪到1024个点 (最大裁剪226个点)
    ↓
6. Z-score归一化
    ↓
7. 生成导数 (VPG, APG)
    ↓
8. 创建3通道输入 [PPG, VPG, APG]
    ↓
9. 提取血压值 (SBP, DBP)
    ↓
10. 按Part划分数据集
    ↓
输出: train_uci_custom.h5, val_uci_custom.h5, test_uci_custom.h5
```

---

## 🚀 快速开始

### 步骤1：准备UCI数据

确保UCI数据集文件在正确位置：

```
datasets/raw/UCI/
├── Part_1.mat
├── Part_2.mat
├── Part_3.mat
└── Part_4.mat
```

### 步骤2：运行处理脚本

```bash
# 使用默认配置
python process_uci_custom.py

# 或指定自定义参数
python process_uci_custom.py \
    --data_dir datasets/raw/UCI \
    --output_dir data/processed/uci \
    --train_parts Part_1 Part_2 \
    --val_parts Part_3 \
    --test_parts Part_4
```

### 步骤3：查看输出

处理完成后，会在输出目录生成：

```
data/processed/uci/
├── train_uci_custom.h5    # 训练集
├── val_uci_custom.h5      # 验证集
├── test_uci_custom.h5     # 测试集
└── processing_stats.txt   # 处理统计信息
```

### 步骤4：训练模型

```bash
python train.py \
    --data_dir data/processed/uci \
    --dataset_type uci_custom \
    --batch_size 32 \
    --epochs 100 \
    --exp_name uci_experiment
```

---

## 📊 数据格式说明

### HDF5文件结构

每个HDF5文件包含以下数据集：

| 键名 | 形状 | 数据类型 | 说明 |
|------|------|---------|------|
| `dynamic` | (N, 3, 1024) | float32 | 3通道输入 [PPG, VPG, APG] |
| `abp` | (N, 1024) | float32 | ABP目标信号（归一化） |
| `sbp` | (N,) | float32 | 收缩压 (mmHg) |
| `dbp` | (N,) | float32 | 舒张压 (mmHg) |
| `patient_ids` | (N,) | bytes | 患者ID（如"Part_1_0"） |
| `segment_ids` | (N,) | bytes | 片段ID（如"Part_1_0_seg0"） |

### 数据示例

```python
import h5py

with h5py.File('data/processed/uci/train_uci_custom.h5', 'r') as f:
    print("数据集大小:", f['dynamic'].shape[0])
    
    # 读取第一个样本
    dynamic = f['dynamic'][0]  # (3, 1024)
    abp = f['abp'][0]          # (1024,)
    sbp = f['sbp'][0]          # 标量
    dbp = f['dbp'][0]          # 标量
    
    print(f"输入形状: {dynamic.shape}")
    print(f"SBP: {sbp:.1f} mmHg, DBP: {dbp:.1f} mmHg")
```

---

## 🔍 关键处理步骤详解

### 1. 互相关对齐

**目的**: 消除PPG和ABP之间的相位差（由于采集位置不同导致的时间延迟）

**方法**:
```python
# 计算互相关函数
correlation = correlate(abp, ppg, mode='same')

# 找到最大相关性对应的偏移量（限制在±1秒内）
shift = argmax(correlation[center-125:center+125]) - 125

# 根据偏移量对齐信号
if shift > 0:
    ppg_aligned = ppg[shift:]
    abp_aligned = abp[:-shift]
else:
    ppg_aligned = ppg[:shift]
    abp_aligned = abp[-shift:]
```

**质量控制**: 如果偏移量超过±125个样本（±1秒），则拒绝该片段

### 2. 中心裁剪到1024点

**目的**: 
- 适配网络的下采样操作（需要能被2整除）
- 去除对齐后可能产生的边缘效应

**方法**:
```python
# 对齐后的信号长度可能小于1250
current_len = len(ppg_aligned)
crop_amount = current_len - 1024

# 从中心裁剪
start = crop_amount // 2
ppg_cropped = ppg_aligned[start:start+1024]
```

**质量控制**: 如果需要裁剪超过226个点，则拒绝该片段（说明相位差过大或信号异常）

### 3. 多通道输入生成

**目的**: 提供更丰富的特征信息

**方法**:
```python
# 归一化PPG
ppg_norm = (ppg - mean(ppg)) / std(ppg)

# 生成导数
vpg = gradient(ppg_norm)  # 一阶导数（速度）
apg = gradient(vpg)       # 二阶导数（加速度）

# 堆叠成3通道
dynamic = stack([ppg_norm, vpg, apg], axis=0)  # (3, 1024)
```

---

## 📈 预期结果

### 数据量统计

基于UCI数据集的典型结果：

| Part | 原始记录数 | 10秒片段数 | 有效片段数 | 保留率 |
|------|-----------|-----------|-----------|--------|
| Part_1 | ~1000 | ~3000 | ~2700 | ~90% |
| Part_2 | ~1000 | ~3000 | ~2700 | ~90% |
| Part_3 | ~500 | ~1500 | ~1350 | ~90% |
| Part_4 | ~500 | ~1500 | ~1350 | ~90% |
| **总计** | **~3000** | **~9000** | **~8100** | **~90%** |

### 拒绝原因分布

典型的拒绝原因及占比：

1. **Crop amount exceeds 226 samples** (~5%)
   - 相位差过大，需要裁剪太多数据
   
2. **Alignment shift too large** (~3%)
   - 互相关对齐失败，偏移量超过±1秒
   
3. **BP values out of range** (~1%)
   - 血压值异常（SBP>220 或 DBP<30 或 PP<10）
   
4. **Cannot extract BP values** (~1%)
   - 无法检测到有效的峰值和谷值

### 相位差分布

典型的相位差统计：

- **均值**: 10-20个样本（0.08-0.16秒）
- **标准差**: 15-25个样本
- **范围**: [-125, 125]个样本（±1秒）

---

## 🎓 与标准方法的对比

### 相同点

| 步骤 | 标准方法 | 本方法 |
|------|---------|--------|
| 滤波 | ✅ 0.5-8Hz | ✅ 0.5-8Hz |
| 对齐 | ✅ 互相关 | ✅ 互相关 |
| 分段 | ✅ 固定长度 | ✅ 10秒 |
| 导数 | ✅ VPG, APG | ✅ VPG, APG |

### 不同点

| 特性 | 标准方法 | 本方法 | 原因 |
|------|---------|--------|------|
| 分段长度 | 5秒 (625点) | 10秒 (1250点) | 更长的上下文信息 |
| 最终长度 | 625点 | 1024点 | 适配网络结构 |
| 归一化 | Min-Max [0,1] | Z-score | 保留相对幅度信息 |
| 基线去除 | ✅ 三次样条 | ❌ 无 | 简化流程 |
| 质量控制 | ✅ 多层过滤 | ✅ 基本过滤 | 平衡数据量和质量 |

---

## 🔧 参数调整

### 常用参数

```bash
# 调整分段长度（默认10秒）
python process_uci_custom.py --segment_sec 8

# 调整最大裁剪量（默认226）
python process_uci_custom.py --max_crop 300

# 调整最大相位差（默认1秒）
python process_uci_custom.py --max_shift_sec 1.5

# 自定义数据集划分
python process_uci_custom.py \
    --train_parts Part_1 Part_2 Part_3 \
    --val_parts Part_4 \
    --test_parts Part_4
```

### 修改代码中的参数

在`process_uci_custom.py`中修改：

```python
# 修改滤波参数
def butter_bandpass_filter(data, lowcut=0.5, highcut=8, fs=125, order=4):
    # 可以调整 lowcut, highcut, order

# 修改血压范围检查
def process_single_segment(...):
    # 修改这一行
    if sbp > 220 or dbp < 30 or (sbp - dbp) < 10:
        # 可以调整阈值
```

---

## 🐛 常见问题

### Q1: 找不到mat73模块

**错误**: `ModuleNotFoundError: No module named 'mat73'`

**解决**:
```bash
pip install mat73
```

如果UCI数据是旧版MATLAB格式，可以使用scipy.io：
```python
import scipy.io
mat_data = scipy.io.loadmat(file_path)
```

### Q2: 数据保留率太低

**问题**: 只有50-60%的数据被保留

**可能原因**:
1. 相位差过大（信号质量差）
2. 裁剪阈值太严格

**解决方案**:
```bash
# 放宽裁剪阈值
python process_uci_custom.py --max_crop 300

# 或修改代码中的质量控制参数
```

### Q3: 内存不足

**问题**: 处理大数据集时内存溢出

**解决方案**:
```python
# 在process_uci_custom.py中，改为逐个Part处理
# 而不是一次性加载所有数据
```

### Q4: 训练时数据加载慢

**问题**: DataLoader速度慢

**解决方案**:
```bash
# 增加num_workers
python train.py --num_workers 8

# 或减少batch_size
python train.py --batch_size 16
```

---

## 📊 验证处理结果

### 快速检查脚本

```python
import h5py
import numpy as np
import matplotlib.pyplot as plt

# 加载数据
with h5py.File('data/processed/uci/train_uci_custom.h5', 'r') as f:
    print("=" * 60)
    print("数据集统计")
    print("=" * 60)
    print(f"样本数: {f['dynamic'].shape[0]}")
    print(f"输入形状: {f['dynamic'].shape}")
    print(f"标签形状: {f['abp'].shape}")
    
    # 血压统计
    sbp = f['sbp'][:]
    dbp = f['dbp'][:]
    print(f"\nSBP: {sbp.mean():.1f} ± {sbp.std():.1f} mmHg")
    print(f"     范围: [{sbp.min():.1f}, {sbp.max():.1f}]")
    print(f"DBP: {dbp.mean():.1f} ± {dbp.std():.1f} mmHg")
    print(f"     范围: [{dbp.min():.1f}, {dbp.max():.1f}]")
    
    # 可视化第一个样本
    dynamic = f['dynamic'][0]
    abp = f['abp'][0]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(dynamic[0])
    axes[0, 0].set_title('PPG')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(dynamic[1])
    axes[0, 1].set_title('VPG (1st derivative)')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(dynamic[2])
    axes[1, 0].set_title('APG (2nd derivative)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(abp)
    axes[1, 1].set_title(f'ABP (SBP={sbp[0]:.1f}, DBP={dbp[0]:.1f})')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('uci_sample_visualization.png', dpi=150)
    print("\n可视化已保存到 uci_sample_visualization.png")
```

---

## 🎯 下一步

1. **验证数据质量**
   ```bash
   python -c "import h5py; f=h5py.File('data/processed/uci/train_uci_custom.h5','r'); print(f['dynamic'].shape)"
   ```

2. **训练模型**
   ```bash
   python train.py --data_dir data/processed/uci --dataset_type uci_custom
   ```

3. **评估结果**
   ```bash
   python evaluate.py --checkpoint logs/uci_experiment/model_best.pth
   ```

4. **对比不同预处理方法**
   - 使用标准方法处理UCI
   - 使用本方法处理UCI
   - 对比性能差异

---

## 📚 相关文件

- `process_uci_custom.py` - UCI数据处理脚本
- `dataset.py` - 包含UCICustomDataset类
- `train.py` - 训练脚本
- `DATA_PROCESSING_ANALYSIS.md` - 详细技术分析

---

**祝你实验顺利！** 🚀
