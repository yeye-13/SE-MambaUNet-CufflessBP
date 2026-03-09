# UCI数据集处理说明

## 📁 你的路径配置

- **输入路径**: `F:\BP_ABP\dataset\UCI_raw`
- **输出路径**: `F:\BP_ABP\dataset`

---

## 🚀 快速开始（只需3步）

### 步骤1：确认输入数据

确保以下文件存在：
```
F:\BP_ABP\dataset\UCI_raw\
├── Part_1.mat
├── Part_2.mat
├── Part_3.mat
└── Part_4.mat
```

### 步骤2：运行处理脚本

**双击运行**: `run_process_uci_with_qc.bat`

或者在命令行运行：
```bash
cd SE-MambaUNet_BP
run_process_uci_with_qc.bat
```

### 步骤3：等待处理完成

处理时间约 **5-15分钟**（取决于电脑性能）

---

## 📊 处理后你会得到什么？

### 输出文件

处理完成后，在 `F:\BP_ABP\dataset\` 目录下会生成：

```
F:\BP_ABP\dataset\
├── train_uci_custom.h5          # 训练集
├── val_uci_custom.h5            # 验证集
├── test_uci_custom.h5           # 测试集
└── processing_stats.txt         # 处理统计信息
```

### 数据格式详解

每个 `.h5` 文件包含：

| 数据集名称 | 形状 | 数据类型 | 说明 |
|-----------|------|---------|------|
| `dynamic` | (N, 3, 1024) | float32 | **3通道输入** [PPG, VPG, APG] |
| `abp` | (N, 1024) | float32 | **ABP目标信号**（归一化后） |
| `sbp` | (N,) | float32 | **收缩压** (mmHg) |
| `dbp` | (N,) | float32 | **舒张压** (mmHg) |
| `patient_ids` | (N,) | bytes | 患者ID（如"Part_1_0"） |
| `segment_ids` | (N,) | bytes | 片段ID（如"Part_1_0_seg0"） |

其中 `N` 是样本数量。

---

## 📈 预期数据量

### 数据集划分

| 数据集 | Part | 预期样本数 | 说明 |
|--------|------|-----------|------|
| **训练集** | Part_1 + Part_2 | ~5,400 | 约90%保留率 |
| **验证集** | Part_3 | ~1,350 | 约90%保留率 |
| **测试集** | Part_4 | ~1,350 | 约90%保留率 |
| **总计** | - | **~8,100** | 原始~9,000片段 |

### 质量控制过滤

约 **10-15%** 的数据会被过滤，主要原因：

1. **心率异常** (~5-8%): 心率不在35-140 BPM范围
2. **相位差过大** (~3-5%): 对齐后需要裁剪超过226个点
3. **信号畸变** (~2-3%): 峰峰间距或幅度标准差过大
4. **血压异常** (~1-2%): SBP>220 或 DBP<30 或 PP<10

---

## 🔍 如何查看处理结果？

### 方法1：查看统计文件

打开 `F:\BP_ABP\dataset\processing_stats.txt`

会看到类似内容：
```
UCI数据集处理统计
============================================================
总记录数: 3000
总片段数: 9000
有效片段: 8100
拒绝片段: 900

拒绝原因:
  Heart rate out of range (35-140 BPM): 450
  Crop amount exceeds 226 samples: 270
  Distorted signal detected: 135
  BP values out of range: 45
```

### 方法2：Python查看数据

```python
import h5py
import numpy as np

# 打开训练集
with h5py.File('F:/BP_ABP/dataset/train_uci_custom.h5', 'r') as f:
    print("=" * 60)
    print("训练集统计")
    print("=" * 60)
    
    # 数据量
    n_samples = f['dynamic'].shape[0]
    print(f"样本数: {n_samples}")
    
    # 数据形状
    print(f"\n数据形状:")
    print(f"  dynamic: {f['dynamic'].shape}")  # (N, 3, 1024)
    print(f"  abp: {f['abp'].shape}")          # (N, 1024)
    print(f"  sbp: {f['sbp'].shape}")          # (N,)
    print(f"  dbp: {f['dbp'].shape}")          # (N,)
    
    # 血压统计
    sbp = f['sbp'][:]
    dbp = f['dbp'][:]
    print(f"\n血压统计:")
    print(f"  SBP: {sbp.mean():.1f} ± {sbp.std():.1f} mmHg")
    print(f"       范围: [{sbp.min():.1f}, {sbp.max():.1f}]")
    print(f"  DBP: {dbp.mean():.1f} ± {dbp.std():.1f} mmHg")
    print(f"       范围: [{dbp.min():.1f}, {dbp.max():.1f}]")
    
    # 查看第一个样本
    print(f"\n第一个样本:")
    dynamic = f['dynamic'][0]  # (3, 1024)
    print(f"  PPG通道: min={dynamic[0].min():.3f}, max={dynamic[0].max():.3f}")
    print(f"  VPG通道: min={dynamic[1].min():.3f}, max={dynamic[1].max():.3f}")
    print(f"  APG通道: min={dynamic[2].min():.3f}, max={dynamic[2].max():.3f}")
    print(f"  SBP: {f['sbp'][0]:.1f} mmHg")
    print(f"  DBP: {f['dbp'][0]:.1f} mmHg")
```

### 方法3：可视化样本

```python
import matplotlib.pyplot as plt

with h5py.File('F:/BP_ABP/dataset/train_uci_custom.h5', 'r') as f:
    # 读取第一个样本
    dynamic = f['dynamic'][0]  # (3, 1024)
    abp = f['abp'][0]          # (1024,)
    sbp = f['sbp'][0]
    dbp = f['dbp'][0]
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # PPG
    axes[0, 0].plot(dynamic[0])
    axes[0, 0].set_title('PPG信号')
    axes[0, 0].set_xlabel('样本点')
    axes[0, 0].grid(True, alpha=0.3)
    
    # VPG (一阶导数)
    axes[0, 1].plot(dynamic[1], color='orange')
    axes[0, 1].set_title('VPG信号（一阶导数）')
    axes[0, 1].set_xlabel('样本点')
    axes[0, 1].grid(True, alpha=0.3)
    
    # APG (二阶导数)
    axes[1, 0].plot(dynamic[2], color='green')
    axes[1, 0].set_title('APG信号（二阶导数）')
    axes[1, 0].set_xlabel('样本点')
    axes[1, 0].grid(True, alpha=0.3)
    
    # ABP
    axes[1, 1].plot(abp, color='red')
    axes[1, 1].set_title(f'ABP信号 (SBP={sbp:.1f}, DBP={dbp:.1f})')
    axes[1, 1].set_xlabel('样本点')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('uci_sample.png', dpi=150)
    print("可视化已保存到 uci_sample.png")
    plt.show()
```

---

## 🎯 处理后的数据特点

### 1. 多通道输入 (3通道)

- **通道0 (PPG)**: 原始PPG信号，经过滤波、对齐、归一化
- **通道1 (VPG)**: PPG的一阶导数，反映血流速度变化
- **通道2 (APG)**: PPG的二阶导数，反映血流加速度变化

### 2. 信号长度统一

- 所有信号都是 **1024个采样点**
- 对应 **8.192秒** 的数据 (1024 / 125Hz)
- 适配网络的下采样操作（可被2整除）

### 3. 归一化方式

- 使用 **Z-score归一化**: `(x - mean) / std`
- 保留了信号的相对幅度信息
- 每个样本独立归一化

### 4. 质量保证

经过以下质量控制：
- ✅ 心率在35-140 BPM范围内
- ✅ PPG和ABP相位差小于1秒
- ✅ 信号无明显畸变
- ✅ 基线漂移已去除
- ✅ 血压值在合理范围内

---

## 🔧 如果遇到问题

### 问题1: 找不到mat73模块

**错误信息**: `ModuleNotFoundError: No module named 'mat73'`

**解决方案**:
```bash
pip install mat73
```

### 问题2: 数据保留率太低（<80%）

**可能原因**: UCI数据质量较差或阈值太严格

**解决方案**: 修改 `utils/enhanced_preprocess.py` 中的阈值
```python
# 放宽心率范围
def check_heart_rate(..., min_bpm=30, max_bpm=150):

# 放宽畸变检测阈值
def detect_distorted_signal(..., p2p_std_th=40, amp_std_th=0.6):
```

### 问题3: 处理速度太慢

**解决方案**: 
- 关闭其他占用CPU的程序
- 预计处理时间：5-15分钟（正常）

### 问题4: 内存不足

**解决方案**: 
- 关闭其他程序释放内存
- 或者分批处理（修改代码）

---

## 📚 下一步：训练模型

处理完成后，使用以下命令训练模型：

```bash
python train.py \
    --data_dir F:/BP_ABP/dataset \
    --dataset_type uci_custom \
    --batch_size 32 \
    --epochs 100 \
    --lr 1e-3 \
    --exp_name uci_with_qc
```

---

## 📞 需要帮助？

如果遇到任何问题，请检查：
1. `processing_stats.txt` - 查看处理统计
2. 控制台输出 - 查看错误信息
3. 数据文件是否生成 - 检查输出目录

**祝处理顺利！** 🚀
