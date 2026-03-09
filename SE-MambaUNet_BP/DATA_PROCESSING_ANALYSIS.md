# 数据处理方法对比分析

## 📋 概述

本文档分析了`process`文件夹中其他研究者的数据处理方法，并提供与当前项目对齐的建议。

---

## 🔍 别人的数据处理流程（标准化流程）

### 1️⃣ **整体架构**

他们使用了一个**三阶段流水线**：

```
原始数据 → 分割对齐 → 清洗特征提取 → 数据划分
   ↓           ↓              ↓            ↓
 .mat      segmented/     preprocessed/  splitted/
          dataset.pkl     dataset.pkl    dataset.pkl
```

### 2️⃣ **第一阶段：读取、对齐和分割（Segmentation）**

**文件**: `read_uci.py`, `read_ppgbp.py`, `read_bcg.py`

**核心步骤**:

1. **读取原始数据**
   - UCI: 从`.mat`文件读取（Part_1.mat ~ Part_4.mat）
   - PPG-BP: 从Excel读取元数据 + txt文件读取信号
   - BCG: 从CSV读取

2. **信号对齐** (`align_pair`函数)
   ```python
   # 使用互相关找到最大相关性的偏移量
   cross_correlation = correlate(abp, ppg)
   shift = np.argmax(cross_correlation[extract_size:window_size])
   # 限制偏移在1秒内
   ```

3. **滑窗分割**
   - 窗口大小: `win_size` (如5秒 = 625样本 @ 125Hz)
   - 滑动步长: `win_wait` (可以设置重叠)
   - UCI配置: `win_sec=5`, `win_wait=0` (无重叠)

4. **去重**
   ```python
   df['ppg_str'] = df.signal.map(lambda p: p.tobytes())
   df = df.drop_duplicates(subset='ppg_str', keep='first')
   ```

5. **输出**: `UCI.pkl` (DataFrame格式)
   - 列: `patient`, `trial`, `signal`, `abp_signal`

---

### 3️⃣ **第二阶段：清洗和特征提取（Cleaning）**

**文件**: `cleaning.py`

**核心步骤**（非常详细的质量控制）:

#### A. ABP信号质量控制

1. **异常血压值过滤**
   - SBP ≤ 220 mmHg
   - DBP ≥ 30 mmHg
   - SBP - DBP ≥ 10 mmHg

2. **峰谷检测和修正**
   - 使用`find_peaks`检测峰值和谷值
   - 修正不合理的峰谷对

3. **心率范围限制**
   - 35 BPM ≤ HR ≤ 140 BPM
   - 通过峰峰间距（p2p）和谷谷间距（v2v）计算

4. **脉压限制**
   - 脉压 (SBP-DBP) ≥ 10 mmHg

#### B. PPG信号质量控制

1. **峰谷检测**
   - 使用AMPD算法检测所有峰值和谷值

2. **心率范围限制**
   - 同样限制在35-140 BPM

3. **畸变信号消除**
   - 峰峰间距标准差阈值: `th_p2p_std = 30`
   - 峰值幅度标准差阈值: `th_amp_ppg_std = 0.5`

4. **基线漂移去除** (`rm_baseline_wander`)
   - 使用三次样条插值估计基线
   - 从信号中减去基线

5. **信号滤波和归一化**
   ```python
   # 带通滤波: 0.5-8 Hz
   # 归一化到 [0, 1]
   mean_filter_normalize(sig, fs=125, lowcut=0.5, highcut=8, order=1)
   ```

#### C. 特征提取

1. **周期特征** (`extract_feat_cycle`)
   - 从每个心动周期提取形态学特征
   - 包括峰值位置、幅度、时间间隔等

2. **原始特征** (`extract_feat_original`)
   - 统计特征（均值、标准差、偏度、峰度）
   - 频域特征（功率谱）
   - 时域特征（HRV指标）

3. **信号质量指标（SQI）**
   - 偏度SQI过滤: `SQI_skew > 0`

4. **输出**: 
   - `UCI_feats.pkl`: 特征数据（用于传统ML）
   - `UCI.pkl`: 清洗后的原始信号（用于深度学习）

---

### 4️⃣ **第三阶段：数据划分（Splitting）**

**文件**: `data_splitting.py`

**两种划分策略**:

1. **Hold-One-Out (HOO)** - 用于UCI
   ```yaml
   tr_part: ['Part_1', 'Part_2']  # 训练集
   val_part: ['Part_3']            # 验证集
   ts_part: ['Part_4']             # 测试集
   ```

2. **K-Fold Cross-Validation** - 用于其他数据集
   - 确保同一患者的样本在同一折中
   - 避免数据泄露

**输出**: `UCI.pkl` (list of DataFrames)
- 索引0: 测试集
- 索引1: 验证集
- 索引2: 训练集

---

## 🔄 与你的项目对比

### ✅ 你已经做的（相似之处）

| 功能 | 你的实现 | 他们的实现 |
|------|---------|-----------|
| 带通滤波 | ✅ `butter_bandpass_filter` (0.5-8Hz) | ✅ 相同 |
| 信号对齐 | ✅ `cross_correlation_align` | ✅ `align_pair` |
| 导数生成 | ✅ VPG, APG | ✅ 用于特征提取 |
| 归一化 | ✅ Z-score | ✅ Min-Max [0,1] |
| 分割 | ✅ 10秒片段 | ✅ 5秒片段（可配置）|
| 血压标签 | ✅ 峰谷检测 | ✅ 峰谷检测 |

### ❌ 你缺少的（关键差异）

| 功能 | 你的实现 | 他们的实现 | 重要性 |
|------|---------|-----------|--------|
| **基线漂移去除** | ❌ 无 | ✅ 三次样条插值 | ⭐⭐⭐⭐⭐ |
| **信号质量控制** | ❌ 基本 | ✅ 多层过滤 | ⭐⭐⭐⭐⭐ |
| **心率范围限制** | ❌ 无 | ✅ 35-140 BPM | ⭐⭐⭐⭐ |
| **畸变信号检测** | ❌ 无 | ✅ 标准差阈值 | ⭐⭐⭐⭐ |
| **去重** | ❌ 无 | ✅ 基于字节比较 | ⭐⭐⭐ |
| **配置文件管理** | ❌ 硬编码 | ✅ YAML配置 | ⭐⭐⭐ |
| **日志记录** | ❌ 简单print | ✅ 详细日志文件 | ⭐⭐ |

---

## 🎯 对齐建议

### 方案A：完全对齐（推荐用于论文对比）

**优点**: 可以直接与他们的结果对比，增强可信度

**步骤**:

1. **使用他们的预处理流程**
   ```bash
   # 处理UCI数据集
   python process/read_uci.py --config_file process/core/config/segmentation/uci_read.yaml
   python process/cleaning.py --config_file process/core/config/preprocessing/uci_clean.yaml
   python process/data_splitting.py --config_file process/core/config/splitting/uci_split.yaml
   ```

2. **修改你的DataLoader**
   - 读取他们生成的`.pkl`文件
   - 适配数据格式（DataFrame → Tensor）

3. **保持模型不变**
   - 你的SE-MambaUNet模型是创新点，不需要改

### 方案B：部分对齐（推荐用于快速实验）

**优点**: 保留你的流程，只添加关键的质量控制步骤

**需要添加的功能**:

1. **基线漂移去除** ⭐⭐⭐⭐⭐
   ```python
   # 在 utils/preprocess.py 中添加
   from scipy.interpolate import CubicSpline
   
   def remove_baseline_wander(ppg, valleys):
       """使用三次样条插值去除基线漂移"""
       cs = CubicSpline(valleys, ppg[valleys])
       baseline = cs(np.arange(len(ppg)))
       return ppg - (baseline - np.mean(ppg[valleys]))
   ```

2. **信号质量过滤** ⭐⭐⭐⭐⭐
   ```python
   def filter_by_heart_rate(ppg, abp, fs=125, min_bpm=35, max_bpm=140):
       """过滤心率不在正常范围的片段"""
       peaks, _ = find_peaks(ppg, distance=fs*60/max_bpm)
       if len(peaks) < 2:
           return False
       p2p_intervals = np.diff(peaks)
       bpm = 60 * fs / np.median(p2p_intervals)
       return min_bpm <= bpm <= max_bpm
   ```

3. **畸变信号检测** ⭐⭐⭐⭐
   ```python
   def detect_distorted_signal(ppg, fs=125, p2p_std_th=30, amp_std_th=0.5):
       """检测畸变信号"""
       peaks, _ = find_peaks(ppg, distance=fs*0.4)
       if len(peaks) < 2:
           return True  # 标记为畸变
       
       p2p_std = np.std(np.diff(peaks))
       amp_std = np.std(ppg[peaks])
       
       return p2p_std > p2p_std_th or amp_std > amp_std_th
   ```

4. **配置文件管理** ⭐⭐⭐
   ```python
   # 创建 config.py
   from dataclasses import dataclass
   
   @dataclass
   class PreprocessConfig:
       fs: int = 125
       lowcut: float = 0.5
       highcut: float = 8.0
       min_bpm: int = 35
       max_bpm: int = 140
       segment_length: int = 1024
       # ... 更多配置
   ```

### 方案C：混合方案（最推荐）

**策略**: 
- 使用他们的预处理生成**标准数据集**（用于对比实验）
- 保留你的预处理作为**消融实验**（证明你的方法也有效）

**实施**:

1. 创建统一的数据接口
   ```python
   # dataset.py
   class UnifiedBPDataset(Dataset):
       def __init__(self, data_source='standard'):
           if data_source == 'standard':
               # 加载他们预处理的数据
               self.data = self._load_standard_processed()
           elif data_source == 'custom':
               # 加载你预处理的数据
               self.data = self._load_custom_processed()
   ```

2. 在论文中报告两种结果
   - 主要结果：使用标准预处理（可对比）
   - 消融实验：使用你的预处理（证明鲁棒性）

---

## 📝 具体实施计划

### 第一步：创建UCI数据处理脚本（1-2天）

```python
# SE-MambaUNet_BP/process_uci_standard.py
"""
使用标准流程处理UCI数据集
"""
import subprocess

# 1. 分割和对齐
subprocess.run([
    "python", "process/read_uci.py",
    "--config_file", "process/core/config/segmentation/uci_read.yaml"
])

# 2. 清洗和特征提取
subprocess.run([
    "python", "process/cleaning.py",
    "--config_file", "process/core/config/preprocessing/uci_clean.yaml"
])

# 3. 数据划分
subprocess.run([
    "python", "process/data_splitting.py",
    "--config_file", "process/core/config/splitting/uci_split.yaml"
])
```

### 第二步：修改DataLoader（1天）

```python
# dataset.py 添加
class UCIStandardDataset(Dataset):
    """加载标准预处理的UCI数据"""
    def __init__(self, split_file, fold_idx=0):
        import joblib
        all_splits = joblib.load(split_file)
        
        # fold_idx: 0=test, 1=val, 2=train
        self.data = all_splits[fold_idx]
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        ppg = row['signal']  # 已经是清洗后的信号
        abp = row['abp_signal']
        
        # 生成导数
        vpg = np.gradient(ppg)
        apg = np.gradient(vpg)
        dynamic = np.stack([ppg, vpg, apg], axis=0)
        
        return {
            'dynamic': torch.from_numpy(dynamic.astype(np.float32)),
            'label': torch.from_numpy(abp.astype(np.float32)[None, :]),
            'sbp': row['SP'],
            'dbp': row['DP']
        }
```

### 第三步：改进你的MIMIC预处理（2-3天）

在`offline_prepare_mimic.py`中添加质量控制：

```python
def enhanced_preprocessing(ppg, abp, fs=125):
    """增强的预处理流程"""
    # 1. 原有的滤波和对齐
    ppg_f = butter_bandpass_filter(ppg, 0.5, 8, fs)
    abp_f = butter_bandpass_filter(abp, 0.5, 8, fs)
    ppg_aligned, _ = cross_correlation_align(ppg_f, abp_f)
    
    # 2. 新增：心率检查
    if not check_heart_rate(ppg_aligned, fs, 35, 140):
        return None  # 跳过这个片段
    
    # 3. 新增：畸变检测
    if detect_distorted_signal(ppg_aligned, fs):
        return None
    
    # 4. 新增：基线漂移去除
    peaks, valleys = detect_peaks_valleys(ppg_aligned, fs)
    ppg_clean = remove_baseline_wander(ppg_aligned, valleys)
    
    # 5. 生成导数
    vpg, apg = generate_derivatives(ppg_clean)
    
    return np.stack([ppg_clean, vpg, apg], axis=0), abp_f
```

### 第四步：创建配置系统（1天）

```python
# config.py
from omegaconf import OmegaConf

def get_config(config_name='default'):
    """加载配置文件"""
    base_config = OmegaConf.create({
        'data': {
            'fs': 125,
            'segment_length': 1024,
            'overlap': 0.5,
        },
        'preprocessing': {
            'lowcut': 0.5,
            'highcut': 8.0,
            'filter_order': 4,
            'min_bpm': 35,
            'max_bpm': 140,
            'remove_baseline': True,
        },
        'quality_control': {
            'max_sbp': 220,
            'min_dbp': 30,
            'min_pulse_pressure': 10,
            'p2p_std_threshold': 30,
            'amp_std_threshold': 0.5,
        }
    })
    
    # 可以加载自定义配置覆盖
    if config_name != 'default':
        custom = OmegaConf.load(f'configs/{config_name}.yaml')
        base_config = OmegaConf.merge(base_config, custom)
    
    return base_config
```

---

## 🎓 论文写作建议

### 数据预处理章节

```markdown
### 3.2 Data Preprocessing

We adopted a rigorous multi-stage preprocessing pipeline to ensure 
signal quality:

**Stage 1: Signal Alignment**
PPG and ABP signals were aligned using cross-correlation with a 
maximum shift of 1 second [cite their paper].

**Stage 2: Quality Control**
- Heart rate filtering: 35-140 BPM
- Blood pressure range: 30 ≤ DBP ≤ 220 mmHg, PP ≥ 10 mmHg
- Distorted signal removal: p2p_std < 30, amp_std < 0.5

**Stage 3: Signal Enhancement**
- Baseline wander removal using cubic spline interpolation
- Bandpass filtering: 0.5-8 Hz (4th order Butterworth)
- Min-max normalization to [0, 1]

**Stage 4: Feature Generation**
- First derivative (VPG) and second derivative (APG)
- 3-channel input: [PPG, VPG, APG]

This preprocessing follows the standard protocol established by 
[cite their paper], enabling direct comparison with existing methods.
```

---

## 📊 预期效果

采用标准预处理后，你应该能看到：

1. **更稳定的训练**
   - 减少异常样本导致的梯度爆炸
   - 更快的收敛速度

2. **更好的性能**
   - MAE降低 2-5 mmHg
   - 相关系数提高 0.05-0.1

3. **更强的可比性**
   - 可以直接引用他们的基线结果
   - 增强论文的说服力

---

## 🚀 快速开始

**最小改动方案**（今天就能做）:

1. 复制他们的`rm_baseline_wander`函数到你的`utils/preprocess.py`
2. 在`offline_prepare_mimic.py`中调用它
3. 重新生成数据集
4. 重新训练模型

**完整对齐方案**（1周）:

1. 运行他们的UCI预处理脚本
2. 创建新的DataLoader
3. 训练模型并对比结果
4. 写入论文

---

## 📚 参考文献

他们的代码可能来自以下论文（需要你确认）:
- 可能是关于PPG血压估计的综述或基准测试论文
- 检查`process`文件夹中是否有README或引用信息

---

**总结**: 他们的预处理流程非常专业和全面，建议你至少采用**方案B（部分对齐）**，添加基线漂移去除和质量控制。这将显著提升你的模型性能和论文质量。
