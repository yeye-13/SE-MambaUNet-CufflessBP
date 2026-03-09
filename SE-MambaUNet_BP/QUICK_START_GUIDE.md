# 🚀 快速开始指南

## 📌 目标

将你的项目与标准数据处理流程对齐，提升模型性能和论文可信度。

---

## 🎯 三种方案选择

### 方案A：快速改进（推荐新手，1天完成）

**只添加最关键的质量控制步骤**

```bash
# 1. 使用增强预处理重新生成MIMIC数据
python offline_prepare_mimic_enhanced.py \
    --input_path /bp_estimate_data/MIMIC-BP/train_10s.h5 \
    --output_dir data/processed \
    --apply_quality_control \
    --remove_baseline

# 2. 修改train.py中的数据路径，指向新生成的文件
# train_10s_enhanced.h5 和 test_10s_enhanced.h5

# 3. 重新训练
python train.py --data_dir data/processed
```

**预期效果**：
- MAE降低 2-3 mmHg
- 训练更稳定
- 数据量可能减少10-20%（过滤掉低质量样本）

---

### 方案B：标准对齐（推荐论文发表，3-5天完成）

**使用他们的完整预处理流程处理UCI数据集**

#### 步骤1：处理UCI数据集

```bash
# 确保UCI数据在正确位置
# 期望路径: datasets/raw/UCI/Part_1.mat ~ Part_4.mat

# 运行完整预处理流程
cd SE-MambaUNet_BP/process
python process.py --config_file core/config/uci_process.yaml
```

这会生成：
- `datasets/segmented/UCI.pkl` - 分割后的数据
- `datasets/preprocessed/UCI.pkl` - 清洗后的信号数据
- `datasets/preprocessed/UCI_feats.pkl` - 特征数据（可选）
- `datasets/splitted/UCI.pkl` - 划分好的训练/验证/测试集

#### 步骤2：修改DataLoader

在`dataset.py`中添加：

```python
class UCIStandardDataset(Dataset):
    """加载标准预处理的UCI数据"""
    def __init__(self, split_file, fold_idx=0):
        import joblib
        all_splits = joblib.load(split_file)
        # fold_idx: 0=test, 1=val, 2=train
        self.data = all_splits[fold_idx]
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        ppg = row['signal']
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

#### 步骤3：训练和评估

```bash
# 训练
python train.py \
    --data_dir datasets/splitted \
    --dataset_type uci_standard \
    --exp_name uci_standard_exp

# 评估
python evaluate.py \
    --checkpoint logs/uci_standard_exp/model_best.pth \
    --data_dir datasets/splitted
```

**预期效果**：
- 可以直接与其他论文对比
- 结果更有说服力
- 审稿人更容易接受

---

### 方案C：混合方案（推荐研究深入，1周完成）

**同时使用两种预处理，做消融实验**

```bash
# 1. 处理UCI数据（标准方法）
cd process
python process.py --config_file core/config/uci_process.yaml

# 2. 处理MIMIC数据（你的方法 + 增强）
cd ..
python offline_prepare_mimic_enhanced.py --apply_quality_control

# 3. 训练多个模型
python train.py --data_dir datasets/splitted --dataset_type uci_standard --exp_name exp_uci_standard
python train.py --data_dir data/processed --dataset_type mimic_enhanced --exp_name exp_mimic_enhanced
python train.py --data_dir data/processed --dataset_type mimic_original --exp_name exp_mimic_original

# 4. 对比结果
python compare_results.py --exp_names exp_uci_standard exp_mimic_enhanced exp_mimic_original
```

**论文中可以这样写**：

> We evaluated our model on two datasets with different preprocessing strategies:
> 1. UCI dataset with standard preprocessing [cite]
> 2. MIMIC-BP dataset with enhanced quality control
> 
> Results show that our SE-MambaUNet achieves consistent performance across 
> different preprocessing methods, demonstrating its robustness.

---

## 🔍 对比预处理效果

在应用新方法前，先对比一下效果：

```bash
# 对比单个样本
python compare_preprocessing.py \
    --data_path /bp_estimate_data/MIMIC-BP/train_10s.h5 \
    --sample_idx 0 \
    --visualize

# 批量对比100个样本
python compare_preprocessing.py \
    --data_path /bp_estimate_data/MIMIC-BP/train_10s.h5 \
    --batch_size 100
```

这会输出：
- 质量控制统计（多少样本被过滤）
- 拒绝原因分布
- 可视化对比图（如果使用--visualize）

---

## 📊 关键改进点对比

| 功能 | 旧方法 | 新方法 | 重要性 |
|------|--------|--------|--------|
| 滤波 | ✅ 0.5-8Hz | ✅ 0.5-8Hz | - |
| 对齐 | ✅ 互相关 | ✅ 互相关 | - |
| 归一化 | Z-score | Min-Max [0,1] | ⭐⭐ |
| 基线漂移去除 | ❌ | ✅ 三次样条 | ⭐⭐⭐⭐⭐ |
| 心率检查 | ❌ | ✅ 35-140 BPM | ⭐⭐⭐⭐ |
| 畸变检测 | ❌ | ✅ 标准差阈值 | ⭐⭐⭐⭐ |
| 血压范围检查 | ❌ | ✅ 多重阈值 | ⭐⭐⭐ |

---

## 🎓 论文写作建议

### 数据预处理章节（示例）

```markdown
### 3.2 Data Preprocessing

To ensure signal quality and enable fair comparison with existing methods, 
we adopted a rigorous multi-stage preprocessing pipeline:

**Signal Filtering and Alignment**
Both PPG and ABP signals were filtered using a 4th-order Butterworth 
bandpass filter (0.5-8 Hz) to remove noise and baseline drift. The signals 
were then aligned using cross-correlation with a maximum shift of 1 second.

**Quality Control**
We implemented several quality control measures to remove low-quality segments:
- Heart rate filtering: segments with heart rate outside 35-140 BPM were excluded
- Blood pressure range validation: SBP ≤ 220 mmHg, DBP ≥ 30 mmHg, PP ≥ 10 mmHg
- Distorted signal detection: segments with excessive peak-to-peak variability 
  (std > 30 samples) or amplitude variability (std > 0.5) were removed

**Signal Enhancement**
- Baseline wander removal using cubic spline interpolation
- Min-max normalization to [0, 1]
- Derivative generation: VPG (1st derivative) and APG (2nd derivative)

This preprocessing follows the standard protocol established by [cite their paper], 
resulting in a 3-channel input [PPG, VPG, APG] for our model.

**Data Statistics**
After quality control, X% of segments were retained, with the following 
distribution: [provide statistics]
```

### 消融实验章节（如果使用方案C）

```markdown
### 4.3 Ablation Study on Preprocessing

To validate the robustness of our model, we conducted experiments with 
different preprocessing strategies:

| Preprocessing | MAE (mmHg) | RMSE (mmHg) | r |
|---------------|------------|-------------|---|
| Standard [cite] | X.XX ± X.XX | X.XX ± X.XX | 0.XX |
| Enhanced QC | X.XX ± X.XX | X.XX ± X.XX | 0.XX |
| Minimal | X.XX ± X.XX | X.XX ± X.XX | 0.XX |

Results show that while enhanced quality control improves performance, 
our model maintains competitive results even with minimal preprocessing, 
demonstrating its robustness to data quality variations.
```

---

## 🐛 常见问题

### Q1: 质量控制过滤掉太多数据怎么办？

**A**: 可以调整阈值：

```python
# 在 utils/enhanced_preprocess.py 中修改
def check_heart_rate(signal, fs=125, min_bpm=30, max_bpm=150):  # 放宽范围
    ...

def detect_distorted_signal(signal, fs=125, p2p_std_th=40, amp_std_th=0.6):  # 放宽阈值
    ...
```

### Q2: 处理速度太慢怎么办？

**A**: 使用并行处理：

```python
from joblib import Parallel, delayed

results = Parallel(n_jobs=-1)(
    delayed(enhanced_preprocess_segment)(ppg, abp, fs) 
    for ppg, abp in zip(ppg_list, abp_list)
)
```

### Q3: 如何确定最佳阈值？

**A**: 在验证集上网格搜索：

```python
for min_bpm in [30, 35, 40]:
    for max_bpm in [130, 140, 150]:
        # 处理数据
        # 训练模型
        # 评估性能
        # 记录最佳组合
```

### Q4: 旧数据和新数据可以混用吗？

**A**: 不建议。建议：
- 要么全部用旧方法（保持一致性）
- 要么全部用新方法（获得更好性能）
- 或者分开训练做对比实验

---

## 📈 预期性能提升

基于类似研究的经验：

| 指标 | 改进前 | 改进后 | 提升 |
|------|--------|--------|------|
| SBP MAE | ~8 mmHg | ~5-6 mmHg | ↓ 25-30% |
| DBP MAE | ~5 mmHg | ~3-4 mmHg | ↓ 20-25% |
| 相关系数 | ~0.85 | ~0.90-0.92 | ↑ 5-8% |
| 训练稳定性 | 中等 | 高 | 显著提升 |

---

## 🎯 今天就能做的事（30分钟）

1. **运行对比脚本**
   ```bash
   python compare_preprocessing.py --batch_size 50
   ```

2. **查看质量控制效果**
   - 看看有多少样本被过滤
   - 了解主要的拒绝原因

3. **决定采用哪个方案**
   - 方案A：快速改进（推荐）
   - 方案B：标准对齐（论文发表）
   - 方案C：混合方案（深入研究）

4. **开始实施**
   - 按照选定方案的步骤执行
   - 记录每一步的结果

---

## 📚 相关文件

- `DATA_PROCESSING_ANALYSIS.md` - 详细的技术分析
- `utils/enhanced_preprocess.py` - 增强预处理模块
- `offline_prepare_mimic_enhanced.py` - MIMIC数据增强处理脚本
- `compare_preprocessing.py` - 预处理方法对比工具

---

## 💡 最后建议

1. **先小规模测试**：在100-1000个样本上测试新方法
2. **记录所有参数**：便于论文写作和结果复现
3. **保存中间结果**：方便调试和分析
4. **做好版本控制**：使用git管理代码变更

**祝你实验顺利！有问题随时问我。** 🚀
