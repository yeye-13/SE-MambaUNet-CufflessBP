# 快速测试指南

## 概述

提供了三种方式来快速测试整个训练流程，使用少量数据（~900样本）在20秒内完成验证。

## 方法1：使用批处理脚本（推荐 - Windows）

### 运行方式

双击运行 `quick_test.bat` 文件，或在命令行中执行：

```bash
quick_test.bat
```

### 配置

```
训练集: 500 样本
验证集: 200 样本
测试集: 200 样本
Batch size: 32
Epochs: 2
预计时间: ~20秒
```

### 优点

- ✅ 最简单，双击即可运行
- ✅ 自动设置所有参数
- ✅ 显示进度和结果
- ✅ 完成后自动暂停，可查看结果

## 方法2：使用Python脚本

### 运行方式

```bash
cd SE-MambaUNet_BP
python train_quick_test.py
```

### 说明

- 内部调用 `train_simple.py` 并传递预设参数
- 适合需要在Python环境中集成的场景

## 方法3：直接使用命令行参数

### 运行方式

```bash
cd SE-MambaUNet_BP

python train_simple.py \
    --max_train_samples 500 \
    --max_val_samples 200 \
    --max_test_samples 200 \
    --batch_size 32 \
    --epochs 2 \
    --save_dir checkpoints_quick_test
```

### 优点

- ✅ 最灵活，可以自定义任何参数
- ✅ 适合调试和实验

## 测试流程

### 1. 数据加载

```
加载数据集...
⚠ 使用数据子集模式（快速测试）
Loaded UCI dataset: 500/143949 samples from train_uci_custom.h5 (限制模式)
  归一化方法: global_minmax
  ABP范围: [40.0, 200.0] mmHg
Loaded UCI dataset: 200/55304 samples from val_uci_custom.h5 (限制模式)
  归一化方法: global_minmax
  ABP范围: [40.0, 200.0] mmHg
Loaded UCI dataset: 200/65671 samples from test_uci_custom.h5 (限制模式)
  归一化方法: global_minmax
  ABP范围: [40.0, 200.0] mmHg
✓ 训练集: 500 样本
✓ 验证集: 200 样本
✓ 测试集: 200 样本
```

### 2. 模型创建

```
创建模型...
✓ 模型参数数量: 503,809
```

### 3. 训练过程

```
开始训练...
============================================================
Epoch 1: 100%|████████████| 16/16 [00:06<00:00, 2.5it/s]
Validation: 100%|█████████| 7/7 [00:03<00:00, 2.3it/s]

Epoch 1/2:
  训练 - Loss: 0.XXXX, MAE(归一化): 0.XXXX, MAE(mmHg): XX.XX
  验证 - Loss: 0.XXXX, MAE(归一化): 0.XXXX, MAE(mmHg): XX.XX
  BP指标 (真实mmHg):
    SBP MAE: XX.XX ± X.XX mmHg
    DBP MAE: XX.XX ± X.XX mmHg
  ✓ 保存最佳模型到 checkpoints_quick_test\best_model.pth
============================================================
```

### 4. 测试评估

```
在测试集上评估...
Validation: 100%|█████████| 7/7 [00:03<00:00, 2.3it/s]

测试集结果:
  Loss: 0.XXXX, MAE(归一化): 0.XXXX, MAE(mmHg): XX.XX
  BP指标 (真实mmHg):
    SBP MAE: XX.XX ± X.XX mmHg
    DBP MAE: XX.XX ± X.XX mmHg

✓ 流程验证完成!
```

## 预期结果

### 时间分布

```
数据加载: ~2秒
模型创建: ~1秒
Epoch 1训练: ~6秒
Epoch 1验证: ~3秒
Epoch 2训练: ~6秒
Epoch 2验证: ~3秒
测试评估: ~3秒
总计: ~24秒
```

### 性能指标

由于使用少量数据和少量epoch，性能不会很好，但可以验证流程：

```
预期范围（快速测试）:
- SBP MAE: 15-30 mmHg
- DBP MAE: 10-20 mmHg

注意：这只是流程验证，不代表最终性能！
```

## 不同测试方案对比

| 方案 | 样本数 | Epochs | Batch Size | 预计时间 | 用途 |
|------|--------|--------|------------|----------|------|
| **极速测试** | 500/200/200 | 2 | 32 | ~20秒 | 验证流程 |
| **快速测试** | 5000/2000/2000 | 3 | 32 | ~5分钟 | 初步性能 |
| **中等测试** | 20000/8000/8000 | 5 | 32 | ~30分钟 | 性能评估 |
| **完整训练** | 全部 | 10 | 32 | ~5小时 | 最佳性能 |

## 自定义测试

如果需要自定义参数，可以修改命令：

### 更快的测试（~10秒）

```bash
python train_simple.py \
    --max_train_samples 200 \
    --max_val_samples 100 \
    --max_test_samples 100 \
    --batch_size 32 \
    --epochs 1
```

### 更准确的测试（~5分钟）

```bash
python train_simple.py \
    --max_train_samples 5000 \
    --max_val_samples 2000 \
    --max_test_samples 2000 \
    --batch_size 32 \
    --epochs 3
```

### 使用更小的模型（更快）

```bash
python train_simple.py \
    --max_train_samples 500 \
    --max_val_samples 200 \
    --max_test_samples 200 \
    --batch_size 32 \
    --epochs 2 \
    --base_channels 16 \
    --depth 2
```

## 故障排除

### 问题1：找不到数据文件

```
✗ 错误: Data file not found: F:\BP_ABP\dataset\train_uci_custom.h5
```

**解决方案：** 先运行数据处理脚本

```bash
python SE-MambaUNet_BP/process_uci_custom.py
```

### 问题2：显存不足

```
RuntimeError: CUDA out of memory
```

**解决方案：** 减小batch size或使用CPU

```bash
python train_simple.py ... --batch_size 16 --device cpu
```

### 问题3：归一化参数缺失

```
⚠ 警告: 数据集使用旧的归一化方法，BP MAE可能不准确
```

**解决方案：** 重新生成数据集

```bash
# 删除旧数据
del F:\BP_ABP\dataset\*_uci_custom.h5

# 重新处理
python SE-MambaUNet_BP/process_uci_custom.py
```

## 检查点

快速测试会保存模型到 `checkpoints_quick_test/best_model.pth`

如果需要加载模型：

```python
import torch

checkpoint = torch.load('checkpoints_quick_test/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
```

## 下一步

快速测试通过后，可以：

1. **运行完整训练**
   ```bash
   python train_simple.py --epochs 10 --batch_size 32
   ```

2. **调整超参数**
   - 学习率：`--lr 5e-4`
   - 模型大小：`--base_channels 64 --depth 4`
   - Batch size：`--batch_size 64`

3. **使用更复杂的模型**
   - 查看 `train.py` 使用完整的SE-MambaUNet模型

## 总结

- ✅ 使用 `quick_test.bat` 最简单（Windows）
- ✅ 20秒内验证整个流程
- ✅ 确保数据处理、模型训练、评估都正常
- ✅ 验证BP MAE计算正确（真实mmHg值）
- ⚠️ 性能指标仅供参考，完整训练才能获得最佳性能
