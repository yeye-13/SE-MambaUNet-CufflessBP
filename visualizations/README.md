# UCI数据集可视化结果

## 数据集统计

### 训练集 (train_uci_custom.h5)
- **总样本数**: 138,949
- **数据形状**: 
  - dynamic: (138949, 3, 1024) - [PPG, VPG, APG]
  - abp: (138949, 1024)

### 信号统计（归一化后）
- **PPG**: 均值=0.0000, 标准差=1.0000
- **VPG**: 均值=0.0000, 标准差=0.0924
- **APG**: 均值=0.0000, 标准差=0.0137
- **ABP**: 均值=0.0000, 标准差=1.0000

### 血压标签统计（原始单位）
- **SBP**: 均值=50.44, 标准差=13.60, 范围=[1.41, 84.30]
- **DBP**: 均值=-26.79, 标准差=7.68, 范围=[-45.64, -1.04]
- **PP**: 均值=77.23, 标准差=20.55

## 可视化说明

每个样本包含4个子图：
1. **PPG信号**（左上）- 光电容积脉搏波，归一化后
2. **VPG信号**（右上）- PPG的一阶导数
3. **APG信号**（左下）- PPG的二阶导数
4. **ABP信号**（右下）- 动脉血压波形，归一化后，标注SBP/DBP值

## 生成的图片

- `sample_001_Part_1_0.png` - 样本1
- `sample_002_Part_1_0.png` - 样本2
- `sample_003_Part_1_0.png` - 样本3
- `sample_004_Part_1_0.png` - 样本4
- `sample_005_Part_1_0.png` - 样本5

## 如何使用

### 查看更多样本
```bash
python SE-MambaUNet_BP/visualize_processed_data.py --n_samples 10
```

### 查看验证集
```bash
python SE-MambaUNet_BP/visualize_processed_data.py --data_file F:\BP_ABP\dataset\val_uci_custom.h5 --n_samples 5
```

### 查看测试集
```bash
python SE-MambaUNet_BP/visualize_processed_data.py --data_file F:\BP_ABP\dataset\test_uci_custom.h5 --n_samples 5
```

### 生成对比图
```bash
python SE-MambaUNet_BP/visualize_processed_data.py --n_samples 5 --comparison
```

## 注意事项

⚠️ **UCI数据集的血压标签不是mmHg单位**
- SBP和DBP的值是原始ABP信号的单位（归一化前）
- 这些值不能直接作为真实血压使用
- 如果需要真实血压值，需要了解UCI数据集的标定信息
