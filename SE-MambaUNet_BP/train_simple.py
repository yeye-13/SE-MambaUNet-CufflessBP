"""
简化的训练脚本 - 用于快速验证数据处理和训练流程
使用简单的U-Net模型
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import h5py

# 直接导入SimpleUNet，避免通过models包导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))
from simple_unet import SimpleUNet


class UCICustomDataset(Dataset):
    """
    加载自定义处理的UCI数据集
    数据格式: HDF5文件，包含预处理好的3通道输入和ABP标签
    """
    
    def __init__(self, file_path: str, transform=None, max_samples=None):
        self.file_path = file_path
        self.transform = transform
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Data file not found: {self.file_path}")
        
        # 读取数据长度和归一化参数
        with h5py.File(self.file_path, 'r') as f:
            total_length = f['dynamic'].shape[0]
            
            # 读取归一化参数
            if 'abp_min' in f.attrs and 'abp_max' in f.attrs:
                self.abp_min = float(f.attrs['abp_min'])
                self.abp_max = float(f.attrs['abp_max'])
                self.abp_normalization = f.attrs.get('abp_normalization', 'unknown')
            else:
                # 兼容旧数据：假设使用了逐样本归一化
                self.abp_min = None
                self.abp_max = None
                self.abp_normalization = 'per_sample_zscore'
                print(f"⚠ 警告: 未找到归一化参数，假设使用旧的逐样本归一化")
            
            # 如果指定了max_samples，则限制数据量
            if max_samples is not None and max_samples > 0:
                self.length = min(max_samples, total_length)
                print(f"Loaded UCI dataset: {self.length}/{total_length} samples from {file_path} (限制模式)")
            else:
                self.length = total_length
                print(f"Loaded UCI dataset: {self.length} samples from {file_path}")
            
            # 打印归一化信息
            if self.abp_min is not None:
                print(f"  归一化方法: {self.abp_normalization}")
                print(f"  ABP范围: [{self.abp_min}, {self.abp_max}] mmHg")
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as f:
            # 读取预处理好的数据
            dynamic = f['dynamic'][idx].astype(np.float32)  # (3, 1024)
            abp = f['abp'][idx].astype(np.float32)          # (1024,)
            sbp = float(f['sbp'][idx])
            dbp = float(f['dbp'][idx])
            
            # 可选：读取ID信息
            patient_id = f['patient_ids'][idx].decode('ascii') if 'patient_ids' in f else f'sample_{idx}'
            segment_id = f['segment_ids'][idx].decode('ascii') if 'segment_ids' in f else f'seg_{idx}'
        
        sample = {
            'dynamic': torch.from_numpy(dynamic),           # (3, 1024)
            'label': torch.from_numpy(abp[None, :]),        # (1, 1024)
            'sbp': sbp,
            'dbp': dbp,
            'patient_id': patient_id,
            'segment_id': segment_id
        }
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample


def collate_fn(batch):
    """批处理函数"""
    batched_data = {}
    for key in batch[0].keys():
        if key in ['patient_id', 'segment_id']:
            batched_data[key] = [sample[key] for sample in batch]
        elif torch.is_tensor(batch[0][key]):
            batched_data[key] = torch.stack([sample[key] for sample in batch])
        elif isinstance(batch[0][key], (int, float)):
            batched_data[key] = torch.tensor([sample[key] for sample in batch])
        else:
            batched_data[key] = [sample[key] for sample in batch]
    
    return batched_data


def parse_args():
    parser = argparse.ArgumentParser(description='简单训练脚本 - 验证流程')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, 
                        default=r'F:\BP_ABP\dataset',
                        help='数据目录')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载线程数')
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='训练集最大样本数（用于快速测试，None表示使用全部数据）')
    parser.add_argument('--max_val_samples', type=int, default=None,
                        help='验证集最大样本数（用于快速测试，None表示使用全部数据）')
    parser.add_argument('--max_test_samples', type=int, default=None,
                        help='测试集最大样本数（用于快速测试，None表示使用全部数据）')
    
    # 模型参数
    parser.add_argument('--base_channels', type=int, default=32,
                        help='基础通道数')
    parser.add_argument('--depth', type=int, default=3,
                        help='U-Net深度')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=5,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='学习率')
    parser.add_argument('--device', type=str, 
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='设备')
    
    # 保存参数
    parser.add_argument('--save_dir', type=str, default='checkpoints_simple',
                        help='模型保存目录')
    
    return parser.parse_args()


def denormalize_abp(abp_normalized, abp_min, abp_max):
    """
    反归一化ABP信号
    
    Args:
        abp_normalized: 归一化的ABP [0, 1]
        abp_min: 归一化最小值
        abp_max: 归一化最大值
    
    Returns:
        真实的ABP信号（mmHg）
    """
    return abp_normalized * (abp_max - abp_min) + abp_min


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
        waveform = waveform.squeeze(1)  # [B, L]
    
    # 如果提供了归一化参数，先反归一化
    if abp_min is not None and abp_max is not None:
        waveform = denormalize_abp(waveform, abp_min, abp_max)
    
    # 提取SBP和DBP
    sbp = torch.max(waveform, dim=1)[0]
    dbp = torch.min(waveform, dim=1)[0]
    
    return sbp, dbp


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, abp_min=None, abp_max=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    total_mae_mmhg = 0.0  # 真实mmHg空间的MAE
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        # 数据移到设备
        dynamic = batch['dynamic'].to(device)  # [B, 3, L]
        target = batch['label'].to(device)     # [B, 1, L]
        
        # 前向传播
        optimizer.zero_grad()
        output = model(dynamic)  # [B, 1, L]
        
        # 计算损失（归一化空间）
        loss = criterion(output, target)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        mae = torch.mean(torch.abs(output - target)).item()
        total_mae += mae
        
        # 计算真实mmHg空间的MAE
        if abp_min is not None and abp_max is not None:
            output_mmhg = denormalize_abp(output, abp_min, abp_max)
            target_mmhg = denormalize_abp(target, abp_min, abp_max)
            mae_mmhg = torch.mean(torch.abs(output_mmhg - target_mmhg)).item()
            total_mae_mmhg += mae_mmhg
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'mae': f'{mae:.4f}'
        })
    
    avg_loss = total_loss / len(train_loader)
    avg_mae = total_mae / len(train_loader)
    avg_mae_mmhg = total_mae_mmhg / len(train_loader) if abp_min is not None else None
    
    return avg_loss, avg_mae, avg_mae_mmhg


def validate(model, val_loader, criterion, device, abp_min=None, abp_max=None):
    """验证"""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_mae_mmhg = 0.0
    
    # 用于计算BP指标
    all_pred_sbp = []
    all_pred_dbp = []
    all_true_sbp = []
    all_true_dbp = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            # 数据移到设备
            dynamic = batch['dynamic'].to(device)
            target = batch['label'].to(device)
            
            # 前向传播
            output = model(dynamic)
            
            # 计算损失（归一化空间）
            loss = criterion(output, target)
            total_loss += loss.item()
            
            # 计算MAE（归一化空间）
            mae = torch.mean(torch.abs(output - target)).item()
            total_mae += mae
            
            # 计算真实mmHg空间的MAE
            if abp_min is not None and abp_max is not None:
                output_mmhg = denormalize_abp(output, abp_min, abp_max)
                target_mmhg = denormalize_abp(target, abp_min, abp_max)
                mae_mmhg = torch.mean(torch.abs(output_mmhg - target_mmhg)).item()
                total_mae_mmhg += mae_mmhg
            
            # 提取BP值（使用真实标签，更准确）
            true_sbp = batch['sbp']  # 真实mmHg值
            true_dbp = batch['dbp']  # 真实mmHg值
            
            # 从预测波形中提取BP（需要反归一化）
            pred_sbp, pred_dbp = calculate_bp_from_waveform(output, abp_min, abp_max)
            
            all_pred_sbp.append(pred_sbp.cpu())
            all_pred_dbp.append(pred_dbp.cpu())
            all_true_sbp.append(true_sbp.cpu())
            all_true_dbp.append(true_dbp.cpu())
    
    # 计算平均指标
    avg_loss = total_loss / len(val_loader)
    avg_mae = total_mae / len(val_loader)
    avg_mae_mmhg = total_mae_mmhg / len(val_loader) if abp_min is not None else None
    
    # 计算BP指标
    all_pred_sbp = torch.cat(all_pred_sbp)
    all_pred_dbp = torch.cat(all_pred_dbp)
    all_true_sbp = torch.cat(all_true_sbp)
    all_true_dbp = torch.cat(all_true_dbp)
    
    sbp_mae = torch.mean(torch.abs(all_pred_sbp - all_true_sbp)).item()
    dbp_mae = torch.mean(torch.abs(all_pred_dbp - all_true_dbp)).item()
    
    sbp_std = torch.std(all_pred_sbp - all_true_sbp).item()
    dbp_std = torch.std(all_pred_dbp - all_true_dbp).item()
    
    return {
        'loss': avg_loss,
        'mae': avg_mae,
        'mae_mmhg': avg_mae_mmhg,
        'sbp_mae': sbp_mae,
        'dbp_mae': dbp_mae,
        'sbp_std': sbp_std,
        'dbp_std': dbp_std
    }


def main():
    args = parse_args()
    
    print("=" * 60)
    print("简单训练脚本 - 验证数据处理和训练流程")
    print("=" * 60)
    print(f"设备: {args.device}")
    print(f"数据目录: {args.data_dir}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练轮数: {args.epochs}")
    print("=" * 60)
    
    # 设置设备
    device = torch.device(args.device)
    
    # 创建数据集
    print("\n加载数据集...")
    if args.max_train_samples or args.max_val_samples or args.max_test_samples:
        print("⚠ 使用数据子集模式（快速测试）")
    
    try:
        train_dataset = UCICustomDataset(
            os.path.join(args.data_dir, 'train_uci_custom.h5'),
            max_samples=args.max_train_samples
        )
        val_dataset = UCICustomDataset(
            os.path.join(args.data_dir, 'val_uci_custom.h5'),
            max_samples=args.max_val_samples
        )
        test_dataset = UCICustomDataset(
            os.path.join(args.data_dir, 'test_uci_custom.h5'),
            max_samples=args.max_test_samples
        )
        
        print(f"✓ 训练集: {len(train_dataset)} 样本")
        print(f"✓ 验证集: {len(val_dataset)} 样本")
        print(f"✓ 测试集: {len(test_dataset)} 样本")
        
        # 获取归一化参数（从训练集）
        abp_min = train_dataset.abp_min
        abp_max = train_dataset.abp_max
        
        if abp_min is None or abp_max is None:
            print("\n⚠ 警告: 数据集使用旧的归一化方法，BP MAE可能不准确")
            print("   建议重新运行 process_uci_custom.py 生成新数据集")
        
    except FileNotFoundError as e:
        print(f"✗ 错误: {e}")
        print("\n请先运行数据处理脚本:")
        print("  python SE-MambaUNet_BP/process_uci_custom.py")
        return
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    # 创建模型
    print("\n创建模型...")
    model = SimpleUNet(
        in_channels=3,
        out_channels=1,
        base_channels=args.base_channels,
        depth=args.depth
    ).to(device)
    
    print(f"✓ 模型参数数量: {model.get_num_params():,}")
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 训练循环
    print("\n开始训练...")
    print("=" * 60)
    
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss, train_mae, train_mae_mmhg = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, abp_min, abp_max
        )
        
        # 验证
        val_metrics = validate(model, val_loader, criterion, device, abp_min, abp_max)
        
        # 打印结果
        print(f"\nEpoch {epoch}/{args.epochs}:")
        print(f"  训练 - Loss: {train_loss:.4f}, MAE(归一化): {train_mae:.4f}", end='')
        if train_mae_mmhg is not None:
            print(f", MAE(mmHg): {train_mae_mmhg:.2f}")
        else:
            print()
        
        print(f"  验证 - Loss: {val_metrics['loss']:.4f}, MAE(归一化): {val_metrics['mae']:.4f}", end='')
        if val_metrics['mae_mmhg'] is not None:
            print(f", MAE(mmHg): {val_metrics['mae_mmhg']:.2f}")
        else:
            print()
        
        print(f"  BP指标 (真实mmHg):")
        print(f"    SBP MAE: {val_metrics['sbp_mae']:.2f} ± {val_metrics['sbp_std']:.2f} mmHg")
        print(f"    DBP MAE: {val_metrics['dbp_mae']:.2f} ± {val_metrics['dbp_std']:.2f} mmHg")
        
        # 保存最佳模型
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            checkpoint_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_metrics': val_metrics
            }, checkpoint_path)
            print(f"  ✓ 保存最佳模型到 {checkpoint_path}")
        
        print("=" * 60)
    
    print("\n训练完成!")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    
    # 在测试集上评估
    print("\n在测试集上评估...")
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    # 加载最佳模型
    checkpoint = torch.load(os.path.join(args.save_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = validate(model, test_loader, criterion, device, abp_min, abp_max)
    
    print("\n测试集结果:")
    print(f"  Loss: {test_metrics['loss']:.4f}, MAE(归一化): {test_metrics['mae']:.4f}", end='')
    if test_metrics['mae_mmhg'] is not None:
        print(f", MAE(mmHg): {test_metrics['mae_mmhg']:.2f}")
    else:
        print()
    
    print(f"  BP指标 (真实mmHg):")
    print(f"    SBP MAE: {test_metrics['sbp_mae']:.2f} ± {test_metrics['sbp_std']:.2f} mmHg")
    print(f"    DBP MAE: {test_metrics['dbp_mae']:.2f} ± {test_metrics['dbp_std']:.2f} mmHg")
    
    print("\n✓ 流程验证完成!")


if __name__ == '__main__':
    main()
