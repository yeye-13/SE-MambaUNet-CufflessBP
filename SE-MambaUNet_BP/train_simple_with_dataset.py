"""
使用dataset.py的训练脚本 - 展示如何使用统一的数据加载器
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# 导入统一的数据加载器
from dataset import create_data_loaders

# 直接导入SimpleUNet
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))
from simple_unet import SimpleUNet


def parse_args():
    parser = argparse.ArgumentParser(description='使用dataset.py的训练脚本')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, 
                        default=r'F:\BP_ABP\dataset',
                        help='数据目录')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载线程数')
    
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


def calculate_bp_from_waveform(waveform):
    """从ABP波形中提取SBP和DBP"""
    if waveform.dim() == 3:
        waveform = waveform.squeeze(1)
    sbp = torch.max(waveform, dim=1)[0]
    dbp = torch.min(waveform, dim=1)[0]
    return sbp, dbp


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch in pbar:
        dynamic = batch['dynamic'].to(device)
        target = batch['label'].to(device)
        
        optimizer.zero_grad()
        output = model(dynamic)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        mae = torch.mean(torch.abs(output - target)).item()
        total_mae += mae
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'mae': f'{mae:.4f}'})
    
    return total_loss / len(train_loader), total_mae / len(train_loader)


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    
    all_pred_sbp, all_pred_dbp = [], []
    all_true_sbp, all_true_dbp = [], []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            dynamic = batch['dynamic'].to(device)
            target = batch['label'].to(device)
            
            output = model(dynamic)
            loss = criterion(output, target)
            total_loss += loss.item()
            
            mae = torch.mean(torch.abs(output - target)).item()
            total_mae += mae
            
            pred_sbp, pred_dbp = calculate_bp_from_waveform(output)
            true_sbp, true_dbp = calculate_bp_from_waveform(target)
            
            all_pred_sbp.append(pred_sbp.cpu())
            all_pred_dbp.append(pred_dbp.cpu())
            all_true_sbp.append(true_sbp.cpu())
            all_true_dbp.append(true_dbp.cpu())
    
    all_pred_sbp = torch.cat(all_pred_sbp)
    all_pred_dbp = torch.cat(all_pred_dbp)
    all_true_sbp = torch.cat(all_true_sbp)
    all_true_dbp = torch.cat(all_true_dbp)
    
    return {
        'loss': total_loss / len(val_loader),
        'mae': total_mae / len(val_loader),
        'sbp_mae': torch.mean(torch.abs(all_pred_sbp - all_true_sbp)).item(),
        'dbp_mae': torch.mean(torch.abs(all_pred_dbp - all_true_dbp)).item(),
        'sbp_std': torch.std(all_pred_sbp - all_true_sbp).item(),
        'dbp_std': torch.std(all_pred_dbp - all_true_dbp).item()
    }


def main():
    args = parse_args()
    
    print("=" * 60)
    print("使用dataset.py的训练脚本")
    print("=" * 60)
    print(f"设备: {args.device}")
    print(f"数据目录: {args.data_dir}")
    print("=" * 60)
    
    device = torch.device(args.device)
    
    # 使用统一的数据加载器 - 自动检测数据集类型
    print("\n创建数据加载器...")
    try:
        data_loaders = create_data_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            dataset_type='auto'  # 自动检测：uci_custom, mimic, mimic_enhanced, 或 standard
        )
        
        print(f"✓ 训练集: {len(data_loaders['train'].dataset)} 样本")
        print(f"✓ 验证集: {len(data_loaders['val'].dataset)} 样本")
        print(f"✓ 测试集: {len(data_loaders['test'].dataset)} 样本")
        
    except Exception as e:
        print(f"✗ 错误: {e}")
        return
    
    # 创建模型
    print("\n创建模型...")
    model = SimpleUNet(
        in_channels=3,
        out_channels=1,
        base_channels=args.base_channels,
        depth=args.depth
    ).to(device)
    
    print(f"✓ 模型参数数量: {model.get_num_params():,}")
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 训练循环
    print("\n开始训练...")
    print("=" * 60)
    
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_mae = train_epoch(
            model, data_loaders['train'], criterion, optimizer, device, epoch
        )
        
        val_metrics = validate(model, data_loaders['val'], criterion, device)
        
        print(f"\nEpoch {epoch}/{args.epochs}:")
        print(f"  训练 - Loss: {train_loss:.4f}, MAE: {train_mae:.4f}")
        print(f"  验证 - Loss: {val_metrics['loss']:.4f}, MAE: {val_metrics['mae']:.4f}")
        print(f"  BP指标:")
        print(f"    SBP MAE: {val_metrics['sbp_mae']:.2f} ± {val_metrics['sbp_std']:.2f} mmHg")
        print(f"    DBP MAE: {val_metrics['dbp_mae']:.2f} ± {val_metrics['dbp_std']:.2f} mmHg")
        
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
    
    # 测试集评估
    print("\n在测试集上评估...")
    checkpoint = torch.load(os.path.join(args.save_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = validate(model, data_loaders['test'], criterion, device)
    
    print("\n测试集结果:")
    print(f"  Loss: {test_metrics['loss']:.4f}, MAE: {test_metrics['mae']:.4f}")
    print(f"  BP指标:")
    print(f"    SBP MAE: {test_metrics['sbp_mae']:.2f} ± {test_metrics['sbp_std']:.2f} mmHg")
    print(f"    DBP MAE: {test_metrics['dbp_mae']:.2f} ± {test_metrics['dbp_std']:.2f} mmHg")
    
    print("\n✓ 流程验证完成!")


if __name__ == '__main__':
    main()
