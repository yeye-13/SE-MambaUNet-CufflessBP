"""
可视化处理后的UCI数据集
查看PPG、VPG、APG和ABP波形
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

def visualize_samples(data_file, n_samples=5, save_dir='visualizations'):
    """
    可视化处理后的数据样本
    
    Args:
        data_file: HDF5文件路径
        n_samples: 要可视化的样本数量
        save_dir: 保存图片的目录
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"正在读取数据: {data_file}")
    
    with h5py.File(data_file, 'r') as f:
        # 读取数据集信息
        total_samples = f['dynamic'].shape[0]
        print(f"总样本数: {total_samples}")
        print(f"数据形状: dynamic={f['dynamic'].shape}, abp={f['abp'].shape}")
        
        # 读取前n个样本
        n_samples = min(n_samples, total_samples)
        dynamic = f['dynamic'][:n_samples]  # (n, 3, 1024)
        abp = f['abp'][:n_samples]          # (n, 1024)
        sbp = f['sbp'][:n_samples]
        dbp = f['dbp'][:n_samples]
        
        # 如果有patient_ids，也读取
        if 'patient_ids' in f:
            patient_ids = [pid.decode('ascii') if isinstance(pid, bytes) else str(pid) 
                          for pid in f['patient_ids'][:n_samples]]
        else:
            patient_ids = [f'sample_{i}' for i in range(n_samples)]
    
    print(f"\n开始可视化 {n_samples} 个样本...")
    
    # 为每个样本创建单独的图
    for i in range(n_samples):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'样本 {i+1}/{n_samples} - {patient_ids[i]}\nSBP={sbp[i]:.2f}, DBP={dbp[i]:.2f}', 
                     fontsize=14, fontweight='bold')
        
        # 时间轴（秒）
        fs = 125  # 采样频率
        time = np.arange(1024) / fs
        
        # 1. PPG信号
        axes[0, 0].plot(time, dynamic[i, 0, :], 'b-', linewidth=1, label='PPG')
        axes[0, 0].set_title('PPG信号（归一化后）', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('时间 (秒)')
        axes[0, 0].set_ylabel('幅值')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # 添加统计信息
        ppg_stats = f'均值: {dynamic[i, 0, :].mean():.3f}\n标准差: {dynamic[i, 0, :].std():.3f}'
        axes[0, 0].text(0.02, 0.98, ppg_stats, transform=axes[0, 0].transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 2. VPG信号（一阶导数）
        axes[0, 1].plot(time, dynamic[i, 1, :], 'orange', linewidth=1, label='VPG (1st derivative)')
        axes[0, 1].set_title('VPG信号（一阶导数）', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('时间 (秒)')
        axes[0, 1].set_ylabel('幅值')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        
        # 3. APG信号（二阶导数）
        axes[1, 0].plot(time, dynamic[i, 2, :], 'green', linewidth=1, label='APG (2nd derivative)')
        axes[1, 0].set_title('APG信号（二阶导数）', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('时间 (秒)')
        axes[1, 0].set_ylabel('幅值')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        
        # 4. ABP信号
        axes[1, 1].plot(time, abp[i, :], 'r-', linewidth=1, label='ABP')
        axes[1, 1].set_title(f'ABP信号（归一化后）\nSBP={sbp[i]:.2f}, DBP={dbp[i]:.2f}', 
                            fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('时间 (秒)')
        axes[1, 1].set_ylabel('幅值')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        # 添加统计信息
        abp_stats = f'均值: {abp[i, :].mean():.3f}\n标准差: {abp[i, :].std():.3f}\n范围: [{abp[i, :].min():.3f}, {abp[i, :].max():.3f}]'
        axes[1, 1].text(0.02, 0.98, abp_stats, transform=axes[1, 1].transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
        
        plt.tight_layout()
        
        # 保存图片
        save_path = f'{save_dir}/sample_{i+1:03d}_{patient_ids[i].replace("/", "_")}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 已保存: {save_path}")
    
    print(f"\n所有图片已保存到: {save_dir}/")


def visualize_comparison(data_file, n_samples=3, save_path='comparison.png'):
    """
    在一张图上对比多个样本
    
    Args:
        data_file: HDF5文件路径
        n_samples: 要对比的样本数量
        save_path: 保存路径
    """
    print(f"\n创建对比图...")
    
    with h5py.File(data_file, 'r') as f:
        n_samples = min(n_samples, f['dynamic'].shape[0])
        dynamic = f['dynamic'][:n_samples]
        abp = f['abp'][:n_samples]
        sbp = f['sbp'][:n_samples]
        dbp = f['dbp'][:n_samples]
    
    fig, axes = plt.subplots(n_samples, 4, figsize=(20, 4*n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    fs = 125
    time = np.arange(1024) / fs
    
    for i in range(n_samples):
        # PPG
        axes[i, 0].plot(time, dynamic[i, 0, :], 'b-', linewidth=0.8)
        axes[i, 0].set_title(f'样本{i+1} - PPG')
        axes[i, 0].grid(True, alpha=0.3)
        if i == n_samples - 1:
            axes[i, 0].set_xlabel('时间 (秒)')
        
        # VPG
        axes[i, 1].plot(time, dynamic[i, 1, :], 'orange', linewidth=0.8)
        axes[i, 1].set_title(f'样本{i+1} - VPG')
        axes[i, 1].grid(True, alpha=0.3)
        axes[i, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        if i == n_samples - 1:
            axes[i, 1].set_xlabel('时间 (秒)')
        
        # APG
        axes[i, 2].plot(time, dynamic[i, 2, :], 'green', linewidth=0.8)
        axes[i, 2].set_title(f'样本{i+1} - APG')
        axes[i, 2].grid(True, alpha=0.3)
        axes[i, 2].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        if i == n_samples - 1:
            axes[i, 2].set_xlabel('时间 (秒)')
        
        # ABP
        axes[i, 3].plot(time, abp[i, :], 'r-', linewidth=0.8)
        axes[i, 3].set_title(f'样本{i+1} - ABP (SBP={sbp[i]:.1f}, DBP={dbp[i]:.1f})')
        axes[i, 3].grid(True, alpha=0.3)
        if i == n_samples - 1:
            axes[i, 3].set_xlabel('时间 (秒)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ 对比图已保存: {save_path}")


def print_statistics(data_file):
    """
    打印数据集统计信息
    
    Args:
        data_file: HDF5文件路径
    """
    print(f"\n{'='*60}")
    print(f"数据集统计: {data_file}")
    print(f"{'='*60}")
    
    with h5py.File(data_file, 'r') as f:
        print(f"\n数据集大小:")
        print(f"  样本数: {f['dynamic'].shape[0]}")
        print(f"  dynamic形状: {f['dynamic'].shape}")
        print(f"  abp形状: {f['abp'].shape}")
        
        # 读取所有数据的统计（采样，避免内存问题）
        sample_size = min(10000, f['dynamic'].shape[0])
        dynamic_sample = f['dynamic'][:sample_size]
        abp_sample = f['abp'][:sample_size]
        sbp_sample = f['sbp'][:sample_size]
        dbp_sample = f['dbp'][:sample_size]
        
        print(f"\n信号统计（基于前{sample_size}个样本）:")
        print(f"  PPG - 均值: {dynamic_sample[:, 0, :].mean():.4f}, 标准差: {dynamic_sample[:, 0, :].std():.4f}")
        print(f"  VPG - 均值: {dynamic_sample[:, 1, :].mean():.4f}, 标准差: {dynamic_sample[:, 1, :].std():.4f}")
        print(f"  APG - 均值: {dynamic_sample[:, 2, :].mean():.4f}, 标准差: {dynamic_sample[:, 2, :].std():.4f}")
        print(f"  ABP - 均值: {abp_sample.mean():.4f}, 标准差: {abp_sample.std():.4f}")
        
        print(f"\n血压标签统计:")
        print(f"  SBP - 均值: {sbp_sample.mean():.2f}, 标准差: {sbp_sample.std():.2f}")
        print(f"        范围: [{sbp_sample.min():.2f}, {sbp_sample.max():.2f}]")
        print(f"  DBP - 均值: {dbp_sample.mean():.2f}, 标准差: {dbp_sample.std():.2f}")
        print(f"        范围: [{dbp_sample.min():.2f}, {dbp_sample.max():.2f}]")
        print(f"  PP  - 均值: {(sbp_sample - dbp_sample).mean():.2f}, 标准差: {(sbp_sample - dbp_sample).std():.2f}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='可视化处理后的UCI数据集')
    parser.add_argument('--data_file', type=str, 
                        default=r'F:\BP_ABP\dataset\train_uci_custom.h5',
                        help='HDF5数据文件路径')
    parser.add_argument('--n_samples', type=int, default=5,
                        help='要可视化的样本数量')
    parser.add_argument('--save_dir', type=str, default='visualizations',
                        help='保存图片的目录')
    parser.add_argument('--comparison', action='store_true',
                        help='是否生成对比图')
    
    args = parser.parse_args()
    
    # 打印统计信息
    print_statistics(args.data_file)
    
    # 可视化单个样本
    visualize_samples(args.data_file, args.n_samples, args.save_dir)
    
    # 生成对比图
    if args.comparison:
        visualize_comparison(args.data_file, n_samples=3, 
                           save_path=f'{args.save_dir}/comparison.png')
    
    print(f"\n{'='*60}")
    print("可视化完成！")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
