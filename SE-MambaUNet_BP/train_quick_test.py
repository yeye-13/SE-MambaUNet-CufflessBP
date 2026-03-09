"""
快速测试脚本 - 极速验证整个训练流程
基于 train_simple.py，使用少量数据快速测试

配置：
- 训练集: 500 样本
- 验证集: 200 样本  
- 测试集: 200 样本
- Batch size: 32
- Epochs: 2

预计时间: ~20秒
"""
import os
import sys

# 设置固定参数
QUICK_TEST_CONFIG = {
    'max_train_samples': 500,
    'max_val_samples': 200,
    'max_test_samples': 200,
    'batch_size': 32,
    'epochs': 2,
    'base_channels': 32,
    'depth': 3,
    'lr': 1e-3,
    'save_dir': 'checkpoints_quick_test'
}

def main():
    print("=" * 70)
    print("🚀 快速测试脚本 - 极速验证训练流程")
    print("=" * 70)
    print("\n配置信息:")
    print(f"  训练集样本: {QUICK_TEST_CONFIG['max_train_samples']}")
    print(f"  验证集样本: {QUICK_TEST_CONFIG['max_val_samples']}")
    print(f"  测试集样本: {QUICK_TEST_CONFIG['max_test_samples']}")
    print(f"  Batch size: {QUICK_TEST_CONFIG['batch_size']}")
    print(f"  训练轮数: {QUICK_TEST_CONFIG['epochs']}")
    print(f"  预计时间: ~20秒")
    print("=" * 70)
    
    # 构建命令行参数
    args = [
        'python',
        os.path.join(os.path.dirname(__file__), 'train_simple.py'),
        '--max_train_samples', str(QUICK_TEST_CONFIG['max_train_samples']),
        '--max_val_samples', str(QUICK_TEST_CONFIG['max_val_samples']),
        '--max_test_samples', str(QUICK_TEST_CONFIG['max_test_samples']),
        '--batch_size', str(QUICK_TEST_CONFIG['batch_size']),
        '--epochs', str(QUICK_TEST_CONFIG['epochs']),
        '--base_channels', str(QUICK_TEST_CONFIG['base_channels']),
        '--depth', str(QUICK_TEST_CONFIG['depth']),
        '--lr', str(QUICK_TEST_CONFIG['lr']),
        '--save_dir', QUICK_TEST_CONFIG['save_dir']
    ]
    
    # 执行训练脚本
    import subprocess
    result = subprocess.run(args, cwd=os.path.dirname(__file__) or '.')
    
    if result.returncode == 0:
        print("\n" + "=" * 70)
        print("✅ 快速测试完成！")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("❌ 测试失败，请检查错误信息")
        print("=" * 70)
    
    return result.returncode

if __name__ == '__main__':
    sys.exit(main())
