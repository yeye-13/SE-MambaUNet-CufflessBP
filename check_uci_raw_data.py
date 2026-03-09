"""
检查UCI原始数据的结构
"""
import h5py
import numpy as np

# 读取一个Part文件
data_file = r'F:\BP_ABP\dataset\UCI_raw\Part_1.mat'
print(f"读取文件: {data_file}\n")

with h5py.File(data_file, 'r') as f:
    print(f"文件中的键: {list(f.keys())}\n")
    
    # 检查Part_1的结构
    if 'Part_1' in f:
        part_data = f['Part_1']
        print(f"Part_1的形状: {part_data.shape}")
        print(f"Part_1的类型: {part_data.dtype}\n")
        
        # 这是一个引用数组，每个元素指向一个记录
        print(f"Part_1包含 {part_data.shape[1]} 个引用\n")
        
        # 检查前5个记录的结构
        print("前5个记录的详细信息:")
        for i in range(min(5, part_data.shape[1])):
            record_ref = part_data[0, i]
            record = f[record_ref][:]
            
            # 转置
            if record.shape[0] < record.shape[1]:
                record = record.T
            
            print(f"\n记录 {i}:")
            print(f"  形状: {record.shape}")
            print(f"  列数: {record.shape[1]}")
            
            if record.shape[1] >= 2:
                ppg = record[:, 0]
                abp = record[:, 1]
                print(f"  PPG长度: {len(ppg)}, 范围: [{ppg.min():.2f}, {ppg.max():.2f}]")
                print(f"  ABP长度: {len(abp)}, 范围: [{abp.min():.2f}, {abp.max():.2f}]")
                print(f"  时长: {len(ppg)/125:.1f}秒 @ 125Hz")
