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
        
        # 获取第一个引用
        first_ref = part_data[0, 0]
        first_record = f[first_ref][:]
        
        print(f"第一个引用指向的数据形状: {first_record.shape}")
        print(f"这是一个包含所有记录的大数组！\n")
        
        # 转置
        if first_record.shape[0] < first_record.shape[1]:
            first_record = first_record.T
        
        print(f"转置后形状: {first_record.shape}")
        print(f"  行数（样本数）: {first_record.shape[0]}")
        print(f"  列数（通道数）: {first_record.shape[1]}\n")
        
        # 检查是否有第三列（可能是标记列）
        if first_record.shape[1] >= 3:
            col3 = first_record[:, 2]
            unique_values = np.unique(col3)
            print(f"第3列的唯一值数量: {len(unique_values)}")
            print(f"第3列的前20个唯一值: {unique_values[:20]}")
            
            # 检查第3列是否是记录分隔符
            if len(unique_values) > 100:
                print(f"\n✓ 第3列是记录ID！共有 {len(unique_values)} 条记录\n")
                
                # 统计每个记录的长度
                print("前10条记录的长度:")
                for i, val in enumerate(unique_values[:10]):
                    length = np.sum(col3 == val)
                    print(f"  记录 {i}: {length}个样本 ({length/125:.1f}秒)")
        
        # 检查PPG和ABP
        ppg = first_record[:, 0]
        abp = first_record[:, 1]
        print(f"\n整个Part_1的信号范围:")
        print(f"  PPG: [{ppg.min():.2f}, {ppg.max():.2f}]")
        print(f"  ABP: [{abp.min():.2f}, {abp.max():.2f}]")
