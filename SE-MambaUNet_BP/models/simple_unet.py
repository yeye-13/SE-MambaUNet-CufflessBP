"""
简单的1D U-Net模型用于血压波形回归
用于快速验证数据处理和训练流程
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1dBlock(nn.Module):
    """1D卷积块：Conv -> BatchNorm -> ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DownBlock(nn.Module):
    """下采样块：两个卷积块 + MaxPool"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = Conv1dBlock(in_channels, out_channels)
        self.conv2 = Conv1dBlock(out_channels, out_channels)
        self.pool = nn.MaxPool1d(2)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        skip = x
        x = self.pool(x)
        return x, skip


class UpBlock(nn.Module):
    """上采样块：上采样 + 拼接 + 两个卷积块"""
    def __init__(self, in_channels, out_channels, skip_channels):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=2, stride=2)
        # 拼接后的通道数 = out_channels + skip_channels
        self.conv1 = Conv1dBlock(out_channels + skip_channels, out_channels)
        self.conv2 = Conv1dBlock(out_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.up(x)
        # 处理尺寸不匹配
        if x.shape[-1] != skip.shape[-1]:
            diff = skip.shape[-1] - x.shape[-1]
            x = F.pad(x, (diff // 2, diff - diff // 2))
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SimpleUNet(nn.Module):
    """
    简单的1D U-Net用于PPG到ABP的波形回归
    
    Args:
        in_channels: 输入通道数（默认3：PPG, VPG, APG）
        out_channels: 输出通道数（默认1：ABP）
        base_channels: 基础通道数（默认32）
        depth: U-Net深度（默认4）
    """
    def __init__(self, in_channels=3, out_channels=1, base_channels=32, depth=4):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depth = depth
        
        # 编码器（下采样路径）
        self.encoder = nn.ModuleList()
        encoder_channels = []
        channels = base_channels
        for i in range(depth):
            in_ch = in_channels if i == 0 else channels
            out_ch = channels if i == 0 else channels * 2
            self.encoder.append(DownBlock(in_ch, out_ch))
            encoder_channels.append(out_ch)
            channels = out_ch
        
        # 瓶颈层
        self.bottleneck = nn.Sequential(
            Conv1dBlock(channels, channels * 2),
            Conv1dBlock(channels * 2, channels * 2)
        )
        bottleneck_channels = channels * 2
        
        # 解码器（上采样路径）
        self.decoder = nn.ModuleList()
        for i in range(depth):
            in_ch = bottleneck_channels if i == 0 else out_ch
            skip_ch = encoder_channels[-(i + 1)]
            out_ch = skip_ch // 2 if i < depth - 1 else base_channels
            self.decoder.append(UpBlock(in_ch, out_ch, skip_ch))
        
        # 输出层
        self.out_conv = nn.Conv1d(base_channels, out_channels, kernel_size=1)
    
    def forward(self, x, static=None):
        """
        前向传播
        
        Args:
            x: 输入张量 [B, in_channels, L]
            static: 静态特征（可选，此简单模型中未使用）
        
        Returns:
            输出张量 [B, out_channels, L]
        """
        # 编码器
        skips = []
        for down in self.encoder:
            x, skip = down(x)
            skips.append(skip)
        
        # 瓶颈层
        x = self.bottleneck(x)
        
        # 解码器
        for i, up in enumerate(self.decoder):
            skip = skips[-(i + 1)]
            x = up(x, skip)
        
        # 输出
        x = self.out_conv(x)
        
        return x
    
    def get_num_params(self):
        """返回模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_model():
    """测试模型"""
    # 创建模型
    model = SimpleUNet(in_channels=3, out_channels=1, base_channels=32, depth=4)
    
    # 打印模型信息
    print(f"模型参数数量: {model.get_num_params():,}")
    
    # 测试前向传播
    batch_size = 4
    seq_len = 1024
    x = torch.randn(batch_size, 3, seq_len)
    
    with torch.no_grad():
        y = model(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    
    assert y.shape == (batch_size, 1, seq_len), f"输出形状错误: {y.shape}"
    print("✓ 模型测试通过!")


if __name__ == '__main__':
    test_model()
