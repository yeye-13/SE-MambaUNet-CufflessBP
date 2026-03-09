# 延迟导入，避免在不需要时加载mamba依赖
def get_se_mamba_unet():
    from .se_mamba_unet import SEMambaUNet
    return SEMambaUNet

def get_simple_unet():
    from .simple_unet import SimpleUNet
    return SimpleUNet

# 尝试导入，如果失败则跳过
try:
    from .se_mamba_unet import SEMambaUNet
    from .modules import SEResBlock, ResidualPath
    from .mamba_layer import MambaLayer
    __all__ = ['SEMambaUNet', 'SEResBlock', 'ResidualPath', 'MambaLayer', 'SimpleUNet']
except ImportError:
    __all__ = ['SimpleUNet']

# SimpleUNet总是可用的
from .simple_unet import SimpleUNet
