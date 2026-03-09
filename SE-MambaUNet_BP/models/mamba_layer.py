import torch
import torch.nn as nn
from mamba_ssm import Mamba

class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,          # Model dimension
            d_state=d_state,      # SSM state expansion factor
            d_conv=d_conv,        # Local convolution width
            expand=expand,        # Block expansion factor
        )
        
    def forward(self, x):
        """
        Args:
            x: (B, L, D)
        Returns:
            x: (B, L, D)
        """
        # Layer norm
        x = self.norm(x)
        
        # Mamba block
        x = self.mamba(x)
        
        return x
        
    def step(self, x, cache=None):
        """
        For autoregressive inference
        Args:
            x: (B, 1, D)
            cache: Previous hidden state
        """
        x = self.norm(x)
        x, cache = self.mamba.step(x, cache)
        return x, cache
