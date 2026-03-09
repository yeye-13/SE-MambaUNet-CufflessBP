import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import SEResBlock, ResidualPath
from .mamba_layer import MambaLayer

class CrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        
        self.q_proj = nn.Linear(query_dim, query_dim)
        self.k_proj = nn.Linear(key_dim, query_dim)
        self.v_proj = nn.Linear(key_dim, query_dim)
        self.out_proj = nn.Linear(query_dim, query_dim)
        
    def forward(self, query, key_value):
        # query: (B, L, D_q)
        # key_value: (B, D_k)
        
        B, L, _ = query.shape
        key_value = key_value.unsqueeze(1).expand(-1, L, -1)  # (B, L, D_k)
        
        # Project queries, keys, values
        q = self.q_proj(query)  # (B, L, D_q)
        k = self.k_proj(key_value)  # (B, L, D_q)
        v = self.v_proj(key_value)  # (B, L, D_q)
        
        # Reshape for multi-head attention
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D/H)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D/H)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D/H)
        
        # Scaled dot-product attention
        attn_weights = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # Apply attention to values
        output = attn_weights @ v  # (B, H, L, D/H)
        output = output.transpose(1, 2).contiguous().view(B, L, -1)  # (B, L, D)
        
        # Final projection
        output = self.out_proj(output)
        return output

class SEMambaUNet(nn.Module):
    def __init__(self, in_channels=3, static_dim=153, base_dim=32, num_layers=4, use_static: bool = False):
        super().__init__()
        self.use_static = use_static

        # Channel dimensions per stage
        self.dims = [base_dim * (2 ** i) for i in range(num_layers)]

        # Initial convolution
        self.initial_conv = nn.Sequential(
            nn.Conv1d(in_channels, self.dims[0], kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(self.dims[0]),
            nn.ReLU(inplace=True)
        )

        # Encoder blocks (no stride inside blocks) + pooling for downsampling
        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        for i in range(num_layers - 1):
            self.enc_blocks.append(SEResBlock(self.dims[i], self.dims[i+1], stride=1))
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))

        # Bottleneck with Mamba
        self.bottleneck = MambaLayer(self.dims[-1])

        # Optional static feature path (disabled by default)
        if self.use_static:
            self.static_mlp = nn.Sequential(
                nn.Linear(static_dim, self.dims[-1] * 2),
                nn.ReLU(inplace=True),
                nn.Linear(self.dims[-1] * 2, self.dims[-1])
            )
            self.cross_attn = CrossAttention(query_dim=self.dims[-1], key_dim=self.dims[-1])

        # Decoder: up-convs and fusion convs
        self.up_convs = nn.ModuleList()
        self.dec_fuse = nn.ModuleList()
        for i in range(num_layers - 2, -1, -1):
            self.up_convs.append(nn.Sequential(
                nn.ConvTranspose1d(self.dims[i+1], self.dims[i], kernel_size=2, stride=2),
                nn.BatchNorm1d(self.dims[i]),
                nn.ReLU(inplace=True)
            ))
            self.dec_fuse.append(nn.Sequential(
                nn.Conv1d(self.dims[i] + self.dims[i], self.dims[i], kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(self.dims[i]),
                nn.ReLU(inplace=True)
            ))

        # Final output layer
        self.final_conv = nn.Conv1d(self.dims[0], 1, kernel_size=1)

    def forward(self, dynamic_input, static_input=None):
        # dynamic_input: (B, C, L)
        x = self.initial_conv(dynamic_input)

        # Encode with skips (pre-pooling features)
        skips = [x]
        for i in range(len(self.enc_blocks)):
            x = self.enc_blocks[i](x)
            skips.append(x)
            x = self.pools[i](x)

        # Bottleneck with Mamba (B, C, L) -> (B, L, C) -> (B, L, C)
        x = x.permute(0, 2, 1)
        x = self.bottleneck(x)

        # Optional static fusion
        if self.use_static and static_input is not None:
            static_features = self.static_mlp(static_input)
            x = self.cross_attn(x, static_features)

        x = x.permute(0, 2, 1)  # back to (B, C, L)

        # Decode with skip connections
        for i in range(len(self.up_convs)):
            x = self.up_convs[i](x)
            skip = skips[i]  # match scale: i=2->skips[2], i=1->skips[1], i=0->skips[0]

            # Align temporal lengths if off by 1 due to pooling/transpose
            min_len = min(x.size(-1), skip.size(-1))
            if x.size(-1) != min_len:
                x = x[:, :, :min_len]
            if skip.size(-1) != min_len:
                skip = skip[:, :, :min_len]

            x = torch.cat([x, skip], dim=1)
            x = self.dec_fuse[i](x)

        # Final convolution to 1 channel
        output = self.final_conv(x)
        return output
