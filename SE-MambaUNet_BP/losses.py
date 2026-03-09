import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any

class HybridWaveformLoss(nn.Module):
    """
    Hybrid loss function combining MSE and Pearson correlation loss.
    
    Args:
        alpha (float): Weight for MSE loss
        beta (float): Weight for Pearson correlation loss
        reduction (str): Reduction method ('mean' or 'sum')
    """
    def __init__(self, alpha: float = 1.0, beta: float = 0.5, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.reduction = reduction
        self.mse_loss = nn.MSELoss(reduction='none')
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the hybrid loss.
        
        Args:
            pred (torch.Tensor): Predicted waveform [B, 1, L]
            target (torch.Tensor): Target waveform [B, 1, L]
            mask (torch.Tensor, optional): Mask for valid values [B, 1, L]
            
        Returns:
            torch.Tensor: Computed loss value
        """
        if mask is not None:
            # Apply mask to predictions and targets
            pred = pred * mask
            target = target * mask
            valid = mask > 0
            valid_count = torch.sum(valid) + 1e-8
        else:
            valid = None
            valid_count = pred.numel()
        
        # 1. MSE Loss (numerical accuracy)
        mse_loss = self.mse_loss(pred, target)
        if valid is not None:
            mse_loss = mse_loss * valid
        
        if self.reduction == 'mean':
            mse_loss = torch.sum(mse_loss) / valid_count
        else:  # 'sum'
            mse_loss = torch.sum(mse_loss)
        
        # 2. Pearson Correlation Loss (waveform shape)
        if self.beta > 0:
            if valid is not None:
                pred = pred[valid].view(-1)
                target = target[valid].view(-1)
            else:
                pred = pred.view(-1)
                target = target.view(-1)
            
            if len(pred) > 1:  # Need at least 2 points for correlation
                vx = pred - torch.mean(pred)
                vy = target - torch.mean(target)
                
                # Pearson correlation coefficient
                cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2) + 1e-8) * 
                                           torch.sqrt(torch.sum(vy ** 2) + 1e-8) + 1e-8)
                pearson_loss = 1.0 - cost  # Minimize 1 - r to maximize r
            else:
                pearson_loss = torch.tensor(0.0, device=pred.device)
        else:
            pearson_loss = torch.tensor(0.0, device=pred.device)
        
        # 3. Frequency Domain Loss (optional)
        # Could add FFT-based loss here if needed
        
        # Combine losses
        total_loss = self.alpha * mse_loss + self.beta * pearson_loss
        
        return {
            'total': total_loss,
            'mse': mse_loss,
            'pearson': pearson_loss
        }

class MultiScaleWaveformLoss(nn.Module):
    """
    Multi-scale waveform loss that applies the loss at multiple temporal scales.
    """
    def __init__(self, scales: Tuple[int, ...] = (1, 2, 4), **kwargs):
        super().__init__()
        self.scales = scales
        self.base_loss = HybridWaveformLoss(**kwargs)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute multi-scale loss.
        
        Args:
            pred (torch.Tensor): Predicted waveform [B, 1, L]
            target (torch.Tensor): Target waveform [B, 1, L]
            mask (torch.Tensor, optional): Mask for valid values [B, 1, L]
            
        Returns:
            dict: Dictionary containing loss values
        """
        losses = {}
        
        for scale in self.scales:
            if scale == 1:
                pred_scaled = pred
                target_scaled = target
                mask_scaled = mask
            else:
                # Average pooling for downscaling
                pred_scaled = F.avg_pool1d(pred, kernel_size=scale, stride=scale)
                target_scaled = F.avg_pool1d(target, kernel_size=scale, stride=scale)
                if mask is not None:
                    # For mask, use max pooling to preserve valid regions
                    mask_scaled = F.max_pool1d(mask, kernel_size=scale, stride=scale)
                else:
                    mask_scaled = None
            
            # Compute loss at this scale
            scale_losses = self.base_loss(pred_scaled, target_scaled, mask_scaled)
            
            # Accumulate losses
            for k, v in scale_losses.items():
                if k not in losses:
                    losses[k] = v
                else:
                    losses[k] = losses[k] + v
        
        # Average losses across scales
        for k in losses:
            losses[k] = losses[k] / len(self.scales)
        
        return losses

def get_loss_function(loss_name: str = 'hybrid', **kwargs) -> nn.Module:
    """
    Get the specified loss function.
    
    Args:
        loss_name (str): Name of the loss function ('mse', 'hybrid', 'multiscale')
        **kwargs: Additional arguments for the loss function
        
    Returns:
        nn.Module: Loss function
    """
    if loss_name == 'mse':
        return nn.MSELoss(**kwargs)
    elif loss_name == 'hybrid':
        return HybridWaveformLoss(**kwargs)
    elif loss_name == 'multiscale':
        return MultiScaleWaveformLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")
