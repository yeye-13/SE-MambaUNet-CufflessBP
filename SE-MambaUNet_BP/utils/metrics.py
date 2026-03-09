import numpy as np
import torch
from scipy.stats import pearsonr

def calculate_mae(pred, target):
    """Calculate Mean Absolute Error"""
    return np.mean(np.abs(pred - target))

def calculate_rmse(pred, target):
    """Calculate Root Mean Square Error"""
    return np.sqrt(np.mean((pred - target) ** 2))

def calculate_pearson(pred, target):
    """Calculate Pearson correlation coefficient"""
    return pearsonr(pred, target)[0]

def calculate_bhs_standard(pred_sbp, target_sbp, pred_dbp, target_dbp):
    """
    Calculate BHS (British Hypertension Society) standard compliance
    
    Returns:
        tuple: (grade_A, grade_B, grade_C, grade_D)
    """
    # Calculate absolute errors
    sbp_errors = np.abs(pred_sbp - target_sbp)
    dbp_errors = np.abs(pred_dbp - target_dbp)
    
    # BHS criteria
    grade_A = np.mean((sbp_errors <= 5) & (dbp_errors <= 5)) * 100  # Within 5 mmHg
    grade_B = np.mean((sbp_errors <= 10) & (dbp_errors <= 10)) * 100  # Within 10 mmHg
    grade_C = np.mean((sbp_errors <= 15) & (dbp_errors <= 15)) * 100  # Within 15 mmHg
    grade_D = 100 - np.mean((sbp_errors <= 15) & (dbp_errors <= 15)) * 100  # Outside 15 mmHg
    
    return grade_A, grade_B, grade_C, grade_D

def calculate_aami_standard(pred_sbp, target_sbp, pred_dbp, target_dbp):
    """
    Calculate AAMI/ANSI/ISO 81060-2 standard compliance
    
    Returns:
        tuple: (mean_diff_sbp, std_diff_sbp, mean_diff_dbp, std_diff_dbp)
    """
    sbp_diff = pred_sbp - target_sbp
    dbp_diff = pred_dbp - target_dbp
    
    return (
        np.mean(sbp_diff), np.std(sbp_diff),
        np.mean(dbp_diff), np.std(dbp_diff)
    )

def calculate_mae_rmse(pred, target, mask=None):
    """Calculate MAE and RMSE for batched predictions"""
    if mask is not None:
        pred = pred * mask
        target = target * mask
        valid = mask > 0
        mae = torch.sum(torch.abs(pred - target)) / (torch.sum(valid) + 1e-8)
        rmse = torch.sqrt(torch.sum((pred - target) ** 2) / (torch.sum(valid) + 1e-8))
    else:
        mae = torch.mean(torch.abs(pred - target))
        rmse = torch.sqrt(torch.mean((pred - target) ** 2))
    return mae.item(), rmse.item()

def calculate_pearson_torch(pred, target, mask=None):
    """Calculate Pearson correlation for batched predictions"""
    if mask is not None:
        pred = pred * mask
        target = target * mask
        valid = mask > 0
        pred = pred[valid]
        target = target[valid]
    
    vx = pred - torch.mean(pred)
    vy = target - torch.mean(target)
    
    if len(vx) == 0 or len(vy) == 0:
        return 0.0
    
    cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-8)
    return cost.item()

def calculate_metrics(pred, target, mask=None):
    """Calculate all metrics for batched predictions"""
    mae, rmse = calculate_mae_rmse(pred, target, mask)
    pearson = calculate_pearson_torch(pred, target, mask)
    return {
        'mae': mae,
        'rmse': rmse,
        'pearson': pearson
    }
