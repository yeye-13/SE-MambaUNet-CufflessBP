import numpy as np
from scipy.signal import find_peaks, medfilt

def extract_bp_values(waveform, fs=125, min_peak_distance=40, smooth_window=5):
    """
    Extract SBP, DBP, and MAP values from a blood pressure waveform.
    
    Args:
        waveform (np.array): Blood pressure waveform
        fs (int): Sampling frequency (Hz)
        min_peak_distance (int): Minimum number of samples between peaks
        smooth_window (int): Window size for median filtering (must be odd)
        
    Returns:
        tuple: (sbp, dbp, map_val) - extracted blood pressure values
    """
    if len(waveform) == 0:
        return 0.0, 0.0, 0.0
    
    # Apply median filter to smooth the waveform
    if smooth_window > 1:
        waveform_smoothed = medfilt(waveform, kernel_size=smooth_window)
    else:
        waveform_smoothed = waveform
    
    # Find peaks (systolic points)
    peaks, _ = find_peaks(
        waveform_smoothed, 
        distance=min_peak_distance,
        prominence=5.0  # Minimum peak prominence
    )
    
    # Find valleys (diastolic points) by inverting the signal
    valleys, _ = find_peaks(
        -waveform_smoothed, 
        distance=min_peak_distance,
        prominence=5.0
    )
    
    # Calculate SBP (systolic) as average of peaks
    if len(peaks) > 0:
        sbp = np.mean(waveform_smoothed[peaks])
    else:
        sbp = np.max(waveform_smoothed)
    
    # Calculate DBP (diastolic) as average of valleys
    if len(valleys) > 0:
        dbp = np.mean(waveform_smoothed[valleys])
    else:
        dbp = np.min(waveform_smoothed)
    
    # Calculate MAP (mean arterial pressure) as integral divided by duration
    # or using the standard formula: MAP ≈ DBP + 1/3(SBP - DBP)
    map_val = np.mean(waveform_smoothed)  # Direct mean of the waveform
    
    return float(sbp), float(dbp), float(map_val)

def extract_bp_batch(pred_waveforms, fs=125):
    """
    Extract BP values for a batch of predicted waveforms.
    
    Args:
        pred_waveforms (np.array): Batch of predicted waveforms (B, T)
        fs (int): Sampling frequency (Hz)
        
    Returns:
        dict: Dictionary containing SBP, DBP, and MAP arrays
    """
    batch_size = pred_waveforms.shape[0]
    sbps = np.zeros(batch_size)
    dbps = np.zeros(batch_size)
    maps = np.zeros(batch_size)
    
    for i in range(batch_size):
        sbps[i], dbps[i], maps[i] = extract_bp_values(pred_waveforms[i], fs=fs)
    
    return {
        'sbp': sbps,
        'dbp': dbps,
        'map': maps
    }

def calculate_bp_metrics(pred_waveforms, target_waveforms, fs=125):
    """
    Calculate BP metrics between predicted and target waveforms.
    
    Args:
        pred_waveforms (np.array): Predicted waveforms (B, T)
        target_waveforms (np.array): Target waveforms (B, T)
        fs (int): Sampling frequency (Hz)
        
    Returns:
        dict: Dictionary containing BP metrics
    """
    # Extract BP values
    pred_bp = extract_bp_batch(pred_waveforms, fs=fs)
    target_bp = extract_bp_batch(target_waveforms, fs=fs)
    
    # Calculate errors
    sbp_errors = pred_bp['sbp'] - target_bp['sbp']
    dbp_errors = pred_bp['dbp'] - target_bp['dbp']
    map_errors = pred_bp['map'] - target_bp['map']
    
    # Calculate metrics
    metrics = {
        'sbp': {
            'mae': np.mean(np.abs(sbp_errors)),
            'std': np.std(sbp_errors),
            'bias': np.mean(sbp_errors),
            'pearson': np.corrcoef(pred_bp['sbp'], target_bp['sbp'])[0, 1]
        },
        'dbp': {
            'mae': np.mean(np.abs(dbp_errors)),
            'std': np.std(dbp_errors),
            'bias': np.mean(dbp_errors),
            'pearson': np.corrcoef(pred_bp['dbp'], target_bp['dbp'])[0, 1]
        },
        'map': {
            'mae': np.mean(np.abs(map_errors)),
            'std': np.std(map_errors),
            'bias': np.mean(map_errors),
            'pearson': np.corrcoef(pred_bp['map'], target_bp['map'])[0, 1]
        }
    }
    
    # Add BHS standard compliance
    sbp_errors_abs = np.abs(sbp_errors)
    dbp_errors_abs = np.abs(dbp_errors)
    
    for threshold in [5, 10, 15]:
        within_threshold = (sbp_errors_abs <= threshold) & (dbp_errors_abs <= threshold)
        metrics[f'within_{threshold}mmhg'] = np.mean(within_threshold) * 100
    
    return metrics
