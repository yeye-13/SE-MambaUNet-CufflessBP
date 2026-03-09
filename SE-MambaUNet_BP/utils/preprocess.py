import numpy as np
from scipy import signal
import neurokit2 as nk
from scipy.signal import find_peaks, butter, filtfilt
from scipy.stats import skew, kurtosis

# Signal processing functions
def butter_bandpass_filter(data, lowcut=0.5, highcut=8, fs=125, order=4):
    """
    Apply a bandpass filter to the input signal.
    
    Args:
        data (np.array): Input signal
        lowcut (float): Low cutoff frequency (Hz)
        highcut (float): High cutoff frequency (Hz)
        fs (int): Sampling frequency (Hz)
        order (int): Filter order
        
    Returns:
        np.array: Filtered signal
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def cross_correlation_align(ppg, abp, max_shift=50):
    """
    Align PPG and ABP signals using cross-correlation.
    
    Args:
        ppg (np.array): PPG signal
        abp (np.array): ABP signal
        max_shift (int): Maximum number of samples to shift
        
    Returns:
        tuple: (aligned_ppg, shift_amount)
    """
    # Ensure signals are the same length
    min_len = min(len(ppg), len(abp))
    ppg = ppg[:min_len]
    abp = abp[:min_len]
    
    # Compute cross-correlation
    corr = signal.correlate(ppg, abp, mode='same')
    
    # Find the lag with maximum correlation
    lags = signal.correlation_lags(len(ppg), len(abp), mode='same')
    lag = lags[np.argmax(corr)]
    
    # Limit the maximum shift to avoid extreme values
    lag = np.clip(lag, -max_shift, max_shift)
    
    # Shift the PPG signal
    if lag > 0:
        aligned_ppg = np.concatenate([np.zeros(lag), ppg[:-lag]])
    elif lag < 0:
        aligned_ppg = np.concatenate([ppg[-lag:], np.zeros(-lag)])
    else:
        aligned_ppg = ppg
    
    return aligned_ppg, lag

def generate_derivatives(signal_data):
    """
    Generate first and second derivatives of the input signal.
    
    Args:
        signal_data (np.array): Input signal
        
    Returns:
        tuple: (vpg, apg) - first and second derivatives
    """
    vpg = np.gradient(signal_data)  # First derivative (Velocity Plethysmogram)
    apg = np.gradient(vpg)          # Second derivative (Acceleration Plethysmogram)
    return vpg, apg

def extract_morphological_features(ppg_segment, fs=125):
    """
    Extract 153-dimensional feature vector from PPG segment.
    
    Args:
        ppg_segment (np.array): PPG signal segment
        fs (int): Sampling frequency (Hz)
        
    Returns:
        np.array: Feature vector of shape (153,)
    """
    features = []
    
    # Basic statistical features
    features.extend([
        np.mean(ppg_segment),       # Mean
        np.std(ppg_segment),        # Standard deviation
        skew(ppg_segment),          # Skewness
        kurtosis(ppg_segment),      # Kurtosis
        np.percentile(ppg_segment, 25),  # 25th percentile
        np.percentile(ppg_segment, 50),  # Median
        np.percentile(ppg_segment, 75),  # 75th percentile
        np.max(ppg_segment) - np.min(ppg_segment)  # Range
    ])
    
    # Frequency domain features
    f, pxx = signal.welch(ppg_segment, fs=fs, nperseg=min(256, len(ppg_segment)))
    if len(pxx) > 0:
        features.extend([
            f[np.argmax(pxx)],      # Dominant frequency
            np.max(pxx),            # Power at dominant frequency
            np.sum(pxx),            # Total power
            np.sum(pxx[f < 0.1]),   # Very low frequency power
            np.sum(pxx[(f >= 0.1) & (f < 0.2)]),  # Low frequency power
            np.sum(pxx[f >= 0.2])   # High frequency power
        ])
    else:
        features.extend([0] * 6)
    
    # Time-domain features using neurokit2
    try:
        signals, info = nk.ppg_process(ppg_segment, sampling_rate=fs)
        hrv_indices = nk.hrv_time(signals, sampling_rate=fs, show=False)
        
        # Add HRV features
        for col in hrv_indices.columns:
            features.append(float(hrv_indices[col].iloc[0]))
    except:
        # If feature extraction fails, add zeros
        features.extend([0] * 50)  # Approximate number of HRV features
    
    # Ensure we have exactly 153 features (pad with zeros if necessary)
    if len(features) < 153:
        features.extend([0] * (153 - len(features)))
    elif len(features) > 153:
        features = features[:153]
    
    return np.array(features, dtype=np.float32)

def preprocess_segment(ppg_segment, abp_segment, fs=125):
    """
    Full preprocessing pipeline for a segment of PPG and ABP signals.
    
    Args:
        ppg_segment (np.array): PPG signal segment
        abp_segment (np.array): ABP signal segment
        fs (int): Sampling frequency (Hz)
        
    Returns:
        dict: Dictionary containing processed signals and features
    """
    # 1. Filter signals
    ppg_filtered = butter_bandpass_filter(ppg_segment, lowcut=0.5, highcut=8, fs=fs)
    abp_filtered = butter_bandpass_filter(abp_segment, lowcut=0.5, highcut=8, fs=fs)
    
    # 2. Align PPG with ABP
    ppg_aligned, lag = cross_correlation_align(ppg_filtered, abp_filtered)
    
    # 3. Generate derivatives
    vpg, apg = generate_derivatives(ppg_aligned)
    
    # 4. Extract morphological features
    features = extract_morphological_features(ppg_aligned, fs=fs)
    
    # 5. Create multi-channel input
    dynamic_input = np.stack([ppg_aligned, vpg, apg], axis=0)  # (3, L)
    
    return {
        'dynamic': dynamic_input.astype(np.float32),
        'static': features.astype(np.float32),
        'label': abp_filtered.astype(np.float32),
        'lag': lag
    }
