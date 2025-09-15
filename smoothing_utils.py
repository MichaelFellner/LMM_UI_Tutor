"""
Utility functions for data smoothing
"""
import numpy as np

def smooth_curve(values, window_size=5):
    """Apply moving average smoothing to a curve"""
    if len(values) < window_size:
        return values
    
    try:
        from scipy.ndimage import uniform_filter1d
        return uniform_filter1d(values, size=window_size)
    except ImportError:
        # Simple moving average if scipy not available
        smoothed = []
        for i in range(len(values)):
            start = max(0, i - window_size // 2)
            end = min(len(values), i + window_size // 2 + 1)
            smoothed.append(np.mean(values[start:end]))
        return np.array(smoothed)
