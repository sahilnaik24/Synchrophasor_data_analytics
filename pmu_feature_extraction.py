import pandas as pd
import numpy as np
from scipy.signal import periodogram
import pywt

def extract_features_from_event(group,app,label):
    # Frequency deviation: measures deviation from nominal grid frequency (50 Hz)
    freq_deviation = abs(group['frequency'].mean() - 50.0)
    # Event duration in samples (alternatively secs if sampling rate known)
    event_duration = len(group)

    # Define percentile levels for comprehensive distribution analysis
    percentiles = [0.01, 0.05, 0.25, 0.75, 0.95, 0.99]
    
    # ===== Phase A Voltage Magnitude =====
    va_mag_stats = group['Va_mag'].agg(['mean','std','min','max','skew','kurt'])
    va_mag_percentiles = group['Va_mag'].quantile(percentiles).values
    va_mag_iqr = va_mag_percentiles[3] - va_mag_percentiles[2]  # Q3 - Q1
    
    # ===== Phase B Voltage Magnitude =====
    vb_mag_stats = group['Vb_mag'].agg(['mean','std','min','max','skew','kurt']) if 'Vb_mag' in group.columns else va_mag_stats
    vb_mag_percentiles = group['Vb_mag'].quantile(percentiles).values if 'Vb_mag' in group.columns else va_mag_percentiles
    vb_mag_iqr = vb_mag_percentiles[3] - vb_mag_percentiles[2]
    
    # ===== Phase C Voltage Magnitude =====
    vc_mag_stats = group['Vc_mag'].agg(['mean','std','min','max','skew','kurt']) if 'Vc_mag' in group.columns else va_mag_stats
    vc_mag_percentiles = group['Vc_mag'].quantile(percentiles).values if 'Vc_mag' in group.columns else va_mag_percentiles
    vc_mag_iqr = vc_mag_percentiles[3] - vc_mag_percentiles[2]

    # ===== Phase A Voltage Angle =====
    if 'Va_angle' in group.columns:
        va_ang_stats = group['Va_angle'].agg(['mean','std','min','max','skew','kurt'])
        va_ang_percentiles = group['Va_angle'].quantile(percentiles).values
        va_ang_iqr = va_ang_percentiles[3] - va_ang_percentiles[2]
    else:
        va_ang_stats = {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'skew': 0, 'kurt': 0}
        va_ang_percentiles = [0]*6
        va_ang_iqr = 0
        
    # ===== Phase B Voltage Angle =====
    if 'Vb_angle' in group.columns:
        vb_ang_stats = group['Vb_angle'].agg(['mean','std','min','max','skew','kurt'])
        vb_ang_percentiles = group['Vb_angle'].quantile(percentiles).values
        vb_ang_iqr = vb_ang_percentiles[3] - vb_ang_percentiles[2]
    else:
        vb_ang_stats = {'mean': -120, 'std': 0, 'min': -120, 'max': -120, 'skew': 0, 'kurt': 0}
        vb_ang_percentiles = [-120]*6
        vb_ang_iqr = 0
        
    # ===== Phase C Voltage Angle =====
    if 'Vc_angle' in group.columns:
        vc_ang_stats = group['Vc_angle'].agg(['mean','std','min','max','skew','kurt'])
        vc_ang_percentiles = group['Vc_angle'].quantile(percentiles).values
        vc_ang_iqr = vc_ang_percentiles[3] - vc_ang_percentiles[2]
    else:
        vc_ang_stats = {'mean': 120, 'std': 0, 'min': 120, 'max': 120, 'skew': 0, 'kurt': 0}
        vc_ang_percentiles = [120]*6
        vc_ang_iqr = 0

    # ===== Phase A Current Magnitude =====
    ia_mag_stats = group['Ia_mag'].agg(['mean','std','min','max','skew','kurt'])
    ia_mag_percentiles = group['Ia_mag'].quantile(percentiles).values
    ia_mag_iqr = ia_mag_percentiles[3] - ia_mag_percentiles[2]
    
    # ===== Phase B Current Magnitude =====
    ib_mag_stats = group['Ib_mag'].agg(['mean','std','min','max','skew','kurt']) if 'Ib_mag' in group.columns else ia_mag_stats
    ib_mag_percentiles = group['Ib_mag'].quantile(percentiles).values if 'Ib_mag' in group.columns else ia_mag_percentiles
    ib_mag_iqr = ib_mag_percentiles[3] - ib_mag_percentiles[2]
    
    # ===== Phase C Current Magnitude =====
    ic_mag_stats = group['Ic_mag'].agg(['mean','std','min','max','skew','kurt']) if 'Ic_mag' in group.columns else ia_mag_stats
    ic_mag_percentiles = group['Ic_mag'].quantile(percentiles).values if 'Ic_mag' in group.columns else ia_mag_percentiles
    ic_mag_iqr = ic_mag_percentiles[3] - ic_mag_percentiles[2]
    
    # ===== Phase A Current Angle =====
    if 'Ia_angle' in group.columns:
        ia_ang_stats = group['Ia_angle'].agg(['mean','std','min','max','skew','kurt'])
        ia_ang_percentiles = group['Ia_angle'].quantile(percentiles).values
        ia_ang_iqr = ia_ang_percentiles[3] - ia_ang_percentiles[2]
    else:
        ia_ang_stats = {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'skew': 0, 'kurt': 0}
        ia_ang_percentiles = [0]*6
        ia_ang_iqr = 0
        
    # ===== Phase B Current Angle =====
    if 'Ib_angle' in group.columns:
        ib_ang_stats = group['Ib_angle'].agg(['mean','std','min','max','skew','kurt'])
        ib_ang_percentiles = group['Ib_angle'].quantile(percentiles).values
        ib_ang_iqr = ib_ang_percentiles[3] - ib_ang_percentiles[2]
    else:
        ib_ang_stats = {'mean': -120, 'std': 0, 'min': -120, 'max': -120, 'skew': 0, 'kurt': 0}
        ib_ang_percentiles = [-120]*6
        ib_ang_iqr = 0
        
    # ===== Phase C Current Angle =====
    if 'Ic_angle' in group.columns:
        ic_ang_stats = group['Ic_angle'].agg(['mean','std','min','max','skew','kurt'])
        ic_ang_percentiles = group['Ic_angle'].quantile(percentiles).values
        ic_ang_iqr = ic_ang_percentiles[3] - ic_ang_percentiles[2]
    else:
        ic_ang_stats = {'mean': 120, 'std': 0, 'min': 120, 'max': 120, 'skew': 0, 'kurt': 0}
        ic_ang_percentiles = [120]*6
        ic_ang_iqr = 0

    # ===== Frequency and ROCOF =====
    freq_stats = group['frequency'].agg(['mean','std','min','max','skew','kurt'])
    freq_percentiles = group['frequency'].quantile(percentiles).values
    freq_iqr = freq_percentiles[3] - freq_percentiles[2]
    
    rocof_stats = group['rocof'].agg(['mean','std','min','max']) if 'rocof' in group.columns else {'mean': 0, 'std': 0, 'min': 0, 'max': 0}
    rocof_percentiles = group['rocof'].quantile(percentiles).values if 'rocof' in group.columns else [0]*6
    rocof_iqr = rocof_percentiles[3] - rocof_percentiles[2] if 'rocof' in group.columns else 0

    # ===== System-Level Imbalance Features =====
    voltage_imbalance = group[['Va_mag', 'Vb_mag', 'Vc_mag']].std(axis=1).mean() if all(col in group.columns for col in ['Va_mag', 'Vb_mag', 'Vc_mag']) else 0
    current_imbalance = group[['Ia_mag', 'Ib_mag', 'Ic_mag']].std(axis=1).mean() if all(col in group.columns for col in ['Ia_mag', 'Ib_mag', 'Ic_mag']) else 0

    # ===== Negative Sequence Components =====
    v_seq2 = 0
    i_seq2 = 0
    if all(col in group.columns for col in ['Va_mag', 'Vb_mag', 'Vc_mag']):
        v_avg = (group['Va_mag'] + group['Vb_mag'] + group['Vc_mag']) / 3
        v_seq2 = ((group['Va_mag'] - v_avg)**2 + (group['Vb_mag'] - v_avg)**2 + (group['Vc_mag'] - v_avg)**2).mean()**0.5
    if all(col in group.columns for col in ['Ia_mag', 'Ib_mag', 'Ic_mag']):
        i_avg = (group['Ia_mag'] + group['Ib_mag'] + group['Ic_mag']) / 3
        i_seq2 = ((group['Ia_mag'] - i_avg)**2 + (group['Ib_mag'] - i_avg)**2 + (group['Ic_mag'] - i_avg)**2).mean()**0.5

    fs = 50  # Sampling frequency, adjust if different in your data
    va_mag = group['Va_mag'].values

    # FFT spectrum & dominant frequency
    freqs, psd = periodogram(va_mag, fs=fs)
    dominant_freq = freqs[np.argmax(psd)]  # Frequency with the highest energy
    spectral_centroid = np.sum(freqs * psd) / (np.sum(psd) + 1e-8)  # average freq weighted by power

    # Spectral band energies (e.g., 0–2 Hz, 2–5 Hz, 5–10 Hz)
    band_energy_0_2hz = psd[(freqs >= 0) & (freqs < 2)].sum()
    band_energy_2_5hz = psd[(freqs >= 2) & (freqs < 5)].sum()
    band_energy_5_10hz = psd[(freqs >= 5) & (freqs < 10)].sum()
    total_energy = psd.sum()

    # Spectral entropy (robust measure of frequency distribution)
    psd_norm = psd / (psd.sum() + 1e-8)
    spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-12))

    # Total Harmonic Distortion (THD) – relative to grid 50Hz, simple approach
    # Total Harmonic Distortion (THD) – relative to grid 50Hz, corrected
    fund_idx = np.argmin(np.abs(freqs - 50))
    # power at fundamental
    fund_power = psd[fund_idx] if fund_idx < len(psd) else 0.0
    # total harmonic power (all bins above fundamental)
    if fund_idx + 1 < len(psd):
        harmonic_power = psd[fund_idx+1:].sum()
    else:
        harmonic_power = 0.0
    # THD = sqrt(sum(harmonic_power)) / sqrt(fund_power)
    if fund_power > 0:
        thd = np.sqrt(harmonic_power) / (np.sqrt(fund_power) + 1e-12)
    else:
        thd = np.nan

    feature_row = {
        'application': app,                        # Application category of the event
        'label': label,                            # Event label (fault type/condition)
        
        # ===== Phase A Voltage Magnitude Features =====
        'Va_mag_mean': va_mag_stats['mean'],       # Phase A voltage mean (steadystate voltage)
        'Va_mag_std': va_mag_stats['std'],         # Phase A voltage std dev (disturbance detector)
        'Va_mag_min': va_mag_stats['min'],         # Phase A voltage min (undervoltage dips)
        'Va_mag_max': va_mag_stats['max'],         # Phase A voltage max (overvoltages)
        'Va_mag_skew': va_mag_stats['skew'],       # Phase A voltage skewness (distribution shape)
        'Va_mag_kurt': va_mag_stats['kurt'],       # Phase A voltage kurtosis (extreme events)
        'Va_mag_p01': va_mag_percentiles[0],       # 1st percentile (extreme low values)
        'Va_mag_p05': va_mag_percentiles[1],       # 5th percentile (low tail)
        'Va_mag_p25': va_mag_percentiles[2],       # 25th percentile (Q1, lower quartile)
        'Va_mag_p75': va_mag_percentiles[3],       # 75th percentile (Q3, upper quartile)
        'Va_mag_p95': va_mag_percentiles[4],       # 95th percentile (high tail)
        'Va_mag_p99': va_mag_percentiles[5],       # 99th percentile (extreme high values)
        'Va_mag_iqr': va_mag_iqr,                  # IQR (robust spread measure, Q3-Q1)
        
        # ===== Phase B Voltage Magnitude Features =====
        'Vb_mag_mean': vb_mag_stats['mean'],
        'Vb_mag_std': vb_mag_stats['std'],
        'Vb_mag_min': vb_mag_stats['min'],
        'Vb_mag_max': vb_mag_stats['max'],
        'Vb_mag_skew': vb_mag_stats['skew'],
        'Vb_mag_kurt': vb_mag_stats['kurt'],
        'Vb_mag_p01': vb_mag_percentiles[0],
        'Vb_mag_p05': vb_mag_percentiles[1],
        'Vb_mag_p25': vb_mag_percentiles[2],
        'Vb_mag_p75': vb_mag_percentiles[3],
        'Vb_mag_p95': vb_mag_percentiles[4],
        'Vb_mag_p99': vb_mag_percentiles[5],
        'Vb_mag_iqr': vb_mag_iqr,
        
        # ===== Phase C Voltage Magnitude Features =====
        'Vc_mag_mean': vc_mag_stats['mean'],
        'Vc_mag_std': vc_mag_stats['std'],
        'Vc_mag_min': vc_mag_stats['min'],
        'Vc_mag_max': vc_mag_stats['max'],
        'Vc_mag_skew': vc_mag_stats['skew'],
        'Vc_mag_kurt': vc_mag_stats['kurt'],
        'Vc_mag_p01': vc_mag_percentiles[0],
        'Vc_mag_p05': vc_mag_percentiles[1],
        'Vc_mag_p25': vc_mag_percentiles[2],
        'Vc_mag_p75': vc_mag_percentiles[3],
        'Vc_mag_p95': vc_mag_percentiles[4],
        'Vc_mag_p99': vc_mag_percentiles[5],
        'Vc_mag_iqr': vc_mag_iqr,

        # ===== Phase A Voltage Angle Features =====
        'Va_angle_mean': va_ang_stats['mean'],     # Phase A angle mean (system phase shift)
        'Va_angle_std': va_ang_stats['std'],       # Phase A angle std dev (angular stability)
        'Va_angle_min': va_ang_stats['min'],       # Phase A angle min
        'Va_angle_max': va_ang_stats['max'],       # Phase A angle max
        'Va_angle_skew': va_ang_stats['skew'],     # Phase A angle skewness
        'Va_angle_kurt': va_ang_stats['kurt'],     # Phase A angle kurtosis
        'Va_angle_p01': va_ang_percentiles[0],     # 1st percentile
        'Va_angle_p05': va_ang_percentiles[1],     # 5th percentile
        'Va_angle_p25': va_ang_percentiles[2],     # Q1
        'Va_angle_p75': va_ang_percentiles[3],     # Q3
        'Va_angle_p95': va_ang_percentiles[4],     # 95th percentile
        'Va_angle_p99': va_ang_percentiles[5],     # 99th percentile
        'Va_angle_iqr': va_ang_iqr,                # IQR (robust angle spread)
        
        # ===== Phase B Voltage Angle Features =====
        'Vb_angle_mean': vb_ang_stats['mean'],
        'Vb_angle_std': vb_ang_stats['std'],
        'Vb_angle_min': vb_ang_stats['min'],
        'Vb_angle_max': vb_ang_stats['max'],
        'Vb_angle_skew': vb_ang_stats['skew'],
        'Vb_angle_kurt': vb_ang_stats['kurt'],
        'Vb_angle_p01': vb_ang_percentiles[0],
        'Vb_angle_p05': vb_ang_percentiles[1],
        'Vb_angle_p25': vb_ang_percentiles[2],
        'Vb_angle_p75': vb_ang_percentiles[3],
        'Vb_angle_p95': vb_ang_percentiles[4],
        'Vb_angle_p99': vb_ang_percentiles[5],
        'Vb_angle_iqr': vb_ang_iqr,
        
        # ===== Phase C Voltage Angle Features =====
        'Vc_angle_mean': vc_ang_stats['mean'],
        'Vc_angle_std': vc_ang_stats['std'],
        'Vc_angle_min': vc_ang_stats['min'],
        'Vc_angle_max': vc_ang_stats['max'],
        'Vc_angle_skew': vc_ang_stats['skew'],
        'Vc_angle_kurt': vc_ang_stats['kurt'],
        'Vc_angle_p01': vc_ang_percentiles[0],
        'Vc_angle_p05': vc_ang_percentiles[1],
        'Vc_angle_p25': vc_ang_percentiles[2],
        'Vc_angle_p75': vc_ang_percentiles[3],
        'Vc_angle_p95': vc_ang_percentiles[4],
        'Vc_angle_p99': vc_ang_percentiles[5],
        'Vc_angle_iqr': vc_ang_iqr,

        # ===== Phase A Current Magnitude Features =====
        'Ia_mag_mean': ia_mag_stats['mean'],       # Phase A current mean (load/fault indicator)
        'Ia_mag_std': ia_mag_stats['std'],
        'Ia_mag_min': ia_mag_stats['min'],
        'Ia_mag_max': ia_mag_stats['max'],
        'Ia_mag_skew': ia_mag_stats['skew'],
        'Ia_mag_kurt': ia_mag_stats['kurt'],
        'Ia_mag_p01': ia_mag_percentiles[0],
        'Ia_mag_p05': ia_mag_percentiles[1],
        'Ia_mag_p25': ia_mag_percentiles[2],
        'Ia_mag_p75': ia_mag_percentiles[3],
        'Ia_mag_p95': ia_mag_percentiles[4],
        'Ia_mag_p99': ia_mag_percentiles[5],
        'Ia_mag_iqr': ia_mag_iqr,
        
        # ===== Phase B Current Magnitude Features =====
        'Ib_mag_mean': ib_mag_stats['mean'],
        'Ib_mag_std': ib_mag_stats['std'],
        'Ib_mag_min': ib_mag_stats['min'],
        'Ib_mag_max': ib_mag_stats['max'],
        'Ib_mag_skew': ib_mag_stats['skew'],
        'Ib_mag_kurt': ib_mag_stats['kurt'],
        'Ib_mag_p01': ib_mag_percentiles[0],
        'Ib_mag_p05': ib_mag_percentiles[1],
        'Ib_mag_p25': ib_mag_percentiles[2],
        'Ib_mag_p75': ib_mag_percentiles[3],
        'Ib_mag_p95': ib_mag_percentiles[4],
        'Ib_mag_p99': ib_mag_percentiles[5],
        'Ib_mag_iqr': ib_mag_iqr,
        
        # ===== Phase C Current Magnitude Features =====
        'Ic_mag_mean': ic_mag_stats['mean'],
        'Ic_mag_std': ic_mag_stats['std'],
        'Ic_mag_min': ic_mag_stats['min'],
        'Ic_mag_max': ic_mag_stats['max'],
        'Ic_mag_skew': ic_mag_stats['skew'],
        'Ic_mag_kurt': ic_mag_stats['kurt'],
        'Ic_mag_p01': ic_mag_percentiles[0],
        'Ic_mag_p05': ic_mag_percentiles[1],
        'Ic_mag_p25': ic_mag_percentiles[2],
        'Ic_mag_p75': ic_mag_percentiles[3],
        'Ic_mag_p95': ic_mag_percentiles[4],
        'Ic_mag_p99': ic_mag_percentiles[5],
        'Ic_mag_iqr': ic_mag_iqr,
        
        # ===== Phase A Current Angle Features =====
        'Ia_angle_mean': ia_ang_stats['mean'],     # Phase A current angle mean (power factor indicator)
        'Ia_angle_std': ia_ang_stats['std'],
        'Ia_angle_min': ia_ang_stats['min'],
        'Ia_angle_max': ia_ang_stats['max'],
        'Ia_angle_skew': ia_ang_stats['skew'],
        'Ia_angle_kurt': ia_ang_stats['kurt'],
        'Ia_angle_p01': ia_ang_percentiles[0],
        'Ia_angle_p05': ia_ang_percentiles[1],
        'Ia_angle_p25': ia_ang_percentiles[2],
        'Ia_angle_p75': ia_ang_percentiles[3],
        'Ia_angle_p95': ia_ang_percentiles[4],
        'Ia_angle_p99': ia_ang_percentiles[5],
        'Ia_angle_iqr': ia_ang_iqr,
        
        # ===== Phase B Current Angle Features =====
        'Ib_angle_mean': ib_ang_stats['mean'],
        'Ib_angle_std': ib_ang_stats['std'],
        'Ib_angle_min': ib_ang_stats['min'],
        'Ib_angle_max': ib_ang_stats['max'],
        'Ib_angle_skew': ib_ang_stats['skew'],
        'Ib_angle_kurt': ib_ang_stats['kurt'],
        'Ib_angle_p01': ib_ang_percentiles[0],
        'Ib_angle_p05': ib_ang_percentiles[1],
        'Ib_angle_p25': ib_ang_percentiles[2],
        'Ib_angle_p75': ib_ang_percentiles[3],
        'Ib_angle_p95': ib_ang_percentiles[4],
        'Ib_angle_p99': ib_ang_percentiles[5],
        'Ib_angle_iqr': ib_ang_iqr,
        
        # ===== Phase C Current Angle Features =====
        'Ic_angle_mean': ic_ang_stats['mean'],
        'Ic_angle_std': ic_ang_stats['std'],
        'Ic_angle_min': ic_ang_stats['min'],
        'Ic_angle_max': ic_ang_stats['max'],
        'Ic_angle_skew': ic_ang_stats['skew'],
        'Ic_angle_kurt': ic_ang_stats['kurt'],
        'Ic_angle_p01': ic_ang_percentiles[0],
        'Ic_angle_p05': ic_ang_percentiles[1],
        'Ic_angle_p25': ic_ang_percentiles[2],
        'Ic_angle_p75': ic_ang_percentiles[3],
        'Ic_angle_p95': ic_ang_percentiles[4],
        'Ic_angle_p99': ic_ang_percentiles[5],
        'Ic_angle_iqr': ic_ang_iqr,

        # ===== Frequency Features =====
        'frequency_mean': freq_stats['mean'],      # Supply frequency mean (off-nominal detection)
        'frequency_std': freq_stats['std'],        # Frequency std (stability proxy)
        'frequency_min': freq_stats['min'],
        'frequency_max': freq_stats['max'],
        'frequency_skew': freq_stats['skew'],
        'frequency_kurt': freq_stats['kurt'],
        'frequency_p01': freq_percentiles[0],
        'frequency_p05': freq_percentiles[1],
        'frequency_p25': freq_percentiles[2],
        'frequency_p75': freq_percentiles[3],
        'frequency_p95': freq_percentiles[4],
        'frequency_p99': freq_percentiles[5],
        'frequency_iqr': freq_iqr,

        # ===== ROCOF Features =====
        'rocof_mean': rocof_stats['mean'],         # Rate of change of freq, mean
        'rocof_std': rocof_stats['std'],
        'rocof_min': rocof_stats['min'],
        'rocof_max': rocof_stats['max'],
        'rocof_p01': rocof_percentiles[0],
        'rocof_p05': rocof_percentiles[1],
        'rocof_p25': rocof_percentiles[2],
        'rocof_p75': rocof_percentiles[3],
        'rocof_p95': rocof_percentiles[4],
        'rocof_p99': rocof_percentiles[5],
        'rocof_iqr': rocof_iqr,

        # ===== System-Level Features =====
        'voltage_imbalance': voltage_imbalance,    # Std deviation of phase voltages (imbalance metric)
        'current_imbalance': current_imbalance,    # Std deviation of phase currents (imbalance metric)
        'freq_deviation': freq_deviation,          # Deviation from nominal 50Hz
        'event_duration': event_duration,          # Number of samples in this event (duration indicator)
        'neg_seq_voltage_mag': v_seq2,             # Negative sequence voltage magnitude (symmetry/fault)
        'neg_seq_current_mag': i_seq2,             # Negative sequence current magnitude (symmetry/fault)

        # Frequency-domain (FFT & PSD)
        'Va_mag_dominant_freq': dominant_freq,            # Frequency with highest power in spectrum
        'Va_mag_spectral_centroid': spectral_centroid,    # Weighted mean frequency
        'Va_mag_band_energy_0_2hz': band_energy_0_2hz,    # Low-frequency energy (oscillations, instabilities)
        'Va_mag_band_energy_2_5hz': band_energy_2_5hz,
        'Va_mag_band_energy_5_10hz': band_energy_5_10hz,
        'Va_mag_total_energy': total_energy,
        'Va_mag_spectral_entropy': spectral_entropy,       # Distribution of power in spectrum
        'Va_mag_thd': thd,                                # Total Harmonic Distortion (simple approach)
    }

    return feature_row
