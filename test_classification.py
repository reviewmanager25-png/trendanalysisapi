"""
Revulog Classification Engine - Test Suite & Production Logic
=============================================================

This file contains:
1. Synthetic data generators for each pattern type
2. Comprehensive test cases
3. The classification logic itself
4. Validation that runs all tests and reports results

Run this file directly to execute all tests:
    python test_classification.py

All tests must pass before this logic can go to production.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json

# =============================================================================
# PATTERN DEFINITIONS
# =============================================================================

class State(Enum):
    CRITICAL = "CRITICAL"       # Acute spike in recent period
    RECURRING = "RECURRING"     # Periodic pattern with consistent gaps
    WORSENING = "WORSENING"     # Sustained upward trend
    EMERGING = "EMERGING"       # New issue (was absent, now present)
    IMPROVING = "IMPROVING"     # Sustained downward trend
    RESOLVED = "RESOLVED"       # Was problematic, now stable
    STABLE = "STABLE"           # Normal baseline, no significant pattern


@dataclass
class ClassificationResult:
    state: State
    confidence: str  # "High", "Medium", "Low", "Very Low"
    confidence_score: float  # 0.0 to 1.0
    spike_count: int
    is_recurring: bool
    period_days: Optional[float]
    trend_direction: Optional[str]  # "up", "down", None
    evidence: Dict


# =============================================================================
# SYNTHETIC DATA GENERATORS
# =============================================================================

def generate_stable_pattern(n_days: int = 90, base_rate: float = 10.0, 
                            noise_std: float = 3.0, seed: int = None) -> np.ndarray:
    """
    Generate a stable pattern with random noise around a constant baseline.
    
    This should be classified as STABLE.
    """
    if seed is not None:
        np.random.seed(seed)
    
    values = base_rate + np.random.normal(0, noise_std, n_days)
    return np.maximum(0, values)


def generate_worsening_pattern(n_days: int = 90, start_rate: float = 8.0,
                               end_rate: float = 35.0, noise_std: float = 4.0,
                               seed: int = None) -> np.ndarray:
    """
    Generate a worsening pattern with clear upward trend.
    
    Key characteristics:
    - Higher highs over time
    - Higher lows over time
    - Positive slope
    
    This should be classified as WORSENING, NOT RECURRING.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Linear trend
    trend = np.linspace(start_rate, end_rate, n_days)
    
    # Add noise
    noise = np.random.normal(0, noise_std, n_days)
    
    values = trend + noise
    return np.maximum(0, values)


def generate_recurring_pattern(n_days: int = 90, base_rate: float = 8.0,
                               spike_height: float = 35.0, period: int = 7,
                               spike_width: int = 2, noise_std: float = 3.0,
                               seed: int = None) -> np.ndarray:
    """
    Generate a recurring pattern with periodic spikes.
    
    Key characteristics:
    - Spikes occur at regular intervals
    - Returns to baseline between spikes
    - No overall upward or downward trend
    
    This should be classified as RECURRING, NOT WORSENING.
    """
    if seed is not None:
        np.random.seed(seed)
    
    values = np.full(n_days, base_rate)
    
    # Add periodic spikes
    for i in range(0, n_days, period):
        for w in range(spike_width):
            if i + w < n_days:
                # Spike with some variation
                spike_val = spike_height + np.random.normal(0, spike_height * 0.1)
                values[i + w] = max(values[i + w], spike_val)
    
    # Add baseline noise
    noise = np.random.normal(0, noise_std, n_days)
    values = values + noise
    
    return np.maximum(0, values)


def generate_critical_pattern(n_days: int = 90, base_rate: float = 8.0,
                              spike_height: float = 55.0, spike_start: int = 3,
                              spike_duration: int = 3, noise_std: float = 3.0,
                              seed: int = None) -> np.ndarray:
    """
    Generate a pattern with a critical spike in the recent period.
    
    Key characteristics:
    - Recent spike (within last ~7 days)
    - Spike is significantly above baseline
    - History was relatively stable
    
    This should be classified as CRITICAL.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Stable history
    values = base_rate + np.random.normal(0, noise_std, n_days)
    
    # Add critical spike at the end
    for i in range(spike_duration):
        if n_days - spike_start - i > 0:
            idx = n_days - spike_start - i
            values[idx] = spike_height + np.random.normal(0, 3)
    
    return np.maximum(0, values)


def generate_improving_pattern(n_days: int = 90, start_rate: float = 35.0,
                               end_rate: float = 8.0, noise_std: float = 4.0,
                               seed: int = None) -> np.ndarray:
    """
    Generate an improving pattern with clear downward trend.
    
    This should be classified as IMPROVING.
    """
    if seed is not None:
        np.random.seed(seed)
    
    trend = np.linspace(start_rate, end_rate, n_days)
    noise = np.random.normal(0, noise_std, n_days)
    
    values = trend + noise
    return np.maximum(0, values)


def generate_emerging_pattern(n_days: int = 90, quiet_rate: float = 2.0,
                              active_rate: float = 25.0, emergence_day: int = 60,
                              noise_std: float = 3.0, seed: int = None) -> np.ndarray:
    """
    Generate an emerging pattern where issue was absent then appeared.
    
    This should be classified as EMERGING.
    """
    if seed is not None:
        np.random.seed(seed)
    
    values = np.zeros(n_days)
    
    # Quiet period
    values[:emergence_day] = quiet_rate + np.random.normal(0, noise_std * 0.3, emergence_day)
    
    # Active period
    values[emergence_day:] = active_rate + np.random.normal(0, noise_std, n_days - emergence_day)
    
    return np.maximum(0, values)


def generate_resolved_pattern(n_days: int = 90, base_rate: float = 5.0,
                              problem_rate: float = 30.0, problem_start: int = 30,
                              problem_end: int = 60, noise_std: float = 3.0,
                              seed: int = None) -> np.ndarray:
    """
    Generate a resolved pattern where issue was problematic but is now quiet.
    
    This should be classified as RESOLVED.
    """
    if seed is not None:
        np.random.seed(seed)
    
    values = np.full(n_days, base_rate)
    
    # Problem period in the middle
    values[problem_start:problem_end] = problem_rate
    
    # Add noise
    noise = np.random.normal(0, noise_std, n_days)
    values = values + noise
    
    return np.maximum(0, values)


def generate_worsening_with_spikes(n_days: int = 90, start_rate: float = 5.0,
                                   end_rate: float = 25.0, spike_amplitude: float = 15.0,
                                   spike_frequency: int = 10, noise_std: float = 3.0,
                                   seed: int = None) -> np.ndarray:
    """
    Generate a WORSENING pattern that also has spikes.
    
    This is a tricky case - it has spikes but the PRIMARY pattern is worsening.
    The spikes are getting HIGHER over time (not returning to same baseline).
    
    Should be classified as WORSENING (not RECURRING).
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Rising baseline
    baseline = np.linspace(start_rate, end_rate, n_days)
    
    # Add spikes that rise WITH the baseline
    values = baseline.copy()
    for i in range(0, n_days, spike_frequency):
        if i < n_days:
            # Spike height increases with baseline
            local_baseline = baseline[i]
            values[i] = local_baseline + spike_amplitude * (1 + i / n_days)
    
    # Add noise
    noise = np.random.normal(0, noise_std, n_days)
    values = values + noise
    
    return np.maximum(0, values)


def generate_recurring_stable_baseline(n_days: int = 90, base_rate: float = 10.0,
                                       spike_height: float = 40.0, period: int = 7,
                                       noise_std: float = 2.0, seed: int = None) -> np.ndarray:
    """
    Generate a RECURRING pattern where baseline stays constant.
    
    Key difference from worsening_with_spikes:
    - Baseline does NOT increase
    - Spikes return to the SAME level each time
    - Lows stay at the SAME level
    
    Should be classified as RECURRING.
    """
    if seed is not None:
        np.random.seed(seed)
    
    values = np.full(n_days, base_rate)
    
    # Add consistent spikes
    for i in range(0, n_days, period):
        if i < n_days:
            values[i] = spike_height
    
    noise = np.random.normal(0, noise_std, n_days)
    values = values + noise
    
    return np.maximum(0, values)


# =============================================================================
# CORE STATISTICAL FUNCTIONS
# =============================================================================

def compute_robust_statistics(values: np.ndarray) -> Dict:
    """
    Compute robust statistics using median and MAD.
    
    For sparse data (many zeros), we need special handling:
    - If >70% zeros: the baseline IS zero, non-zeros are the spikes
    - If 50-70% zeros: use median of non-zeros for baseline
    - Otherwise: use standard median
    
    Returns dict with: median, mad, robust_std, threshold, baseline
    """
    if len(values) == 0:
        return {"median": 0, "mad": 0, "robust_std": 0, "threshold": 0, "baseline": 0}
    
    # Check sparsity
    zero_ratio = np.sum(values == 0) / len(values)
    non_zero = values[values > 0]
    
    if zero_ratio > 0.7:
        # Very sparse data - zeros are the baseline, non-zeros are spikes
        median = 0
        if len(non_zero) > 0:
            threshold = max(np.min(non_zero) * 0.5, 5)
        else:
            threshold = 5
        return {
            "median": median,
            "mad": 0,
            "robust_std": 0,
            "threshold": threshold,
            "baseline": median
        }
    elif zero_ratio > 0.5:
        # Moderately sparse - use non-zero values for baseline
        if len(non_zero) >= 3:
            median = np.median(non_zero)
            mad = np.median(np.abs(non_zero - median))
        else:
            median = np.median(values)
            mad = np.median(np.abs(values - median))
    else:
        median = np.median(values)
        mad = np.median(np.abs(values - median))
    
    robust_std = 1.4826 * mad  # Scale factor for normal distribution equivalence
    
    # Threshold: 2.5 sigma above median, but at least 30% above or +5 absolute
    threshold = max(
        median + 2.5 * robust_std,
        median * 1.3,
        median + 5
    )
    
    return {
        "median": median,
        "mad": mad,
        "robust_std": robust_std,
        "threshold": threshold,
        "baseline": median
    }


def detect_spikes(values: np.ndarray, threshold: float, 
                  min_absolute: float = 5.0) -> List[int]:
    """
    Detect indices where values exceed threshold.
    
    A spike must be both:
    1. Above the threshold
    2. Above a minimum absolute value (to avoid noise)
    """
    spikes = []
    for i, v in enumerate(values):
        if v > threshold and v >= min_absolute:
            spikes.append(i)
    return spikes


def group_spikes_into_events(spike_indices: List[int], 
                             max_gap: int = 3, n_total: int = None) -> List[Dict]:
    """
    Group consecutive/nearby spikes into events.
    
    An "event" is a cluster of elevated days. This prevents counting
    "Monday-Tuesday-Wednesday spike" as 3 separate events.
    
    For very short data (weekly aggregates), use smaller max_gap to preserve 
    distinct event patterns.
    
    Returns list of events, each with start, end, and duration.
    """
    if not spike_indices:
        return []
    
    # Adjust max_gap based on data length
    if n_total is not None:
        if n_total < 20:  # Weekly data (< 20 weeks)
            max_gap = 1   # Only group truly adjacent
        elif n_total < 30:
            max_gap = min(max_gap, 2)
    
    events = []
    current = {"start": spike_indices[0], "end": spike_indices[0]}
    
    for idx in spike_indices[1:]:
        if idx - current["end"] <= max_gap:
            current["end"] = idx
        else:
            current["duration"] = current["end"] - current["start"] + 1
            events.append(current)
            current = {"start": idx, "end": idx}
    
    current["duration"] = current["end"] - current["start"] + 1
    events.append(current)
    
    return events


def compute_event_gaps(events: List[Dict]) -> List[int]:
    """
    Compute gaps between consecutive events.
    """
    if len(events) < 2:
        return []
    
    gaps = []
    for i in range(1, len(events)):
        gap = events[i]["start"] - events[i-1]["end"]
        gaps.append(gap)
    
    return gaps


def analyze_trend(values: np.ndarray, window_size: int = None) -> Dict:
    """
    Comprehensive trend analysis using multiple methods.
    
    Returns:
    - direction: "up", "down", or "none"
    - strength: how strong the trend is (0-1 scale)
    - evidence: dict with details from each method
    
    Methods used:
    1. Linear regression slope
    2. Higher highs / higher lows analysis
    3. Segment comparison (first third vs last third)
    4. Mann-Kendall trend test approximation
    """
    n = len(values)
    if n < 14:
        return {"direction": "none", "strength": 0, "evidence": {"reason": "insufficient_data"}}
    
    if window_size is None:
        window_size = max(7, n // 6)
    
    evidence = {}
    up_votes = 0
    down_votes = 0
    
    # Method 1: Linear regression
    x = np.arange(n)
    slope, intercept = np.polyfit(x, values, 1)
    r_squared = 1 - np.sum((values - (slope * x + intercept))**2) / np.sum((values - np.mean(values))**2)
    
    # Normalize slope by mean to get % change per day
    mean_val = np.mean(values)
    if mean_val > 0:
        slope_pct = slope / mean_val * 100
    else:
        slope_pct = 0
    
    evidence["slope_pct_per_day"] = round(slope_pct, 4)
    evidence["r_squared"] = round(r_squared, 3)
    
    # Significant if slope explains variance and is meaningful
    if slope_pct > 0.2 and r_squared > 0.15:
        up_votes += 1
        if r_squared > 0.3:
            up_votes += 1
    elif slope_pct < -0.2 and r_squared > 0.15:
        down_votes += 1
        if r_squared > 0.3:
            down_votes += 1
    
    # Method 2: Higher highs / higher lows
    quarter = n // 4
    if quarter >= 5:
        q1 = values[:quarter]
        q4 = values[-quarter:]
        
        q1_max, q4_max = np.max(q1), np.max(q4)
        q1_min, q4_min = np.min(q1), np.min(q4)
        q1_median, q4_median = np.median(q1), np.median(q4)
        
        evidence["q1_max"] = round(q1_max, 1)
        evidence["q4_max"] = round(q4_max, 1)
        evidence["q1_min"] = round(q1_min, 1)
        evidence["q4_min"] = round(q4_min, 1)
        
        # Higher highs AND higher lows = strong uptrend
        higher_highs = q4_max > q1_max * 1.15
        higher_lows = q4_min > q1_min * 1.15
        higher_median = q4_median > q1_median * 1.2
        
        lower_highs = q4_max < q1_max * 0.85
        lower_lows = q4_min < q1_min * 0.85
        lower_median = q4_median < q1_median * 0.8
        
        evidence["higher_highs"] = higher_highs
        evidence["higher_lows"] = higher_lows
        evidence["lower_highs"] = lower_highs
        evidence["lower_lows"] = lower_lows
        
        if higher_highs and higher_lows:
            up_votes += 2
        elif higher_highs or higher_median:
            up_votes += 1
        
        if lower_highs and lower_lows:
            down_votes += 2
        elif lower_highs or lower_median:
            down_votes += 1
    
    # Method 3: Segment means comparison
    third = n // 3
    if third >= 5:
        first_third = values[:third]
        last_third = values[-third:]
        
        first_mean = np.mean(first_third)
        last_mean = np.mean(last_third)
        
        evidence["first_third_mean"] = round(first_mean, 1)
        evidence["last_third_mean"] = round(last_mean, 1)
        
        if last_mean > first_mean * 1.25:
            up_votes += 1
        elif last_mean < first_mean * 0.75:
            down_votes += 1
    
    # Method 4: Rolling window comparison
    if n >= 28:
        first_window = values[:window_size]
        last_window = values[-window_size:]
        
        first_w_mean = np.mean(first_window)
        last_w_mean = np.mean(last_window)
        
        change_ratio = last_w_mean / (first_w_mean + 0.01)
        evidence["window_change_ratio"] = round(change_ratio, 2)
        
        if change_ratio > 1.4:
            up_votes += 1
        elif change_ratio < 0.7:
            down_votes += 1
    
    # Determine direction
    evidence["up_votes"] = up_votes
    evidence["down_votes"] = down_votes
    
    if up_votes >= 3 and up_votes > down_votes + 1:
        direction = "up"
        strength = min(1.0, up_votes / 5)
    elif down_votes >= 3 and down_votes > up_votes + 1:
        direction = "down"
        strength = min(1.0, down_votes / 5)
    else:
        direction = "none"
        strength = 0
    
    return {
        "direction": direction,
        "strength": strength,
        "evidence": evidence
    }


def analyze_periodicity(values: np.ndarray, events: List[Dict],
                        min_period: int = 4, max_period: int = 45) -> Dict:
    """
    Analyze periodicity using multiple methods.
    
    Methods:
    1. Gap analysis (if we have events) - most reliable
    2. FFT/periodogram - good for clean signals
    3. Autocorrelation - backup check
    
    IMPORTANT: We require STRONG evidence to claim periodicity.
    False positives here cause WORSENING to be mislabeled as RECURRING.
    
    Returns:
    - detected: bool
    - period: estimated period in days
    - confidence: "High", "Medium", "Low"
    - method: which method detected it
    """
    n = len(values)
    results = {"detected": False, "period": None, "confidence": "Low", "evidence": {}}
    
    # Method 1: Gap analysis (most reliable if we have clear events)
    if len(events) >= 3:
        gaps = compute_event_gaps(events)
        if len(gaps) >= 2:
            gap_mean = np.mean(gaps)
            gap_std = np.std(gaps)
            gap_cv = gap_std / (gap_mean + 0.01)  # Coefficient of variation
            
            results["evidence"]["gap_mean"] = round(gap_mean, 1)
            results["evidence"]["gap_std"] = round(gap_std, 1)
            results["evidence"]["gap_cv"] = round(gap_cv, 2)
            results["evidence"]["num_events"] = len(events)
            results["evidence"]["num_gaps"] = len(gaps)
            
            # If gaps are consistent (low CV), we have periodicity
            # Require CV < 0.35 for high confidence, < 0.5 for medium
            if gap_mean >= min_period and gap_mean <= max_period:
                if gap_cv < 0.35:
                    results["detected"] = True
                    results["period"] = gap_mean
                    results["confidence"] = "High"
                    results["method"] = "gap_analysis"
                    return results
                elif gap_cv < 0.5 and len(events) >= 4:
                    results["detected"] = True
                    results["period"] = gap_mean
                    results["confidence"] = "Medium"
                    results["method"] = "gap_analysis"
                    return results
    
    # Method 2: FFT-based detection
    if n >= min_period * 4:  # Need at least 4 cycles
        try:
            # Center and window the signal
            centered = values - np.mean(values)
            window = np.hanning(n)
            windowed = centered * window
            
            # Compute FFT
            fft_vals = np.fft.rfft(windowed)
            freqs = np.fft.rfftfreq(n, d=1.0)
            power = np.abs(fft_vals) ** 2
            
            # Convert to periods, filter valid range
            with np.errstate(divide='ignore', invalid='ignore'):
                periods = np.where(freqs > 0, 1.0 / freqs, np.inf)
            
            valid_mask = (periods >= min_period) & (periods <= max_period) & (periods < n / 3)
            
            if np.any(valid_mask):
                valid_indices = np.where(valid_mask)[0]
                valid_power = power[valid_indices]
                valid_periods = periods[valid_indices]
                
                # Find strongest peak
                max_idx = np.argmax(valid_power)
                best_period = valid_periods[max_idx]
                best_power = valid_power[max_idx]
                
                # Compute SNR using median for robustness
                other_power = np.delete(valid_power, max_idx)
                if len(other_power) > 2:
                    noise_level = np.median(other_power)
                    if noise_level > 0:
                        snr = best_power / noise_level
                    else:
                        snr = 1.0
                else:
                    snr = 1.0
                
                results["evidence"]["fft_period"] = round(best_period, 1)
                results["evidence"]["fft_snr"] = round(snr, 2)
                
                # Require higher SNR threshold
                if snr > 6.0:
                    results["detected"] = True
                    results["period"] = best_period
                    results["confidence"] = "High" if snr > 10.0 else "Medium"
                    results["method"] = "fft"
                    return results
        except Exception as e:
            results["evidence"]["fft_error"] = str(e)
    
    # Method 3: Simple autocorrelation at common periods (backup)
    if n >= 35 and len(events) >= 2:
        best_autocorr = 0
        best_period = None
        
        for test_period in [7, 14, 21, 28]:
            if test_period < n // 3:
                try:
                    x1 = values[:-test_period]
                    x2 = values[test_period:]
                    
                    if np.std(x1) > 0.01 and np.std(x2) > 0.01:
                        autocorr = np.corrcoef(x1, x2)[0, 1]
                        
                        if not np.isnan(autocorr):
                            results["evidence"][f"autocorr_{test_period}d"] = round(autocorr, 3)
                            
                            if autocorr > best_autocorr:
                                best_autocorr = autocorr
                                best_period = test_period
                except:
                    pass
        
        # Require stronger autocorrelation (> 0.5) and multiple events
        if best_autocorr > 0.5 and len(events) >= 3:
            results["detected"] = True
            results["period"] = best_period
            results["confidence"] = "Medium" if best_autocorr > 0.65 else "Low"
            results["method"] = "autocorrelation"
            return results
    
    return results


def analyze_stability(values: np.ndarray, threshold: float, spike_indices: List[int]) -> Dict:
    """
    Determine if the time series is truly stable.
    
    STABLE is a POSITIVE classification, not a default.
    
    Checks:
    1. Low spike rate (< 10% of days)
    2. Low coefficient of variation
    3. No significant trend
    4. No periodic pattern
    """
    n = len(values)
    
    if n < 14:
        return {"is_stable": False, "score": 0.3, "reason": "insufficient_data"}
    
    evidence = {}
    stability_score = 1.0
    
    # Check 1: Spike rate
    spike_rate = len(spike_indices) / n
    evidence["spike_rate"] = round(spike_rate, 3)
    
    if spike_rate > 0.15:
        stability_score -= 0.4
        evidence["spike_issue"] = "high"
    elif spike_rate > 0.08:
        stability_score -= 0.2
        evidence["spike_issue"] = "moderate"
    
    # Check 2: Coefficient of variation
    mean_val = np.mean(values)
    std_val = np.std(values)
    cv = std_val / (mean_val + 0.01)
    evidence["cv"] = round(cv, 3)
    
    if cv > 0.6:
        stability_score -= 0.3
        evidence["cv_issue"] = "high"
    elif cv > 0.4:
        stability_score -= 0.15
        evidence["cv_issue"] = "moderate"
    
    # Check 3: Trend (simple check)
    if n >= 28:
        first_half = np.mean(values[:n//2])
        second_half = np.mean(values[n//2:])
        change_ratio = second_half / (first_half + 0.01)
        evidence["half_change_ratio"] = round(change_ratio, 2)
        
        if change_ratio > 1.3 or change_ratio < 0.7:
            stability_score -= 0.25
            evidence["trend_issue"] = True
    
    # Final determination
    is_stable = stability_score >= 0.5 and spike_rate < 0.1
    
    return {
        "is_stable": is_stable,
        "score": max(0, stability_score),
        "evidence": evidence
    }


# =============================================================================
# MASTER CLASSIFICATION FUNCTION
# =============================================================================

def classify(values: np.ndarray, tier: str = "MEDIUM") -> ClassificationResult:
    """
    Master classification function - PRODUCTION VERSION.
    
    CRITICAL DESIGN DECISIONS:
    
    1. CRITICAL is for UNEXPECTED spikes that don't fit a pattern:
       - If there's a recurring pattern and the spike is part of it → RECURRING
       - If there's a worsening trend and spike is at the peak → WORSENING  
       - If spike appears out of nowhere on stable baseline → CRITICAL
    
    2. WORSENING vs RECURRING:
       - WORSENING: the LOWS are rising (baseline creep)
       - RECURRING: returns to SAME baseline each time
       - Key metric: 25th percentile comparison first vs last quarter
    
    3. STABLE must be PROVEN:
       - Low spike rate, low variability, no trend, no periodicity
       - Default fallback with LOW confidence
    
    Order of checks:
    1. EMERGING (check first - new issues appearing)
    2. RECURRING vs WORSENING (check together - need to distinguish)
    3. CRITICAL (unexpected spike with no pattern)
    4. IMPROVING (downward trend)
    5. RESOLVED (was bad, now quiet)
    6. STABLE (proven or default)
    """
    n = len(values)
    
    # Handle insufficient data
    if n < 7:
        return ClassificationResult(
            state=State.STABLE,
            confidence="Very Low",
            confidence_score=0.3,
            spike_count=0,
            is_recurring=False,
            period_days=None,
            trend_direction=None,
            evidence={"note": "Insufficient data (< 7 days)"}
        )
    
    # =========================================================================
    # STEP 1: COMPUTE ALL METRICS
    # =========================================================================
    
    # Compute robust statistics
    stats = compute_robust_statistics(values)
    baseline = stats["baseline"]
    threshold = stats["threshold"]
    
    # Detect spikes
    spike_indices = detect_spikes(values, threshold)
    spike_events = group_spikes_into_events(spike_indices, n_total=n)
    num_spikes = len(spike_indices)
    num_events = len(spike_events)
    
    # Analyze trend
    trend = analyze_trend(values)
    
    # Analyze periodicity - only if we have enough events
    # Don't run periodicity analysis if < 3 events to avoid false positives
    if num_events >= 3:
        periodicity = analyze_periodicity(values, spike_events)
    else:
        periodicity = {"detected": False, "period": None, "confidence": "Low", "evidence": {}}
    
    # Analyze stability
    stability = analyze_stability(values, threshold, spike_indices)
    
    # Check for recent spikes
    recent_window = min(7, max(3, n // 10))
    recent_indices = [i for i in spike_indices if i >= n - recent_window]
    has_recent_spike = len(recent_indices) > 0
    
    if has_recent_spike:
        recent_max = max(values[i] for i in recent_indices)
        spike_severity = (recent_max - baseline) / max(baseline, 1)
    else:
        recent_max = 0
        spike_severity = 0
    
    # Build common evidence dict
    base_evidence = {
        "baseline": round(baseline, 1),
        "threshold": round(threshold, 1),
        "total_spikes": num_spikes,
        "spike_events": num_events
    }
    
    # =========================================================================
    # EARLY CHECK: Clear RECURRING pattern (before CRITICAL)
    # =========================================================================
    # For short data (weekly aggregates), 2 distinct events can indicate recurring
    # For longer data, require 3+ events
    
    min_events_for_recurring = 2 if n < 20 else 3
    
    if num_events >= min_events_for_recurring:
        gaps = compute_event_gaps(spike_events)
        if len(gaps) >= 1:  # Need at least 1 gap (2 events)
            gap_mean = np.mean(gaps)
            gap_std = np.std(gaps) if len(gaps) > 1 else 0
            gap_cv = gap_std / (gap_mean + 0.01) if len(gaps) > 1 else 0
            
            # Calculate average spike magnitude relative to baseline
            spike_values = [values[i] for i in spike_indices]
            avg_spike_height = np.mean(spike_values)
            spike_lift = avg_spike_height / max(baseline, 1)
            
            # Check spike value consistency - true recurring has similar spike heights
            spike_value_cv = np.std(spike_values) / (np.mean(spike_values) + 0.01)
            spikes_consistent = spike_value_cv < 0.5  # Strict: similar spike magnitudes
            
            # For percentage data, also check absolute difference
            avg_spike_absolute_diff = avg_spike_height - baseline
            has_significant_spikes = spike_lift >= 2.2 or avg_spike_absolute_diff >= 25
            has_very_significant_spikes = spike_lift >= 2.8 or avg_spike_absolute_diff >= 35
            
            # For 2 events, require stronger evidence
            if len(gaps) == 1:
                # With only 2 spikes, require VERY significant spikes
                # With 3+ spikes, regular significance is enough
                if num_spikes >= 3:
                    is_valid_recurring = (
                        gap_mean >= 2 and 
                        gap_mean <= n // 2 and  # Gap shouldn't be more than half the period
                        has_significant_spikes and
                        spikes_consistent
                    )
                else:
                    # Only 2 spikes - require very strong evidence
                    is_valid_recurring = (
                        gap_mean >= 2 and 
                        gap_mean <= n // 2 and
                        has_very_significant_spikes and
                        spikes_consistent
                    )
            else:
                is_valid_recurring = (
                    gap_cv < 0.5 and 
                    gap_mean >= 2 and 
                    has_significant_spikes and
                    spikes_consistent
                )
            
            if is_valid_recurring:
                # Check if baseline is stable (not rising)
                # For short data, skip this check as percentiles are unreliable
                quarter = max(n // 4, 2)
                if n >= 30 and quarter >= 5:
                    # Compute percentile excluding spike days for robustness
                    non_spike_mask = np.ones(n, dtype=bool)
                    for idx in spike_indices:
                        non_spike_mask[idx] = False
                    
                    first_q_vals = values[:quarter][non_spike_mask[:quarter]]
                    last_q_vals = values[-quarter:][non_spike_mask[-quarter:]]
                    
                    if len(first_q_vals) >= 2 and len(last_q_vals) >= 2:
                        first_q_p25 = np.percentile(first_q_vals, 25)
                        last_q_p25 = np.percentile(last_q_vals, 25)
                        baseline_rising = last_q_p25 > first_q_p25 * 1.3
                    else:
                        baseline_rising = False
                else:
                    # For short data, don't check baseline rising
                    baseline_rising = False
                
                if not baseline_rising:
                    confidence = "Medium" if len(gaps) == 1 else ("High" if gap_cv < 0.3 else "Medium")
                    return ClassificationResult(
                        state=State.RECURRING,
                        confidence=confidence,
                        confidence_score=min(0.9, 0.55 + num_events * 0.07),
                        spike_count=num_spikes,
                        is_recurring=True,
                        period_days=gap_mean,
                        trend_direction=None,
                        evidence={
                            **base_evidence,
                            "gap_mean": round(gap_mean, 1),
                            "gap_cv": round(gap_cv, 2),
                            "spike_lift": round(spike_lift, 2),
                            "detection_method": "consistent_gaps"
                        }
                    )
    
    # =========================================================================
    # EARLY CHECK: CRITICAL (stable history + sudden spike)
    # =========================================================================
    # This check happens after recurring check because:
    # - A recurring pattern with recent spike should be RECURRING
    # - CRITICAL is for unexpected spikes on stable baseline
    
    if has_recent_spike and spike_severity >= 1.5:
        # Compute history stability (excluding recent window)
        if n > recent_window + 14:
            history = values[:n - recent_window]
            history_spikes = [i for i in spike_indices if i < n - recent_window]
            history_spike_rate = len(history_spikes) / len(history)
            history_cv = np.std(history) / (np.mean(history) + 0.01)
            
            # History is considered stable if:
            # - Low spike rate (< 8%)
            # - Low coefficient of variation (< 0.5)
            history_was_stable = history_spike_rate < 0.08 and history_cv < 0.5
            
            if history_was_stable:
                return ClassificationResult(
                    state=State.CRITICAL,
                    confidence="High" if spike_severity >= 2.5 else "Medium",
                    confidence_score=min(0.95, 0.6 + spike_severity * 0.12),
                    spike_count=num_spikes,
                    is_recurring=False,
                    period_days=None,
                    trend_direction=None,
                    evidence={
                        **base_evidence,
                        "recent_spike_value": round(recent_max, 1),
                        "spike_severity": f"{spike_severity:.1f}x baseline",
                        "history_spike_rate": f"{history_spike_rate:.1%}",
                        "history_cv": round(history_cv, 2),
                        "note": "Sudden spike after stable history"
                    }
                )
    
    # =========================================================================
    # STEP 2: CHECK FOR PATTERNS
    # =========================================================================
    
    # --- CHECK EMERGING FIRST ---
    # A new issue appearing looks like "recent spikes" but is fundamentally different
    if n >= 30:
        cutoff = n * 2 // 3
        first_portion = values[:cutoff]
        last_portion = values[cutoff:]
        
        first_mean = np.mean(first_portion)
        last_mean = np.mean(last_portion)
        first_max = np.max(first_portion)
        
        # Emerging: first portion was quiet, last portion is active
        if (first_mean < 8 and last_mean > 20 and last_mean > first_mean * 3 and
            first_max < threshold * 0.8):
            return ClassificationResult(
                state=State.EMERGING,
                confidence="High" if last_mean > first_mean * 5 else "Medium",
                confidence_score=0.8,
                spike_count=num_spikes,
                is_recurring=False,
                period_days=None,
                trend_direction="up",
                evidence={
                    **base_evidence,
                    "first_portion_mean": round(first_mean, 1),
                    "last_portion_mean": round(last_mean, 1),
                    "ratio": round(last_mean / max(first_mean, 0.1), 1)
                }
            )
    
    # --- ANALYZE BASELINE STABILITY (key for RECURRING vs WORSENING) ---
    baseline_stable = True
    baseline_change = 0
    
    quarter = n // 4
    if quarter >= 5:
        first_q_p25 = np.percentile(values[:quarter], 25)
        last_q_p25 = np.percentile(values[-quarter:], 25)
        if first_q_p25 > 0.5:
            baseline_change = (last_q_p25 - first_q_p25) / first_q_p25
        else:
            baseline_change = last_q_p25 - first_q_p25
        
        # Baseline is rising if lows increased by > 25%
        baseline_stable = baseline_change < 0.25
    
    # --- CHECK RECURRING (with stable baseline) ---
    # Additional guards:
    # 1. Don't call it recurring if baseline CV is high (noisy stable)
    # 2. Require meaningful spike lift
    # 3. Require consistent spike magnitudes
    baseline_cv = np.std(values) / (np.mean(values) + 0.01)
    
    # Calculate spike lift and consistency for validation
    if spike_indices:
        spike_values = [values[i] for i in spike_indices]
        avg_spike_height = np.mean(spike_values)
        spike_lift = avg_spike_height / max(baseline, 1)
        spike_value_cv = np.std(spike_values) / (np.mean(spike_values) + 0.01)
        spikes_consistent = spike_value_cv < 0.5
    else:
        spike_lift = 1.0
        spikes_consistent = False
    
    if periodicity["detected"] and baseline_stable and baseline_cv < 0.45 and spike_lift >= 2.2 and spikes_consistent:
        return ClassificationResult(
            state=State.RECURRING,
            confidence=periodicity.get("confidence", "Medium"),
            confidence_score=min(0.92, 0.55 + num_events * 0.06),
            spike_count=num_spikes,
            is_recurring=True,
            period_days=periodicity.get("period"),
            trend_direction=None,
            evidence={
                **base_evidence,
                "periodicity": periodicity.get("evidence", {}),
                "baseline_stable": True,
                "baseline_change_pct": round(baseline_change * 100, 1),
                "spike_lift": round(spike_lift, 2)
            }
        )
    
    # --- CHECK WORSENING ---
    # Either: rising baseline with periodicity, OR clear uptrend without periodicity
    if not baseline_stable and (periodicity["detected"] or num_events >= 2):
        # Rising baseline with spikes = WORSENING with recurring component
        return ClassificationResult(
            state=State.WORSENING,
            confidence="High" if baseline_change > 0.4 else "Medium",
            confidence_score=min(0.9, 0.55 + baseline_change * 0.5),
            spike_count=num_spikes,
            is_recurring=periodicity["detected"],
            period_days=periodicity.get("period"),
            trend_direction="up",
            evidence={
                **base_evidence,
                "baseline_change_pct": round(baseline_change * 100, 1),
                "note": "Rising baseline with periodic spikes" if periodicity["detected"] else "Rising baseline with spikes"
            }
        )
    
    # Check for worsening trend without clear periodicity
    if trend["direction"] == "up" and trend["strength"] >= 0.4:
        # Verify lows are rising
        if quarter >= 5:
            first_q_p25 = np.percentile(values[:quarter], 25)
            last_q_p25 = np.percentile(values[-quarter:], 25)
            lows_rising = last_q_p25 > first_q_p25 * 1.15
        else:
            lows_rising = trend["evidence"].get("higher_lows", False)
        
        if lows_rising or trend["strength"] >= 0.6:
            return ClassificationResult(
                state=State.WORSENING,
                confidence="High" if trend["strength"] >= 0.6 else "Medium",
                confidence_score=min(0.92, 0.5 + trend["strength"] * 0.4),
                spike_count=num_spikes,
                is_recurring=False,
                period_days=None,
                trend_direction="up",
                evidence={**base_evidence, "trend": trend["evidence"]}
            )
    
    # --- CHECK CRITICAL ---
    # CRITICAL is for unexpected spikes when NO pattern explains them
    # We've already handled: EMERGING, RECURRING, WORSENING
    # If we're here and there's a recent spike, it's unexpected
    
    if has_recent_spike and spike_severity >= 1.0:
        # Check if this spike is truly unexpected
        # It's unexpected if: stable history (low spike rate) + sudden spike
        
        # Count historical spikes (before recent window)
        historical_spikes = [i for i in spike_indices if i < n - recent_window]
        historical_spike_rate = len(historical_spikes) / max(n - recent_window, 1)
        
        # Critical if: historical was quiet (< 5% spike rate) and now spiking
        # OR spike is extremely severe (> 2x baseline)
        is_truly_unexpected = historical_spike_rate < 0.08 or spike_severity >= 2.0
        
        if is_truly_unexpected:
            return ClassificationResult(
                state=State.CRITICAL,
                confidence="High" if spike_severity >= 2.0 else "Medium",
                confidence_score=min(0.95, 0.6 + spike_severity * 0.12),
                spike_count=num_spikes,
                is_recurring=False,
                period_days=None,
                trend_direction=None,
                evidence={
                    **base_evidence,
                    "recent_spike_value": round(recent_max, 1),
                    "spike_severity": f"{spike_severity:.1f}x baseline",
                    "historical_spike_rate": f"{historical_spike_rate:.1%}",
                    "note": "Unexpected spike - history was stable"
                }
            )
    
    # --- CHECK IMPROVING ---
    if trend["direction"] == "down" and trend["strength"] >= 0.4:
        quarter = max(n // 4, 7)
        first_portion_mean = np.mean(values[:quarter])
        last_portion_mean = np.mean(values[-quarter:])
        
        # Was elevated (first portion mean notably above last)
        was_elevated = first_portion_mean > max(threshold * 0.6, last_portion_mean * 1.5)
        
        if was_elevated and last_portion_mean < first_portion_mean * 0.65:
            return ClassificationResult(
                state=State.IMPROVING,
                confidence="High" if trend["strength"] >= 0.6 else "Medium",
                confidence_score=min(0.88, 0.5 + trend["strength"] * 0.4),
                spike_count=num_spikes,
                is_recurring=False,
                period_days=None,
                trend_direction="down",
                evidence={
                    **base_evidence, 
                    "trend": trend["evidence"],
                    "first_portion_mean": round(first_portion_mean, 1),
                    "last_portion_mean": round(last_portion_mean, 1)
                }
            )
    
    # --- CHECK RESOLVED ---
    if n >= 45:
        third = n // 3
        early = values[:third]
        middle = values[third:2*third]
        recent = values[2*third:]
        
        middle_mean = np.mean(middle)
        recent_mean = np.mean(recent)
        recent_max = np.max(recent)
        
        # Resolved: middle was bad, recent is quiet
        if middle_mean > threshold and recent_mean < baseline * 0.8 and recent_max < threshold:
            return ClassificationResult(
                state=State.RESOLVED,
                confidence="High" if recent_max < baseline * 0.7 else "Medium",
                confidence_score=0.82,
                spike_count=num_spikes,
                is_recurring=False,
                period_days=None,
                trend_direction=None,
                evidence={
                    **base_evidence,
                    "middle_period_mean": round(middle_mean, 1),
                    "recent_mean": round(recent_mean, 1)
                }
            )
    
    # =========================================================================
    # STEP 3: STABLE (must be proven) or FALLBACK
    # =========================================================================
    
    if stability["is_stable"]:
        return ClassificationResult(
            state=State.STABLE,
            confidence="High" if stability["score"] > 0.7 else "Medium",
            confidence_score=min(0.85, 0.5 + stability["score"] * 0.4),
            spike_count=num_spikes,
            is_recurring=False,
            period_days=None,
            trend_direction=None,
            evidence={**base_evidence, "stability": stability["evidence"]}
        )
    
    # FALLBACK - has some activity but no clear pattern
    if num_spikes > 0 or num_events > 0:
        return ClassificationResult(
            state=State.STABLE,
            confidence="Low",
            confidence_score=0.45,
            spike_count=num_spikes,
            is_recurring=False,
            period_days=None,
            trend_direction=None,
            evidence={
                **base_evidence,
                "note": "Some activity detected but no clear pattern",
                "stability": stability["evidence"]
            }
        )
    
    # Truly quiet
    return ClassificationResult(
        state=State.STABLE,
        confidence="Medium",
        confidence_score=0.7,
        spike_count=0,
        is_recurring=False,
        period_days=None,
        trend_direction=None,
        evidence={**base_evidence, "status": "No significant issues detected"}
    )


# =============================================================================
# TEST SUITE
# =============================================================================

class TestResult:
    def __init__(self, name: str, expected: State, actual: State, 
                 passed: bool, details: str = ""):
        self.name = name
        self.expected = expected
        self.actual = actual
        self.passed = passed
        self.details = details
    
    def __repr__(self):
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return f"{status} | {self.name}: expected {self.expected.value}, got {self.actual.value}" + \
               (f" | {self.details}" if self.details else "")


def run_tests() -> List[TestResult]:
    """
    Run comprehensive test suite.
    
    Each test generates synthetic data with a known pattern and verifies
    the classifier produces the correct state.
    """
    results = []
    
    # =========================================================================
    # STABLE PATTERN TESTS
    # =========================================================================
    
    # Test 1: Pure stable pattern
    data = generate_stable_pattern(n_days=90, base_rate=10, noise_std=2, seed=1)
    result = classify(data)
    results.append(TestResult(
        "STABLE_pure_pattern",
        State.STABLE,
        result.state,
        result.state == State.STABLE,
        f"spike_count={result.spike_count}"
    ))
    
    # Test 2: Stable with low noise
    data = generate_stable_pattern(n_days=90, base_rate=15, noise_std=1.5, seed=2)
    result = classify(data)
    results.append(TestResult(
        "STABLE_low_noise",
        State.STABLE,
        result.state,
        result.state == State.STABLE
    ))
    
    # =========================================================================
    # WORSENING PATTERN TESTS
    # =========================================================================
    
    # Test 3: Clear worsening trend
    data = generate_worsening_pattern(n_days=90, start_rate=8, end_rate=40, noise_std=4, seed=3)
    result = classify(data)
    results.append(TestResult(
        "WORSENING_clear_trend",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING,
        f"trend_dir={result.trend_direction}"
    ))
    
    # Test 4: Worsening with spikes (should NOT be RECURRING)
    data = generate_worsening_with_spikes(n_days=90, start_rate=5, end_rate=30, 
                                          spike_amplitude=12, spike_frequency=10, seed=4)
    result = classify(data)
    results.append(TestResult(
        "WORSENING_with_spikes",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING,
        f"spikes={result.spike_count}, period={result.period_days}"
    ))
    
    # Test 5: Moderate worsening
    data = generate_worsening_pattern(n_days=90, start_rate=10, end_rate=25, noise_std=3, seed=5)
    result = classify(data)
    results.append(TestResult(
        "WORSENING_moderate",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING
    ))
    
    # =========================================================================
    # RECURRING PATTERN TESTS
    # =========================================================================
    
    # Test 6: Clear weekly recurring
    data = generate_recurring_stable_baseline(n_days=90, base_rate=10, spike_height=45, 
                                              period=7, seed=6)
    result = classify(data)
    results.append(TestResult(
        "RECURRING_weekly",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"period={result.period_days}"
    ))
    
    # Test 7: Bi-weekly recurring
    data = generate_recurring_stable_baseline(n_days=90, base_rate=10, spike_height=40, 
                                              period=14, seed=7)
    result = classify(data)
    results.append(TestResult(
        "RECURRING_biweekly",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"period={result.period_days}"
    ))
    
    # Test 8: Recurring with some noise
    data = generate_recurring_pattern(n_days=90, base_rate=10, spike_height=40, 
                                      period=7, spike_width=2, noise_std=4, seed=8)
    result = classify(data)
    results.append(TestResult(
        "RECURRING_with_noise",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING
    ))
    
    # Test 9: 10-day cycle
    data = generate_recurring_stable_baseline(n_days=90, base_rate=8, spike_height=35, 
                                              period=10, seed=9)
    result = classify(data)
    results.append(TestResult(
        "RECURRING_10day_cycle",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"period={result.period_days}"
    ))
    
    # =========================================================================
    # CRITICAL PATTERN TESTS
    # =========================================================================
    
    # Test 10: Recent critical spike
    data = generate_critical_pattern(n_days=90, base_rate=8, spike_height=55, 
                                     spike_start=3, seed=10)
    result = classify(data)
    results.append(TestResult(
        "CRITICAL_recent_spike",
        State.CRITICAL,
        result.state,
        result.state == State.CRITICAL
    ))
    
    # Test 11: Critical spike after stable period
    data = generate_critical_pattern(n_days=90, base_rate=10, spike_height=60, 
                                     spike_start=5, spike_duration=2, seed=11)
    result = classify(data)
    results.append(TestResult(
        "CRITICAL_after_stable",
        State.CRITICAL,
        result.state,
        result.state == State.CRITICAL
    ))
    
    # =========================================================================
    # IMPROVING PATTERN TESTS
    # =========================================================================
    
    # Test 12: Clear improving trend
    data = generate_improving_pattern(n_days=90, start_rate=40, end_rate=10, seed=12)
    result = classify(data)
    results.append(TestResult(
        "IMPROVING_clear_trend",
        State.IMPROVING,
        result.state,
        result.state == State.IMPROVING
    ))
    
    # =========================================================================
    # EMERGING PATTERN TESTS
    # =========================================================================
    
    # Test 13: Clear emerging issue
    data = generate_emerging_pattern(n_days=90, quiet_rate=2, active_rate=30, 
                                     emergence_day=60, seed=13)
    result = classify(data)
    results.append(TestResult(
        "EMERGING_clear_pattern",
        State.EMERGING,
        result.state,
        result.state == State.EMERGING
    ))
    
    # =========================================================================
    # RESOLVED PATTERN TESTS
    # =========================================================================
    
    # Test 14: Clear resolved pattern
    data = generate_resolved_pattern(n_days=90, base_rate=5, problem_rate=35, 
                                     problem_start=25, problem_end=55, seed=14)
    result = classify(data)
    results.append(TestResult(
        "RESOLVED_clear_pattern",
        State.RESOLVED,
        result.state,
        result.state == State.RESOLVED
    ))
    
    # =========================================================================
    # EDGE CASES
    # =========================================================================
    
    # Test 15: Very short data (should be STABLE with low confidence)
    data = generate_stable_pattern(n_days=10, base_rate=10, seed=15)
    result = classify(data)
    results.append(TestResult(
        "EDGE_short_data",
        State.STABLE,
        result.state,
        result.state == State.STABLE,
        f"confidence={result.confidence}"
    ))
    
    # Test 16: All zeros
    data = np.zeros(90)
    result = classify(data)
    results.append(TestResult(
        "EDGE_all_zeros",
        State.STABLE,
        result.state,
        result.state == State.STABLE
    ))
    
    # Test 17: Single spike in middle (should be STABLE, not CRITICAL)
    data = generate_stable_pattern(n_days=90, base_rate=10, noise_std=2, seed=17)
    data[45] = 50  # Single spike in middle
    result = classify(data)
    results.append(TestResult(
        "EDGE_single_spike_middle",
        State.STABLE,
        result.state,
        result.state == State.STABLE,
        "Single isolated spike should not trigger CRITICAL or RECURRING"
    ))
    
    # Test 18: Recurring that ends with a spike (should still be RECURRING, maybe CRITICAL)
    data = generate_recurring_stable_baseline(n_days=90, base_rate=10, spike_height=45, 
                                              period=7, seed=18)
    data[-2] = 55  # Ensure recent spike
    result = classify(data)
    # This could be CRITICAL or RECURRING - both are acceptable
    passed = result.state in [State.CRITICAL, State.RECURRING]
    results.append(TestResult(
        "EDGE_recurring_with_recent_spike",
        State.RECURRING,  # Primary expectation
        result.state,
        passed,
        f"CRITICAL also acceptable; got {result.state.value}, is_recurring={result.is_recurring}"
    ))
    
    # Test 19: Worsening that's also periodic (should be WORSENING as primary)
    np.random.seed(19)
    n = 90
    baseline = np.linspace(5, 30, n)  # Rising baseline
    spikes = np.zeros(n)
    for i in range(0, n, 7):
        if i < n:
            spikes[i] = 20  # Periodic spikes
    data = baseline + spikes + np.random.normal(0, 2, n)
    data = np.maximum(0, data)
    result = classify(data)
    results.append(TestResult(
        "EDGE_worsening_and_periodic",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING,
        f"Rising baseline should be WORSENING even with periodic spikes"
    ))
    
    # Test 20: Spike count accuracy
    data = generate_recurring_stable_baseline(n_days=90, base_rate=10, spike_height=45, 
                                              period=14, noise_std=2, seed=20)
    result = classify(data)
    expected_spikes = 90 // 14 + 1  # Approximately 7 spikes
    spike_count_close = abs(result.spike_count - expected_spikes) <= 2
    results.append(TestResult(
        "ACCURACY_spike_count",
        State.RECURRING,
        result.state,
        spike_count_close,
        f"Expected ~{expected_spikes} spikes, got {result.spike_count}"
    ))
    
    # Test 21: Period detection accuracy
    data = generate_recurring_stable_baseline(n_days=120, base_rate=8, spike_height=40, 
                                              period=21, seed=21)
    result = classify(data)
    if result.period_days:
        period_close = abs(result.period_days - 21) < 3
    else:
        period_close = False
    results.append(TestResult(
        "ACCURACY_period_detection",
        State.RECURRING,
        result.state,
        period_close,
        f"Expected period ~21, got {result.period_days}"
    ))
    
    return results


def run_tier_tests() -> List[TestResult]:
    """
    Test classification across different business tiers.
    
    Tiers differ in data volume and noise levels.
    """
    results = []
    
    # NANO tier: very sparse, weekly aggregated
    # Simulate weekly aggregated data (13 weeks)
    np.random.seed(100)
    weekly_data = np.array([5, 3, 8, 4, 6, 25, 5, 4, 28, 5, 6, 5, 30])  # 3 spikes
    result = classify(weekly_data, tier="NANO")
    results.append(TestResult(
        "TIER_NANO_recurring_weekly",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"Sparse weekly data with clear spikes"
    ))
    
    # MICRO tier: 30 days, moderate volume
    data = generate_recurring_stable_baseline(n_days=30, base_rate=12, spike_height=40, 
                                              period=7, seed=101)
    result = classify(data, tier="MICRO")
    results.append(TestResult(
        "TIER_MICRO_recurring",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING
    ))
    
    # SMALL tier: 60 days
    data = generate_worsening_pattern(n_days=60, start_rate=10, end_rate=30, seed=102)
    result = classify(data, tier="SMALL")
    results.append(TestResult(
        "TIER_SMALL_worsening",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING
    ))
    
    # MEDIUM tier: 90 days
    data = generate_recurring_pattern(n_days=90, period=7, seed=103)
    result = classify(data, tier="MEDIUM")
    results.append(TestResult(
        "TIER_MEDIUM_recurring",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING
    ))
    
    # LARGE tier: 90 days, high volume (lower relative noise)
    data = generate_worsening_with_spikes(n_days=90, start_rate=10, end_rate=35, 
                                          spike_amplitude=10, seed=104)
    result = classify(data, tier="LARGE")
    results.append(TestResult(
        "TIER_LARGE_worsening",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING
    ))
    
    # ENTERPRISE tier: 180 days
    data = generate_recurring_stable_baseline(n_days=180, base_rate=10, spike_height=35, 
                                              period=7, seed=105)
    result = classify(data, tier="ENTERPRISE")
    results.append(TestResult(
        "TIER_ENTERPRISE_recurring",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"period={result.period_days}"
    ))
    
    return results


def run_stress_tests() -> List[TestResult]:
    """
    Stress tests with challenging edge cases.
    """
    results = []
    
    # Test: Gradually increasing with decreasing variance
    np.random.seed(200)
    n = 90
    baseline = np.linspace(10, 40, n)
    noise_scale = np.linspace(5, 1, n)  # Decreasing noise
    data = baseline + np.random.normal(0, 1, n) * noise_scale
    result = classify(data)
    results.append(TestResult(
        "STRESS_increasing_with_decreasing_variance",
        State.WORSENING,
        result.state,
        result.state == State.WORSENING
    ))
    
    # Test: Two different recurring periods (should detect dominant one)
    np.random.seed(201)
    n = 120
    data = np.full(n, 8.0) + np.random.normal(0, 2, n)
    for i in range(0, n, 7):
        data[i] += 30  # Weekly spikes (stronger)
    for i in range(3, n, 21):
        data[i] += 15  # 3-weekly spikes (weaker)
    result = classify(data)
    results.append(TestResult(
        "STRESS_multiple_periods",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"period={result.period_days} (expected ~7)"
    ))
    
    # Test: Very noisy stable (should still be STABLE)
    data = generate_stable_pattern(n_days=90, base_rate=20, noise_std=8, seed=202)
    result = classify(data)
    results.append(TestResult(
        "STRESS_noisy_stable",
        State.STABLE,
        result.state,
        result.state == State.STABLE,
        f"High noise but no pattern"
    ))
    
    # Test: Step change (sudden jump should be EMERGING, not WORSENING)
    np.random.seed(203)
    n = 90
    data = np.concatenate([
        np.random.normal(5, 2, 60),  # Low period
        np.random.normal(30, 3, 30)  # High period (sudden jump)
    ])
    data = np.maximum(0, data)
    result = classify(data)
    results.append(TestResult(
        "STRESS_step_change",
        State.EMERGING,
        result.state,
        result.state == State.EMERGING,
        "Sudden step change should be EMERGING"
    ))
    
    # Test: Declining then stable (should be RESOLVED or IMPROVING)
    np.random.seed(204)
    n = 90
    data = np.concatenate([
        np.linspace(40, 10, 60),  # Declining
        np.random.normal(10, 2, 30)  # Stable at low level
    ])
    data = np.maximum(0, data)
    result = classify(data)
    acceptable = result.state in [State.IMPROVING, State.RESOLVED]
    results.append(TestResult(
        "STRESS_decline_then_stable",
        State.IMPROVING,
        result.state,
        acceptable,
        "Should be IMPROVING or RESOLVED"
    ))
    
    # Test: Seasonal pattern (28-day cycle)
    data = generate_recurring_stable_baseline(n_days=120, base_rate=10, spike_height=40, 
                                              period=28, seed=205)
    result = classify(data)
    results.append(TestResult(
        "STRESS_monthly_cycle",
        State.RECURRING,
        result.state,
        result.state == State.RECURRING,
        f"period={result.period_days} (expected ~28)"
    ))
    
    return results


def main():
    """
    Run all tests and report results.
    """
    print("=" * 70)
    print("REVULOG CLASSIFICATION ENGINE - TEST SUITE")
    print("=" * 70)
    print()
    
    all_results = []
    
    # Core tests
    print("Running CORE tests...")
    results = run_tests()
    all_results.extend(results)
    for r in results:
        print(f"  {r}")
    print()
    
    # Tier tests
    print("Running TIER tests...")
    results = run_tier_tests()
    all_results.extend(results)
    for r in results:
        print(f"  {r}")
    print()
    
    # Stress tests
    print("Running STRESS tests...")
    results = run_stress_tests()
    all_results.extend(results)
    for r in results:
        print(f"  {r}")
    print()
    
    # Summary
    passed = sum(1 for r in all_results if r.passed)
    total = len(all_results)
    
    print("=" * 70)
    print(f"RESULTS: {passed}/{total} tests passed ({100*passed/total:.1f}%)")
    print("=" * 70)
    
    if passed < total:
        print("\nFAILED TESTS:")
        for r in all_results:
            if not r.passed:
                print(f"  {r}")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
