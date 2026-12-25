"""Waveform preprocessing, P-wave onset picking, first-motion extraction, and WCC."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import butter, correlate, sosfilt


def detrend_waveform(wf: np.ndarray, pre_n: int = 100) -> np.ndarray:
    """Remove baseline DC offset using the pre-trigger noise segment."""
    arr = np.asarray(wf, dtype=np.float64)
    n_base = max(10, min(pre_n, len(arr) // 4))
    return arr - np.mean(arr[:n_base])


def bandpass_filter(
    wf: np.ndarray,
    fs: float = 1_000_000.0,
    f_low: float = 20_000.0,
    f_high: float = 350_000.0,
    order: int = 4,
) -> np.ndarray:
    """Apply causal Butterworth bandpass filter so pre-onset energy is not smeared backwards."""
    nyq = 0.5 * fs
    lo = max(1e-4, min(f_low / nyq, 0.95))
    hi = max(lo + 1e-3, min(f_high / nyq, 0.99))
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, np.asarray(wf, dtype=np.float64))


def pick_aic(
    wf: np.ndarray,
    search_start: int = 170,
    search_end: int = 340,
) -> int:
    """Vectorized O(N) Maeda (1985) AIC picker for P-wave onset detection."""
    w = detrend_waveform(wf)
    n_total = len(w)
    s0 = max(0, min(search_start, n_total - 40))
    s1 = max(s0 + 40, min(search_end, n_total))
    seg = w[s0:s1]
    n = len(seg)
    if n < 20:
        return s0

    # Cumulative sums for O(N) variance computation
    csum = np.cumsum(seg)
    csum2 = np.cumsum(seg * seg)

    ks = np.arange(10, n - 10)
    mean1 = csum[ks - 1] / ks
    var1 = csum2[ks - 1] / ks - mean1 * mean1

    n2 = n - ks
    sum2 = csum[-1] - csum[ks - 1]
    sum2_sq = csum2[-1] - csum2[ks - 1]
    mean2 = sum2 / n2
    var2 = sum2_sq / n2 - mean2 * mean2

    var1 = np.maximum(var1, 1e-12)
    var2 = np.maximum(var2, 1e-12)
    aic = ks * np.log(var1) + (n - ks - 1) * np.log(var2)
    best_k = int(ks[int(np.argmin(aic))])
    return s0 + best_k


def pick_stalta(
    wf: np.ndarray,
    sta: int = 10,
    lta: int = 80,
    threshold: float = 3.5,
    search_start: int = 150,
    search_end: int = 350,
) -> int:
    """Vectorized STA/LTA P-wave onset picker with AIC fallback."""
    w = detrend_waveform(wf)
    e = w * w
    n = len(e)
    if n <= lta + sta + 10:
        return pick_aic(w, search_start, search_end)

    cs = np.concatenate([[0.0], np.cumsum(e)])
    idx = np.arange(lta, n - sta)
    lta_val = (cs[idx] - cs[idx - lta]) / lta
    sta_val = (cs[idx + sta] - cs[idx]) / sta
    ratio = sta_val / (lta_val + 1e-12)

    s0 = max(0, search_start - lta)
    s1 = max(s0 + 1, min(search_end - lta, len(ratio)))
    sub = ratio[s0:s1]
    hits = np.where(sub >= threshold)[0]
    if len(hits) > 0:
        return int(lta + s0 + hits[0])
    return pick_aic(w, max(search_start, 170), min(search_end, 340))


def extract_first_motion(
    wf: np.ndarray,
    k_pick: int,
    fs: float = 1_000_000.0,
    half_period_us: float = 14.0,
) -> Dict[str, Any]:
    """Extract P-wave first-motion polarity (+1/-1) and signed first-peak amplitude."""
    w = detrend_waveform(wf)
    n = len(w)
    k0 = max(10, min(int(k_pick), n - 4))
    noise_end = max(40, min(k0 - 20, 150))
    noise_std = float(np.std(w[:noise_end])) + 1e-6
    peak_amp = float(np.max(np.abs(w)))
    snr = peak_amp / noise_std

    win_len = max(6, int(round(half_period_us * fs * 1e-6)))
    k1 = min(n, k0 + win_len)
    seg = w[k0:k1]
    if len(seg) < 3:
        return {
            "k_pick": k0,
            "polarity": 0,
            "first_amp": 0.0,
            "first_peak_idx": k0,
            "peak_amp": peak_amp,
            "noise_std": noise_std,
            "snr": snr,
        }

    abs_seg = np.abs(seg)
    win_max = float(np.max(abs_seg))
    amp_thresh = max(3.5 * noise_std, 0.12 * win_max)

    # Locate the first prominent local extremum after onset
    first_idx = None
    for m in range(1, len(seg) - 1):
        val = abs_seg[m]
        if val >= amp_thresh and val >= abs_seg[m - 1] and val >= abs_seg[m + 1]:
            first_idx = m
            break

    if first_idx is None:
        first_idx = int(np.argmax(abs_seg))

    first_amp = float(seg[first_idx])
    polarity = 1 if first_amp > 0 else (-1 if first_amp < 0 else 0)
    return {
        "k_pick": k0,
        "polarity": polarity,
        "first_amp": first_amp,
        "first_peak_idx": k0 + first_idx,
        "peak_amp": peak_amp,
        "noise_std": noise_std,
        "snr": snr,
    }


def process_dataset_picks(
    dataset: Dict[str, Any],
    method: str = "aic",
    use_filter: bool = False,
    f_low: float = 20_000.0,
    f_high: float = 350_000.0,
) -> Dict[str, np.ndarray]:
    """Run onset picking and first-motion extraction on every event and channel."""
    wfs = dataset["waveforms"]
    trigs = dataset["trigger_times"]
    mask = dataset["channel_mask"]
    fs = float(dataset["fs"])
    pretrigger = int(dataset["pretrigger"])

    n_ev, n_ch, _ = wfs.shape
    k_picks = np.full((n_ev, n_ch), pretrigger, dtype=np.int32)
    first_peak_idxs = np.full((n_ev, n_ch), pretrigger, dtype=np.int32)
    arrival_times_us = np.full((n_ev, n_ch), np.nan, dtype=np.float64)
    polarities = np.zeros((n_ev, n_ch), dtype=np.int8)
    first_amps = np.zeros((n_ev, n_ch), dtype=np.float64)
    snrs = np.zeros((n_ev, n_ch), dtype=np.float64)

    for i in range(n_ev):
        abs_t = np.full(n_ch, np.nan, dtype=np.float64)
        for c in range(n_ch):
            if not mask[i, c]:
                continue
            w = detrend_waveform(wfs[i, c])
            if use_filter:
                w = bandpass_filter(w, fs=fs, f_low=f_low, f_high=f_high)
            if method.lower() == "stalta":
                kp = pick_stalta(w)
            else:
                kp = pick_aic(w)
            fm = extract_first_motion(w, kp, fs=fs)
            k_picks[i, c] = fm["k_pick"]
            first_peak_idxs[i, c] = fm["first_peak_idx"]
            polarities[i, c] = fm["polarity"]
            first_amps[i, c] = fm["first_amp"]
            snrs[i, c] = fm["snr"]
            abs_t[c] = trigs[i, c] + (kp - pretrigger) / fs

        valid = np.isfinite(abs_t)
        if np.any(valid):
            t_min = np.nanmin(abs_t)
            arrival_times_us[i, valid] = (abs_t[valid] - t_min) * 1e6

    return {
        "k_picks": k_picks,
        "first_peak_idxs": first_peak_idxs,
        "arrival_times_us": arrival_times_us,
        "polarities": polarities,
        "first_amps": first_amps,
        "snrs": snrs,
    }


def compute_wcc_dt(
    wf1: np.ndarray,
    k1: int,
    wf2: np.ndarray,
    k2: int,
    fs: float = 1_000_000.0,
    win_pre: int = 16,
    win_post: int = 64,
    max_lag: int = 18,
) -> Tuple[float, float]:
    """Compute sub-sample P-wave cross-correlation lag (us) and peak CC between two waveforms.

    Positive lag_us means wf1's P-wave is delayed relative to wf2's P-wave
    around their respective pick indices (k1, k2).
    """
    w1 = detrend_waveform(wf1)
    w2 = detrend_waveform(wf2)
    n1, n2 = len(w1), len(w2)

    a1, b1 = max(0, int(k1) - win_pre), min(n1, int(k1) + win_post)
    a2, b2 = max(0, int(k2) - win_pre), min(n2, int(k2) + win_post)
    seg_len = min(b1 - a1, b2 - a2)
    if seg_len < 16:
        return 0.0, 0.0

    s1 = w1[a1 : a1 + seg_len]
    s2 = w2[a2 : a2 + seg_len]
    s1 = s1 - np.mean(s1)
    s2 = s2 - np.mean(s2)
    denom = float(np.linalg.norm(s1) * np.linalg.norm(s2))
    if denom < 1e-12:
        return 0.0, 0.0

    cc = correlate(s1, s2, mode="full") / denom
    center = seg_len - 1
    lo = max(0, center - max_lag)
    hi = min(len(cc), center + max_lag + 1)
    sub = cc[lo:hi]
    idx = int(np.argmax(sub))
    peak_cc = float(sub[idx])
    lag_samples = float(lo + idx - center)

    # Parabolic sub-sample interpolation
    if 0 < idx < len(sub) - 1:
        y_l, y_c, y_r = sub[idx - 1], sub[idx], sub[idx + 1]
        d = 2.0 * (y_l - 2.0 * y_c + y_r)
        if abs(d) > 1e-12:
            lag_samples += float((y_l - y_r) / d)

    lag_us = lag_samples * (1e6 / fs)
    return lag_us, peak_cc
