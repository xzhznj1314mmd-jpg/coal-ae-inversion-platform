"""Build a lightweight, high-SNR, fully invertible 6-channel real coal AE sample dataset (.npz)."""

from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.bayesian_loc import bayesian_localize_3d, precompute_grid
from core.dta_parser import (
    DEFAULT_BOUNDS,
    DEFAULT_SENSOR_NORMALS,
    DEFAULT_SENSORS,
    group_coincident_events,
    parse_dta_waveforms,
    save_sample_npz,
)
from core.hypodd_reloc import build_dd_pairs
from core.sigma_mt import invert_sigma_single
from core.signal_processing import process_dataset_picks

SOURCE_DIR = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.environ.get("AE_DTA_DIR", os.path.join(ROOT_DIR, "raw_dta"))
)
OUT_NPZ = os.path.join(ROOT_DIR, "data", "sample_coal_ae.npz")

PRIORITY_FILES = [
    "znj 100 500 02.DTA",
    "znj 100 500 01.DTA",
    "znj 100 500 03.DTA",
    "znj 100 500 04.DTA",
    "znj 100 100 01.DTA",
    "znj 100 100 02.DTA",
    "znj 0.2 1.DTA",
    "znj 0.2 2.DTA",
    "znj 400 400 01.DTA",
]


def build_curated_sample(target_events: int = 90) -> None:
    grid_cache = precompute_grid(DEFAULT_BOUNDS, DEFAULT_SENSORS, dx=2.5)

    kept_wfs = []
    kept_trigs = []
    kept_masks = []
    kept_times = []
    kept_peaks = []
    kept_sources = []
    kept_locs = []
    kept_rms = []
    kept_vps = []
    kept_arrs = []
    kept_kpicks = []

    fs_final = 1_000_000.0
    pretrigger_final = 256

    available = set(os.listdir(SOURCE_DIR)) if os.path.isdir(SOURCE_DIR) else set()
    scan_order = [f for f in PRIORITY_FILES if f in available]
    for f in sorted(available):
        if f.lower().endswith(".dta") and f not in scan_order:
            scan_order.append(f)

    for fname in scan_order:
        if len(kept_wfs) >= target_events:
            break
        fpath = os.path.join(SOURCE_DIR, fname)
        print(f"Scanning {fname} ({os.path.getsize(fpath) / (1024*1024):.1f} MB)...")
        parsed = parse_dta_waveforms(fpath)
        fs_final = parsed["fs"]
        pretrigger_final = parsed["pretrigger"]

        ds = group_coincident_events(
            parsed["records"],
            fs=fs_final,
            pretrigger=pretrigger_final,
            window_us=80.0,
            min_channels=6,
            min_peak=70.0,
            source_name=fname,
        )
        n_cand = ds["waveforms"].shape[0]
        if n_cand == 0:
            print("  -> 0 high-SNR 6-ch candidates")
            continue

        picks = process_dataset_picks(ds, method="aic", use_filter=False)
        added_here = 0

        for i in range(n_cand):
            if len(kept_wfs) >= target_events:
                break
            if float(np.min(picks["snrs"][i])) < 5.5:
                continue

            res_b = bayesian_localize_3d(
                picks["arrival_times_us"][i],
                ds["channel_mask"][i],
                DEFAULT_SENSORS,
                DEFAULT_BOUNDS,
                vp_range=(0.9, 3.0),
                n_vp=22,
                sigma_t=2.0,
                dx=2.5,
                grid_cache=grid_cache,
            )
            if not res_b["valid"]:
                continue
            x, y, z = res_b["x_map"]
            if not (2.0 <= x <= 48.0 and 2.0 <= y <= 98.0 and 2.0 <= z <= 48.0):
                continue
            if res_b["rms_us"] > 2.5:
                continue

            res_mt = invert_sigma_single(
                res_b["x_map"],
                DEFAULT_SENSORS,
                DEFAULT_SENSOR_NORMALS,
                picks["first_amps"][i],
                ds["channel_mask"][i],
            )
            if not res_mt["valid"] or res_mt["cond"] > 1e4:
                continue

            kept_wfs.append(ds["waveforms"][i])
            kept_trigs.append(ds["trigger_times"][i])
            kept_masks.append(ds["channel_mask"][i])
            kept_times.append(ds["event_times"][i])
            kept_peaks.append(ds["peak_amps"][i])
            kept_sources.append(fname)
            kept_locs.append(res_b["x_map"])
            kept_rms.append(res_b["rms_us"])
            kept_vps.append(res_b["vp_map"])
            kept_arrs.append(picks["arrival_times_us"][i])
            kept_kpicks.append(picks["k_picks"][i])
            added_here += 1

        print(f"  -> candidates={n_cand}, kept={added_here}, total_kept={len(kept_wfs)}")

    if len(kept_wfs) == 0:
        raise RuntimeError("No valid interior 6-channel events found!")

    curated = {
        "waveforms": np.stack(kept_wfs, axis=0),
        "trigger_times": np.stack(kept_trigs, axis=0),
        "channel_mask": np.stack(kept_masks, axis=0),
        "event_times": np.array(kept_times, dtype=np.float64),
        "peak_amps": np.stack(kept_peaks, axis=0),
        "source_files": np.array(kept_sources, dtype=str),
        "fs": fs_final,
        "pretrigger": pretrigger_final,
        "sensor_coords": DEFAULT_SENSORS.copy(),
        "sensor_normals": DEFAULT_SENSOR_NORMALS.copy(),
        "specimen_bounds": DEFAULT_BOUNDS.copy(),
    }

    save_sample_npz(OUT_NPZ, curated)
    size_kb = os.path.getsize(OUT_NPZ) / 1024.0
    pair_info = build_dd_pairs(
        np.stack(kept_locs, axis=0),
        np.stack(kept_arrs, axis=0),
        curated["channel_mask"],
        waveforms=curated["waveforms"],
        k_picks=np.stack(kept_kpicks, axis=0),
        fs=fs_final,
        max_sep=30.0,
        min_links=4,
        use_wcc=True,
        cc_min=0.60,
    )

    print("\n=== Curated Sample Dataset Summary ===")
    print(f"Saved: {OUT_NPZ} ({size_kb:.1f} KB = {size_kb/1024:.2f} MB)")
    print(f"Total 6-ch events: {len(kept_wfs)}")
    print(f"Source breakdown: {dict(Counter(kept_sources))}")
    print(f"RMS (us): median={np.median(kept_rms):.2f}, max={np.max(kept_rms):.2f}")
    print(f"Vp (km/s): median={np.median(kept_vps):.2f}, range=[{np.min(kept_vps):.2f}, {np.max(kept_vps):.2f}]")
    print(f"HypoDD pairs (<=30mm): {pair_info['n_pairs']} pairs, cat_obs={pair_info['n_cat_obs']}, cc_obs={pair_info['n_cc_obs']}")


if __name__ == "__main__":
    build_curated_sample(target_events=90)
