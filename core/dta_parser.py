"""Pure-Python PAC PCI-2 AEwin (.DTA) binary parser and dataset I/O."""

from __future__ import annotations

import io
import os
import struct
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Default 50 x 100 x 50 mm coal-rock specimen geometry (Y is the 100 mm axis)
DEFAULT_BOUNDS = np.array([[0.0, 50.0], [0.0, 100.0], [0.0, 50.0]], dtype=np.float64)

DEFAULT_SENSOR_IDS = ["AE1", "AE2", "AE3", "AE4", "AE5", "AE6"]

DEFAULT_SENSORS = np.array(
    [
        [0.0, 75.0, 40.0],   # AE1 on x=0 face
        [0.0, 25.0, 10.0],   # AE2 on x=0 face
        [10.0, 75.0, 0.0],   # AE3 on z=0 face
        [40.0, 25.0, 0.0],   # AE4 on z=0 face
        [50.0, 75.0, 10.0],  # AE5 on x=50 face
        [50.0, 25.0, 40.0],  # AE6 on x=50 face
    ],
    dtype=np.float64,
)

# Outward unit normal vectors for each sensor's mounting face
DEFAULT_SENSOR_NORMALS = np.array(
    [
        [-1.0, 0.0, 0.0],  # AE1 (x=0)
        [-1.0, 0.0, 0.0],  # AE2 (x=0)
        [0.0, 0.0, -1.0],  # AE3 (z=0)
        [0.0, 0.0, -1.0],  # AE4 (z=0)
        [1.0, 0.0, 0.0],   # AE5 (x=50)
        [1.0, 0.0, 0.0],   # AE6 (x=50)
    ],
    dtype=np.float64,
)

# 4 copper electrodes (10 mm x 10 mm) for optional 3D display only
DEFAULT_ELECTRODE_IDS = ["电极片1", "电极片2", "电极片3", "电极片4"]
DEFAULT_ELECTRODES = np.array(
    [
        [0.0, 40.0, 40.0],
        [50.0, 60.0, 40.0],
        [0.0, 60.0, 10.0],
        [50.0, 40.0, 10.0],
    ],
    dtype=np.float64,
)


def infer_sensor_normals(sensors: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Infer outward unit normal vector for each sensor based on nearest specimen face."""
    normals = np.zeros_like(sensors, dtype=np.float64)
    for i, pt in enumerate(sensors):
        dists = [
            (abs(pt[0] - bounds[0, 0]), np.array([-1.0, 0.0, 0.0])),
            (abs(pt[0] - bounds[0, 1]), np.array([1.0, 0.0, 0.0])),
            (abs(pt[1] - bounds[1, 0]), np.array([0.0, -1.0, 0.0])),
            (abs(pt[1] - bounds[1, 1]), np.array([0.0, 1.0, 0.0])),
            (abs(pt[2] - bounds[2, 0]), np.array([0.0, 0.0, -1.0])),
            (abs(pt[2] - bounds[2, 1]), np.array([0.0, 0.0, 1.0])),
        ]
        dists.sort(key=lambda item: item[0])
        normals[i] = dists[0][1]
    return normals


def _extract_fs_from_rec42(payload: bytes) -> float:
    """Extract sampling rate (Hz) from PAC PCI-2 Record 42 hardware setup payload."""
    fs = 1_000_000.0
    if len(payload) < 6:
        return fs
    q = 3
    while q + 3 <= len(payload):
        sl = struct.unpack_from("<H", payload, q)[0]
        if sl < 1 or q + 2 + sl > len(payload):
            break
        sid = payload[q + 2]
        body = payload[q + 3 : q + 2 + sl]
        if sid == 19 and len(body) >= 7:
            ch = body[2]
            rate = struct.unpack_from("<I", body, 3)[0]
            if 1 <= ch <= 6 and 100_000 <= rate <= 40_000_000:
                fs = float(rate)
                break
        q += 2 + sl
    return fs


def parse_dta_waveforms(
    file_path_or_bytes: Union[str, os.PathLike, bytes, BinaryIO],
    max_waveforms: Optional[int] = None,
    time_range: Optional[Tuple[float, float]] = None,
    channels: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
) -> Dict[str, Any]:
    """Stream-parse PAC PCI-2 AEwin .DTA binary file and extract waveform records.

    Returns a dictionary containing:
      - fs: sampling rate in Hz (typically 1e6)
      - pretrigger: pre-trigger sample count (256)
      - records: list of (t_trig_sec, ch, wf_int16)
      - total_records_scanned: int
    """
    close_after = False
    if isinstance(file_path_or_bytes, (str, os.PathLike)):
        fh: BinaryIO = open(file_path_or_bytes, "rb")
        close_after = True
    elif isinstance(file_path_or_bytes, (bytes, bytearray)):
        fh = io.BytesIO(file_path_or_bytes)
        close_after = True
    else:
        fh = file_path_or_bytes
        fh.seek(0)

    ch_set = set(channels)
    fs = 1_000_000.0
    pretrigger = 256
    records: List[Tuple[float, int, np.ndarray]] = []
    scanned = 0

    try:
        while True:
            hdr = fh.read(2)
            if len(hdr) < 2:
                break
            rec_len = struct.unpack("<H", hdr)[0]
            if rec_len < 1:
                break
            raw = fh.read(rec_len)
            if len(raw) < rec_len:
                break
            scanned += 1
            rid = raw[0]
            if rid == 42:
                fs = _extract_fs_from_rec42(raw[1:])
            elif rid == 173 and rec_len >= 12 and raw[1] == 1:
                ch = raw[8]
                if ch not in ch_set:
                    continue
                t_lo, t_hi = struct.unpack_from("<IH", raw, 2)
                t_trig = (t_lo + (t_hi << 32)) * 0.25e-6
                if time_range is not None:
                    if t_trig < time_range[0]:
                        continue
                    if t_trig > time_range[1]:
                        break
                sample_bytes = raw[10:]
                n_samples = len(sample_bytes) // 2
                if n_samples < 64:
                    continue
                wf = np.frombuffer(sample_bytes[: n_samples * 2], dtype="<i2").copy()
                records.append((t_trig, ch, wf))
                if max_waveforms is not None and len(records) >= max_waveforms:
                    break
    finally:
        if close_after:
            fh.close()

    return {
        "fs": fs,
        "pretrigger": pretrigger,
        "records": records,
        "total_records_scanned": scanned,
    }


def group_coincident_events(
    wf_records: List[Tuple[float, int, np.ndarray]],
    fs: float = 1_000_000.0,
    pretrigger: int = 256,
    window_us: float = 80.0,
    min_channels: int = 4,
    min_peak: float = 0.0,
    max_events: Optional[int] = None,
    source_name: str = "uploaded.DTA",
    target_samples: int = 1024,
) -> Dict[str, Any]:
    """Group single-channel waveform hits into multi-channel coincident AE events."""
    if not wf_records:
        return _empty_dataset(fs=fs, pretrigger=pretrigger, target_samples=target_samples)

    sorted_recs = sorted(wf_records, key=lambda item: item[0])
    win_sec = window_us * 1e-6

    ev_wfs: List[np.ndarray] = []
    ev_trigs: List[np.ndarray] = []
    ev_masks: List[np.ndarray] = []
    ev_times: List[float] = []
    ev_peaks: List[np.ndarray] = []
    ev_sources: List[str] = []

    i = 0
    n_recs = len(sorted_recs)
    while i < n_recs:
        t0 = sorted_recs[i][0]
        chs: Dict[int, Tuple[float, np.ndarray]] = {
            sorted_recs[i][1]: (t0, sorted_recs[i][2])
        }
        j = i + 1
        while j < n_recs and (sorted_recs[j][0] - t0) <= win_sec:
            ch = sorted_recs[j][1]
            if ch not in chs:
                chs[ch] = (sorted_recs[j][0], sorted_recs[j][2])
            j += 1

        if len(chs) >= min_channels:
            wf_mat = np.zeros((6, target_samples), dtype=np.int16)
            trig_vec = np.full(6, np.nan, dtype=np.float64)
            mask_vec = np.zeros(6, dtype=bool)
            peak_vec = np.zeros(6, dtype=np.float64)

            valid_peaks = []
            for ch, (t_c, arr) in chs.items():
                idx = ch - 1
                if 0 <= idx < 6:
                    n_copy = min(len(arr), target_samples)
                    wf_mat[idx, :n_copy] = arr[:n_copy]
                    trig_vec[idx] = t_c
                    mask_vec[idx] = True
                    pk = float(np.max(np.abs(arr[:n_copy])))
                    peak_vec[idx] = pk
                    valid_peaks.append(pk)

            if valid_peaks and min(valid_peaks) >= min_peak:
                ev_wfs.append(wf_mat)
                ev_trigs.append(trig_vec)
                ev_masks.append(mask_vec)
                ev_times.append(float(np.nanmin(trig_vec)))
                ev_peaks.append(peak_vec)
                ev_sources.append(source_name)
                if max_events is not None and len(ev_wfs) >= max_events:
                    break
        i = j

    if not ev_wfs:
        return _empty_dataset(fs=fs, pretrigger=pretrigger, target_samples=target_samples)

    return {
        "waveforms": np.stack(ev_wfs, axis=0),
        "trigger_times": np.stack(ev_trigs, axis=0),
        "channel_mask": np.stack(ev_masks, axis=0),
        "event_times": np.array(ev_times, dtype=np.float64),
        "peak_amps": np.stack(ev_peaks, axis=0),
        "source_files": np.array(ev_sources, dtype=object),
        "fs": float(fs),
        "pretrigger": int(pretrigger),
        "sensor_coords": DEFAULT_SENSORS.copy(),
        "sensor_normals": DEFAULT_SENSOR_NORMALS.copy(),
        "specimen_bounds": DEFAULT_BOUNDS.copy(),
    }


def _empty_dataset(
    fs: float = 1_000_000.0, pretrigger: int = 256, target_samples: int = 1024
) -> Dict[str, Any]:
    return {
        "waveforms": np.zeros((0, 6, target_samples), dtype=np.int16),
        "trigger_times": np.zeros((0, 6), dtype=np.float64),
        "channel_mask": np.zeros((0, 6), dtype=bool),
        "event_times": np.zeros((0,), dtype=np.float64),
        "peak_amps": np.zeros((0, 6), dtype=np.float64),
        "source_files": np.array([], dtype=object),
        "fs": float(fs),
        "pretrigger": int(pretrigger),
        "sensor_coords": DEFAULT_SENSORS.copy(),
        "sensor_normals": DEFAULT_SENSOR_NORMALS.copy(),
        "specimen_bounds": DEFAULT_BOUNDS.copy(),
    }


def save_sample_npz(path: Union[str, os.PathLike], dataset: Dict[str, Any]) -> None:
    """Save curated AE dataset to a compact compressed .npz archive."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(
        path,
        waveforms=np.asarray(dataset["waveforms"], dtype=np.int16),
        trigger_times=np.asarray(dataset["trigger_times"], dtype=np.float64),
        channel_mask=np.asarray(dataset["channel_mask"], dtype=bool),
        event_times=np.asarray(dataset["event_times"], dtype=np.float64),
        peak_amps=np.asarray(dataset["peak_amps"], dtype=np.float64),
        source_files=np.asarray(dataset["source_files"], dtype=str),
        fs=np.array([float(dataset["fs"])], dtype=np.float64),
        pretrigger=np.array([int(dataset["pretrigger"])], dtype=np.int32),
        sensor_coords=np.asarray(
            dataset.get("sensor_coords", DEFAULT_SENSORS), dtype=np.float64
        ),
        sensor_normals=np.asarray(
            dataset.get("sensor_normals", DEFAULT_SENSOR_NORMALS), dtype=np.float64
        ),
        specimen_bounds=np.asarray(
            dataset.get("specimen_bounds", DEFAULT_BOUNDS), dtype=np.float64
        ),
    )


def load_sample_npz(path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Load curated AE dataset from compressed .npz archive."""
    with np.load(path, allow_pickle=False) as data:
        return {
            "waveforms": data["waveforms"].astype(np.int16),
            "trigger_times": data["trigger_times"].astype(np.float64),
            "channel_mask": data["channel_mask"].astype(bool),
            "event_times": data["event_times"].astype(np.float64),
            "peak_amps": data["peak_amps"].astype(np.float64),
            "source_files": data["source_files"].astype(str),
            "fs": float(data["fs"][0]),
            "pretrigger": int(data["pretrigger"][0]),
            "sensor_coords": data["sensor_coords"].astype(np.float64),
            "sensor_normals": data["sensor_normals"].astype(np.float64),
            "specimen_bounds": data["specimen_bounds"].astype(np.float64),
        }


def load_sensors_excel_or_csv(
    path_or_buffer: Union[str, os.PathLike, BinaryIO],
    bounds: Optional[np.ndarray] = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Load 6 AE sensor coordinates from 传感器坐标.xlsx or CSV file."""
    if bounds is None:
        bounds = DEFAULT_BOUNDS

    name = str(path_or_buffer) if isinstance(path_or_buffer, (str, os.PathLike)) else getattr(path_or_buffer, "name", "")
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path_or_buffer)
    else:
        df = pd.read_csv(path_or_buffer)

    cols = [str(c).strip().lower() for c in df.columns]
    df.columns = cols

    id_col = cols[0]
    x_col = "x" if "x" in cols else cols[1]
    y_col = "y" if "y" in cols else cols[2]
    z_col = "z" if "z" in cols else cols[3]

    ae_rows = df[df[id_col].astype(str).str.upper().str.contains("AE", na=False)].copy()
    if len(ae_rows) < 6:
        ae_rows = df.dropna(subset=[x_col, y_col, z_col]).iloc[:6].copy()
    else:
        ae_rows = ae_rows.iloc[:6].copy()

    ids = ae_rows[id_col].astype(str).str.strip().tolist()
    coords = ae_rows[[x_col, y_col, z_col]].astype(float).to_numpy(dtype=np.float64)

    if {"nx", "ny", "nz"}.issubset(set(cols)):
        normals = ae_rows[["nx", "ny", "nz"]].astype(float).to_numpy(dtype=np.float64)
    else:
        normals = infer_sensor_normals(coords, bounds)

    return ids, coords, normals
