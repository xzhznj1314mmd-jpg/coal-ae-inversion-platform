"""煤岩声发射/微震多方法定位与震源反演综合平台 (Streamlit + Plotly)."""

from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.bayesian_loc import bayesian_localize_batch, run_averbuch_2025_2d_demo
from core.dta_parser import (
    DEFAULT_SENSOR_IDS,
    DEFAULT_SENSOR_NORMALS,
    DEFAULT_SENSORS,
    group_coincident_events,
    load_sample_npz,
    load_sensors_excel_or_csv,
    parse_dta_waveforms,
)
from core.focal_polarity import (
    compute_takeoff_azimuth,
    generate_synthetic_16sta_benchmark,
    invert_focal_mechanism_hash,
)
from core.hypodd_reloc import hypodd_relocate
from core.nonlinloc_octree import nonlinloc_octree_batch
from core.plotting import (
    FONT_STACK,
    plot_6ch_waveforms,
    plot_bayesian_slices,
    plot_beachball_dc,
    plot_beachball_mt,
    plot_hudson_diagram,
    plot_specimen_3d,
    plot_surface_picker_2d,
)
from core.sigma_mt import invert_sigma_batch
from core.signal_processing import process_dataset_picks
from core.specimen_geometry import (
    check_array_geometry,
    check_channel_residuals,
    check_surface_snapping,
    compute_normals_for_sensors,
    default_sensors_for_geom,
    geom_bounds_array,
    geom_center,
    get_face_uv_meta,
    get_faces_for_geom,
    make_cuboid_geom,
    make_cylinder_geom,
    make_sphere_geom,
    surface_uv_to_xyz_normal,
    verify_known_source,
    xyz_to_face_uv,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_NPZ_PATH = os.path.join(ROOT_DIR, "data", "sample_coal_ae.npz")

st.set_page_config(
    page_title="煤岩声发射多方法定位与震源反演综合平台",
    page_icon="🪨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """<style>
/* Global academic typography: English/digits in Times New Roman, Chinese in SimHei (黑体) */
/* NOTE: Never use * selector so Streamlit Material icons stay intact */
html, body, .stApp, .stMarkdown, .stMarkdown p, .stCaption,
.stRadio label, .stCheckbox label, .stSelectbox label, .stSlider label,
.stNumberInput label, .stTextInput label, .stFileUploader label,
.stTabs [data-baseweb="tab"], .hero-banner, .kpi-card, .card-title, .card-sub,
.sidebar-sec, .sidebar-status, .sidebar-geom, table, th, td, button {
    font-family: "Times New Roman", "SimHei", "Heiti SC", sans-serif;
}
.stApp {
    background-color: #f4f7f9;
}
.block-container {
    padding-top: 1.15rem;
    padding-bottom: 2.0rem;
    max-width: 1480px;
}
/* Clean Sidebar */
section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #dbe4ec;
    border-top: 3px solid #147d78;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.1rem;
    padding-left: 1.05rem;
    padding-right: 1.05rem;
}
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 4px;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 6px 10px;
    border-radius: 8px;
    transition: background-color 0.15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background-color: #eef6f6;
    font-weight: 600;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #cbd5e1;
    border-radius: 10px;
    background-color: #fafcfd;
}
.sidebar-sec {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #0f172a;
    font-size: 1.0rem;
    font-weight: 700;
    margin: 4px 0 10px 0;
}
.sidebar-status {
    display: flex;
    align-items: flex-start;
    gap: 9px;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 10px;
    padding: 10px 12px;
    margin: 8px 0 4px 0;
    color: #166534;
    font-size: 0.83rem;
    line-height: 1.45;
}
.sidebar-status svg {
    flex-shrink: 0;
    margin-top: 2px;
}
.sidebar-geom {
    background: #f8fafc;
    border: 1px solid #dbe4ec;
    border-left: 3px solid #147d78;
    border-radius: 8px;
    padding: 9px 11px;
    margin: 6px 0 4px 0;
    color: #334155;
    font-size: 0.82rem;
    line-height: 1.45;
}
.sidebar-divider {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
}
/* Hero header banner */
.hero-banner {
    background: linear-gradient(120deg, #122c3e 0%, #1a4b63 58%, #15606d 100%);
    border-radius: 12px;
    padding: 16px 24px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    box-shadow: 0 4px 14px rgba(18, 44, 62, 0.14);
}
.hero-title {
    color: #ffffff;
    font-size: 1.46rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    line-height: 1.28;
    margin: 0 0 4px 0;
}
.hero-sub {
    color: rgba(255, 255, 255, 0.84);
    font-size: 0.84rem;
    line-height: 1.4;
    margin: 0;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #e6fffa;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 5px 14px;
    border-radius: 999px;
    white-space: nowrap;
}
/* 6-Tab Pill Navigation */
.stTabs [data-baseweb="tab-list"] {
    background-color: #e7eef4;
    border: 1px solid #d7e2ec;
    border-radius: 999px;
    padding: 4px 6px;
    gap: 4px;
    flex-wrap: wrap;
    margin-bottom: 12px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 6px 14px;
    height: auto;
    background-color: transparent;
    color: #334155;
    font-size: 0.88rem;
    font-weight: 500;
    border: none;
    transition: background-color 0.15s ease, color 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(20, 125, 120, 0.10);
    color: #0f172a;
}
.stTabs [aria-selected="true"] {
    background-color: #147d78 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 6px rgba(20, 125, 120, 0.28);
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}
/* KPI Metric Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 4px 0 14px 0;
}
@media (max-width: 960px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #dbe4ec;
    border-left: 4px solid #147d78;
    border-radius: 10px;
    padding: 11px 15px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
.kpi-label {
    color: #64748b;
    font-size: 0.78rem;
    font-weight: 500;
    margin-bottom: 4px;
}
.kpi-value {
    color: #0f172a;
    font-size: 1.24rem;
    font-weight: 700;
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-sub {
    color: #64748b;
    font-size: 0.74rem;
    margin-top: 3px;
}
.kpi-sub.good {
    color: #0f766e;
    font-weight: 600;
}
/* Bordered White Content Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border: 1px solid #dbe4ec !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.card-title {
    color: #0f172a;
    font-size: 1.04rem;
    font-weight: 700;
    margin: 0 0 2px 0;
}
.card-sub {
    color: #64748b;
    font-size: 0.80rem;
    margin: 0 0 10px 0;
}
</style>""",
        unsafe_allow_html=True,
    )


def _render_kpi_cards(items: List[Tuple[str, str, str, bool]]) -> None:
    cards_html = []
    for label, value, sub, highlight in items:
        sub_cls = "kpi-sub good" if highlight else "kpi-sub"
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="{sub_cls}">{sub}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def _card_header(title: str, subtitle: Optional[str] = None) -> None:
    sub_html = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{title}</div>{sub_html}', unsafe_allow_html=True)


def _event_selector(
    label: str,
    valid_indices: List[int],
    state_key: str,
) -> Optional[int]:
    """Unified Prev / Dropdown / Next event selector synced with session_state and 3D clicks."""
    if not valid_indices:
        st.warning("当前无可反演的有效事件。")
        return None

    cur = st.session_state.get(state_key, valid_indices[0])
    if cur not in valid_indices:
        cur = valid_indices[0]
        st.session_state[state_key] = cur

    pos = valid_indices.index(cur)
    c_prev, c_sel, c_next = st.columns([0.9, 2.6, 0.9], gap="small")
    with c_prev:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("◀ 上一个", key=f"{state_key}_prev", use_container_width=True):
            st.session_state[state_key] = valid_indices[(pos - 1) % len(valid_indices)]
            st.rerun()
    with c_sel:
        chosen = st.selectbox(
            label,
            options=valid_indices,
            index=pos,
            format_func=lambda idx: f"事件 #{idx}",
            key=f"{state_key}_box",
        )
        if chosen != cur:
            st.session_state[state_key] = int(chosen)
            cur = int(chosen)
    with c_next:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("下一个 ▶", key=f"{state_key}_next", use_container_width=True):
            st.session_state[state_key] = valid_indices[(pos + 1) % len(valid_indices)]
            st.rerun()
    return cur


def _handle_3d_event_click(selection_state: Any, valid_indices: List[int], state_key: str) -> None:
    """Sync a clicked 3D event dot (customdata=event_id) to the tab's selected event without rerun loops."""
    if not selection_state or not hasattr(selection_state, "selection"):
        return
    pts = selection_state.selection.get("points", []) if isinstance(selection_state.selection, dict) else []
    if not pts:
        return
    cd = pts[0].get("customdata")
    if cd is None:
        return
    try:
        ev_id = int(cd[0] if isinstance(cd, (list, tuple)) else cd)
    except (TypeError, ValueError):
        return
    token_key = f"{state_key}_last_3d_click"
    if ev_id in valid_indices and st.session_state.get(token_key) != ev_id:
        st.session_state[token_key] = ev_id
        if st.session_state.get(state_key) != ev_id:
            st.session_state[state_key] = ev_id
            st.rerun()


_inject_custom_css()

# ============================== Init Specimen & Sensor Session State ==============================
if "geom" not in st.session_state:
    st.session_state["geom"] = make_cuboid_geom(50.0, 100.0, 50.0)
if "sensor_ids" not in st.session_state:
    st.session_state["sensor_ids"] = list(DEFAULT_SENSOR_IDS)
if "sensors" not in st.session_state:
    st.session_state["sensors"] = DEFAULT_SENSORS.copy()
if "sensor_normals" not in st.session_state:
    st.session_state["sensor_normals"] = DEFAULT_SENSOR_NORMALS.copy()


@st.cache_data(show_spinner=False)
def _load_builtin_sample(path: str):
    return load_sample_npz(path)


@st.cache_data(show_spinner=False)
def _load_dta_from_path(file_path: str, window_us: float, min_channels: int, min_peak: float, max_events: int):
    parsed = parse_dta_waveforms(file_path)
    return group_coincident_events(
        parsed["records"],
        fs=parsed["fs"],
        pretrigger=parsed["pretrigger"],
        window_us=window_us,
        min_channels=min_channels,
        min_peak=min_peak,
        max_events=max_events,
        source_name=os.path.basename(file_path),
    )


@st.cache_data(show_spinner=False)
def _load_dta_from_bytes(
    raw_bytes: bytes, source_name: str, window_us: float, min_channels: int, min_peak: float, max_events: int
):
    parsed = parse_dta_waveforms(raw_bytes)
    return group_coincident_events(
        parsed["records"],
        fs=parsed["fs"],
        pretrigger=parsed["pretrigger"],
        window_us=window_us,
        min_channels=min_channels,
        min_peak=min_peak,
        max_events=max_events,
        source_name=source_name,
    )


@st.cache_data(show_spinner=False)
def _cached_picks(waveforms, trigger_times, channel_mask, fs, pretrigger, method, use_filter, f_low, f_high):
    ds = {
        "waveforms": waveforms,
        "trigger_times": trigger_times,
        "channel_mask": channel_mask,
        "fs": fs,
        "pretrigger": pretrigger,
    }
    return process_dataset_picks(ds, method=method, use_filter=use_filter, f_low=f_low, f_high=f_high)


@st.cache_data(show_spinner=False)
def _cached_bayesian(arrivals_us, channel_mask, sensors, bounds, vp_min, vp_max, n_vp, sigma_t, dx, geom):
    return bayesian_localize_batch(
        arrivals_us,
        channel_mask,
        sensors,
        bounds,
        vp_range=(vp_min, vp_max),
        n_vp=n_vp,
        sigma_t=sigma_t,
        dx=dx,
        geom=geom,
    )


@st.cache_data(show_spinner=False)
def _cached_nonlinloc(arrivals_us, channel_mask, sensors, bounds, vp, sigma_t, likelihood, n_subdiv, geom):
    return nonlinloc_octree_batch(
        arrivals_us,
        channel_mask,
        sensors,
        bounds,
        vp=vp,
        sigma_t=sigma_t,
        likelihood=likelihood,
        n_subdiv=n_subdiv,
        geom=geom,
    )


@st.cache_data(show_spinner=False)
def _cached_hypodd(
    init_locs,
    arrivals_us,
    channel_mask,
    sensors,
    bounds,
    vp,
    waveforms,
    k_picks,
    fs,
    max_sep,
    min_links,
    use_wcc,
    cc_min,
    n_iter,
    damp,
    geom,
):
    return hypodd_relocate(
        init_locs,
        arrivals_us,
        channel_mask,
        sensors,
        bounds,
        vp=vp,
        waveforms=waveforms,
        k_picks=k_picks,
        fs=fs,
        max_sep=max_sep,
        min_links=min_links,
        use_wcc=use_wcc,
        cc_min=cc_min,
        n_iter=n_iter,
        damp=damp,
        geom=geom,
    )


@st.cache_data(show_spinner=False)
def _cached_sigma(locs, sensors, normals, first_amps, channel_mask, reg, use_face_normal):
    return invert_sigma_batch(
        locs,
        sensors,
        normals,
        first_amps,
        channel_mask,
        reg=reg,
        use_face_normal=use_face_normal,
    )


@st.cache_data(show_spinner=False)
def _cached_channel_residuals(arrivals_us, channel_mask, sensors, sensor_ids_tuple, geom, vp):
    return check_channel_residuals(
        arrivals_us,
        channel_mask,
        sensors,
        list(sensor_ids_tuple),
        geom,
        vp=vp,
        max_events=25,
    )


# ============================== Sidebar (Clean, Zero Electrodes) ==============================
_ICON_DB = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>'
_ICON_WAVE = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>'
_ICON_OK = '<svg width="16" height="16" viewBox="0 0 24 24" fill="#16a34a" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10" stroke="none"/><path d="M8.5 12.5l2.3 2.3 4.7-5.3" fill="none"/></svg>'

st.sidebar.markdown(f'<div class="sidebar-sec">{_ICON_DB}<span>数据与反演参数</span></div>', unsafe_allow_html=True)

data_mode = st.sidebar.radio(
    "选择声发射数据源",
    ["内置真实煤岩精选样例 (推荐)", "读取本地 .DTA 文件路径", "上传 .DTA 文件"],
    index=0,
)

dataset = None
if data_mode == "内置真实煤岩精选样例 (推荐)":
    if os.path.exists(SAMPLE_NPZ_PATH):
        dataset = _load_builtin_sample(SAMPLE_NPZ_PATH)
        st.sidebar.markdown(
            f'<div class="sidebar-status">{_ICON_OK}'
            f'<span>已加载内置样例：{dataset["waveforms"].shape[0]} 个 6 通道高信噪比真实煤岩事件 '
            f'({os.path.getsize(SAMPLE_NPZ_PATH)/1024:.0f} KB)</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.error("未找到内置样例文件 data/sample_coal_ae.npz，请先运行 scripts/build_sample_dataset.py。")
elif data_mode == "读取本地 .DTA 文件路径":
    dta_path = st.sidebar.text_input(
        "输入 .DTA 文件完整路径",
        value="",
        placeholder=r"例如：D:\AE_Data\sample.DTA",
    )
    win_us = st.sidebar.slider("多通道同步时间窗 (µs)", 40.0, 150.0, 80.0, 5.0)
    min_ch = st.sidebar.selectbox("最少触发通道数", [4, 5, 6], index=2)
    min_pk = st.sidebar.slider("最小波形峰值门限 (ADC)", 0, 200, 70, 10)
    max_ev = st.sidebar.slider("最多截取事件数", 20, 300, 100, 10)
    if os.path.isfile(dta_path):
        with st.spinner("正在流式解析 .DTA 二进制波形..."):
            dataset = _load_dta_from_path(dta_path, win_us, min_ch, float(min_pk), int(max_ev))
        st.sidebar.markdown(
            f'<div class="sidebar-status">{_ICON_OK}<span>成功提取 {dataset["waveforms"].shape[0]} 个多通道事件</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.warning("路径不存在，请检查 .DTA 文件路径。")
else:
    up_dta = st.sidebar.file_uploader("上传 PAC PCI-2 .DTA 文件", type=["dta", "DTA"])
    win_us = st.sidebar.slider("多通道同步时间窗 (µs)", 40.0, 150.0, 80.0, 5.0)
    min_ch = st.sidebar.selectbox("最少触发通道数", [4, 5, 6], index=0)
    min_pk = st.sidebar.slider("最小波形峰值门限 (ADC)", 0, 200, 50, 10)
    max_ev = st.sidebar.slider("最多截取事件数", 20, 300, 100, 10)
    if up_dta is not None:
        with st.spinner("正在解析上传的 .DTA 文件..."):
            dataset = _load_dta_from_bytes(
                up_dta.getvalue(), up_dta.name, win_us, min_ch, float(min_pk), int(max_ev)
            )
        st.sidebar.markdown(
            f'<div class="sidebar-status">{_ICON_OK}<span>成功提取 {dataset["waveforms"].shape[0]} 个多通道事件</span></div>',
            unsafe_allow_html=True,
        )

st.sidebar.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
st.sidebar.markdown(f'<div class="sidebar-sec">{_ICON_WAVE}<span>当前试样与拾取设置</span></div>', unsafe_allow_html=True)

cur_geom_sb = st.session_state["geom"]
st.sidebar.markdown(
    f'<div class="sidebar-geom">'
    f'<strong>试样规格：</strong>{cur_geom_sb["label"]}<br>'
    f'<strong>已标定通道：</strong>{len(st.session_state["sensors"])} 个 AE 通道（在第 1 页可调）'
    f'</div>',
    unsafe_allow_html=True,
)

with st.sidebar.expander("高级拾取与波速设置", expanded=False):
    picker_method = st.selectbox("P 波初至拾取算法", ["AIC (推荐)", "STA/LTA"], index=0)
    picker_key = "aic" if "AIC" in picker_method else "stalta"
    use_filter = st.checkbox("启用因果带通滤波 (20–350 kHz)", value=False)
    vp_default = st.slider("默认煤岩 P 波波速 Vp (km/s)", 0.8, 3.5, 1.5, 0.1)
    sigma_t = st.slider("到时拾取不确定度 σ_t (µs)", 0.5, 5.0, 2.0, 0.25)

# ============================== Hero Banner ==============================
st.markdown(
    '<div class="hero-banner">'
    '<div>'
    '<div class="hero-title">煤岩声发射/微震多方法定位与震源反演综合平台</div>'
    '<div class="hero-sub">Windows 纯 Python 一体化科研软件 ｜ 试样建模标定 · 贝叶斯 3D · NonLinLoc 八叉树+EDT · HypoDD 双差+WCC · FOCMEC/HASH · SiGMA 全矩张量</div>'
    '</div>'
    '<div class="hero-badge">V1.3 · 科研版</div>'
    '</div>',
    unsafe_allow_html=True,
)

if dataset is None or dataset["waveforms"].shape[0] == 0:
    st.info("请在左侧栏选择内置煤岩样例，或加载包含多通道事件的 .DTA 文件。")
    st.stop()

n_ev = dataset["waveforms"].shape[0]
ch_hit_counts = np.sum(dataset["channel_mask"], axis=0).astype(int)
all_ev_indices = list(range(n_ev))

geom: Dict[str, Any] = st.session_state["geom"]
bounds = geom_bounds_array(geom)
sensor_ids: List[str] = st.session_state["sensor_ids"]
sensors: np.ndarray = st.session_state["sensors"]
sensor_normals: np.ndarray = st.session_state["sensor_normals"]

picks = _cached_picks(
    dataset["waveforms"],
    dataset["trigger_times"],
    dataset["channel_mask"],
    float(dataset["fs"]),
    int(dataset["pretrigger"]),
    picker_key,
    use_filter,
    20_000.0,
    350_000.0,
)

# Pre-run Bayesian with cached defaults for cross-tab consistency
bayes_res = _cached_bayesian(
    picks["arrival_times_us"],
    dataset["channel_mask"],
    sensors,
    bounds,
    0.8,
    3.2,
    25,
    sigma_t,
    2.5,
    geom,
)

tabs = st.tabs(
    [
        "📐 1. 试样标定与波形",
        "🎯 2. 贝叶斯反演",
        "🌐 3. 非线性定位",
        "🔗 4. 双差重定位",
        "⚽ 5. 极性震源机制",
        "💎 6. 全矩张量 (SiGMA)",
    ]
)

# ============================== TAB 1: Specimen Modeling, Surface Picking, Diagnostics & Waveforms ==============================
with tabs[0]:
    n_6ch = int(np.sum(np.sum(dataset["channel_mask"], axis=1) == 6))
    pct_6ch = (n_6ch / max(n_ev, 1)) * 100.0
    _render_kpi_cards(
        [
            ("加载多通道事件数", f"{n_ev}", "多通道同步触发事件", False),
            ("采样率 / 预触发", f"{dataset['fs']/1e6:.1f} MHz / {dataset['pretrigger']} 点", "PAC PCI-2 时序采集参数", False),
            ("当前试样规格", geom["short_size"], geom["label"], False),
            ("6 通道完整事件数", f"{n_6ch} / {n_ev}", f"完整度 {pct_6ch:.0f}% (支持 SiGMA)", pct_6ch >= 80.0),
        ]
    )

    col_cal_l, col_cal_r = st.columns([1.05, 1.15], gap="medium")

    with col_cal_l:
        with st.container(border=True):
            _card_header("试样几何建模与表面选点标定", "先设定长方体 / 圆柱体 / 球体尺寸，再按 .DTA 通道在表面点击选点标定")

            shape_labels = {"cuboid": "长方体 / 立方体", "cylinder": "圆柱体", "sphere": "球体"}
            cur_shape = geom["shape"]
            sel_shape = st.radio(
                "选择试样几何形状",
                options=["cuboid", "cylinder", "sphere"],
                index=["cuboid", "cylinder", "sphere"].index(cur_shape),
                format_func=lambda k: shape_labels[k],
                horizontal=True,
                key="geom_shape_radio",
            )

            # Dimension inputs + quick presets
            new_geom = geom
            if sel_shape == "cuboid":
                p_c1, p_c2, p_c3 = st.columns(3)
                lx_val = p_c1.number_input("X 长度 (mm)", 10.0, 500.0, float(geom.get("lx", 50.0)), 5.0, key="in_lx")
                ly_val = p_c2.number_input("Y 长度 (mm)", 10.0, 500.0, float(geom.get("ly", 100.0)), 5.0, key="in_ly")
                lz_val = p_c3.number_input("Z 高度 (mm)", 10.0, 500.0, float(geom.get("lz", 50.0)), 5.0, key="in_lz")
                new_geom = make_cuboid_geom(lx_val, ly_val, lz_val)
            elif sel_shape == "cylinder":
                p_c1, p_c2 = st.columns(2)
                d_val = p_c1.number_input("圆柱直径 D (mm)", 10.0, 500.0, float(geom.get("diameter", 50.0)), 5.0, key="in_cd")
                h_val = p_c2.number_input("圆柱高度 H (mm)", 10.0, 500.0, float(geom.get("height", 100.0)), 5.0, key="in_ch")
                new_geom = make_cylinder_geom(d_val, h_val)
            else:
                d_val = st.number_input("球体直径 D (mm)", 10.0, 500.0, float(geom.get("diameter", 50.0)), 5.0, key="in_sd")
                new_geom = make_sphere_geom(d_val)

            if new_geom != geom:
                shape_changed = new_geom["shape"] != geom["shape"]
                st.session_state["geom"] = new_geom
                if shape_changed:
                    ids_d, s_d, n_d = default_sensors_for_geom(new_geom)
                    st.session_state["sensor_ids"] = ids_d
                    st.session_state["sensors"] = s_d
                    st.session_state["sensor_normals"] = n_d
                else:
                    st.session_state["sensor_normals"] = compute_normals_for_sensors(st.session_state["sensors"], new_geom)
                st.rerun()

            st.markdown("---")

            # Channel & Surface selector
            ch_options = list(range(len(sensor_ids)))
            c_ch, c_fc = st.columns([1.0, 1.15])
            active_ch_idx = c_ch.selectbox(
                "选择待标定的 .DTA 通道",
                options=ch_options,
                format_func=lambda idx: f"{sensor_ids[idx]} (CH{idx+1} · {ch_hit_counts[idx]}次触发)",
                key="cal_active_ch",
            )
            faces = get_faces_for_geom(geom)
            # Default face matching current sensor position if possible
            def_face_idx = 0
            for f_i, f_name in enumerate(faces):
                if xyz_to_face_uv(sensors[active_ch_idx], geom, f_name, tol=1.5) is not None:
                    def_face_idx = f_i
                    break
            sel_face = c_fc.selectbox("选择贴片表面", options=faces, index=def_face_idx, key=f"cal_face_{geom['shape']}")

            # Interactive 2D surface picker (click to place channel!)
            fig_pick = plot_surface_picker_2d(geom, sel_face, sensors, sensor_ids, active_ch_idx, grid_n=13)
            pick_state = st.plotly_chart(
                fig_pick,
                use_container_width=True,
                key=f"surf_picker_{geom['shape']}_{sel_face}",
                on_select="rerun",
                selection_mode="points",
            )

            # Process 2D surface click if new
            if pick_state and hasattr(pick_state, "selection"):
                pts_clicked = pick_state.selection.get("points", []) if isinstance(pick_state.selection, dict) else []
                if pts_clicked:
                    p0 = pts_clicked[0]
                    ux, vy = p0.get("x"), p0.get("y")
                    if ux is not None and vy is not None:
                        tok = (active_ch_idx, sel_face, round(float(ux), 2), round(float(vy), 2))
                        if st.session_state.get("last_surf_click") != tok:
                            st.session_state["last_surf_click"] = tok
                            new_xyz, new_n = surface_uv_to_xyz_normal(geom, sel_face, float(ux), float(vy))
                            s_upd = st.session_state["sensors"].copy()
                            n_upd = st.session_state["sensor_normals"].copy()
                            s_upd[active_ch_idx] = new_xyz
                            n_upd[active_ch_idx] = new_n
                            st.session_state["sensors"] = s_upd
                            st.session_state["sensor_normals"] = n_upd
                            st.rerun()

            # Fine-tune exact (u, v) coordinates
            uv_meta = get_face_uv_meta(geom, sel_face)
            cur_uv = xyz_to_face_uv(sensors[active_ch_idx], geom, sel_face, tol=2.0)
            u_def = float(cur_uv[0]) if cur_uv is not None else float(0.5 * sum(uv_meta["u_range"]))
            v_def = float(cur_uv[1]) if cur_uv is not None else float(0.5 * sum(uv_meta["v_range"]))
            u_def = float(np.clip(u_def, uv_meta["u_range"][0], uv_meta["u_range"][1]))
            v_def = float(np.clip(v_def, uv_meta["v_range"][0], uv_meta["v_range"][1]))

            fu1, fu2, fu3 = st.columns([1.0, 1.0, 1.05])
            u_in = fu1.number_input(
                uv_meta["u_label"],
                float(uv_meta["u_range"][0]),
                float(uv_meta["u_range"][1]),
                u_def,
                1.0,
                key=f"uv_u_{active_ch_idx}_{sel_face}",
            )
            v_in = fu2.number_input(
                uv_meta["v_label"],
                float(uv_meta["v_range"][0]),
                float(uv_meta["v_range"][1]),
                v_def,
                1.0,
                key=f"uv_v_{active_ch_idx}_{sel_face}",
            )
            with fu3:
                st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
                if st.button("确认更新该通道", use_container_width=True, key="btn_apply_uv"):
                    new_xyz, new_n = surface_uv_to_xyz_normal(geom, sel_face, u_in, v_in)
                    s_upd = st.session_state["sensors"].copy()
                    n_upd = st.session_state["sensor_normals"].copy()
                    s_upd[active_ch_idx] = new_xyz
                    n_upd[active_ch_idx] = new_n
                    st.session_state["sensors"] = s_upd
                    st.session_state["sensor_normals"] = n_upd
                    st.rerun()

    with col_cal_r:
        with st.container(border=True):
            _card_header("3D 试样与传感器实时标定预览", "红钻为当前编辑通道；勾选法向箭头可核验 SiGMA 外法向是否正确朝外")
            t_c1, t_c2 = st.columns(2)
            show_normals = t_c1.checkbox("显示传感器外法向箭头", value=True, key="chk_normals")
            show_preview_pts = t_c2.checkbox("叠加贝叶斯 3D 初始预览点", value=True, key="chk_prev_pts")

            fig_geo = plot_specimen_3d(
                sensors,
                bounds,
                sensor_ids=sensor_ids,
                events_xyz=bayes_res["locs_map"] if show_preview_pts else None,
                color_vals=bayes_res["rms_us"] if show_preview_pts else None,
                color_title="初始 RMS (µs)",
                title="",
                geom=geom,
                sensor_normals=sensor_normals,
                show_normals=show_normals,
                highlight_sensor_idx=active_ch_idx,
            )
            st.plotly_chart(fig_geo, use_container_width=True)

            # Editable coordinate table + CSV save/load/reset
            s_edit_df = pd.DataFrame(
                {
                    "传感器": sensor_ids,
                    "X (mm)": np.round(sensors[:, 0], 2),
                    "Y (mm)": np.round(sensors[:, 1], 2),
                    "Z (mm)": np.round(sensors[:, 2], 2),
                }
            )
            edited_df = st.data_editor(
                s_edit_df,
                use_container_width=True,
                hide_index=True,
                disabled=["传感器"],
                key=f"sensor_editor_{geom['shape']}",
            )
            new_coords_tbl = edited_df[["X (mm)", "Y (mm)", "Z (mm)"]].to_numpy(dtype=np.float64)
            if not np.allclose(new_coords_tbl, sensors, atol=1e-2):
                st.session_state["sensors"] = new_coords_tbl
                st.session_state["sensor_normals"] = compute_normals_for_sensors(new_coords_tbl, geom)
                st.rerun()

            b_act1, b_act2, b_act3 = st.columns(3)
            with b_act1:
                if st.button("🔄 重置当前形状默认阵型", use_container_width=True):
                    ids_d, s_d, n_d = default_sensors_for_geom(geom)
                    st.session_state["sensor_ids"] = ids_d
                    st.session_state["sensors"] = s_d
                    st.session_state["sensor_normals"] = n_d
                    st.rerun()
            with b_act2:
                cal_csv = pd.DataFrame(
                    {
                        "id": sensor_ids,
                        "x": np.round(sensors[:, 0], 3),
                        "y": np.round(sensors[:, 1], 3),
                        "z": np.round(sensors[:, 2], 3),
                        "nx": np.round(sensor_normals[:, 0], 4),
                        "ny": np.round(sensor_normals[:, 1], 4),
                        "nz": np.round(sensor_normals[:, 2], 4),
                    }
                ).to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "💾 导出本次标定 (.csv)",
                    data=cal_csv,
                    file_name="ae_sensor_calibration.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with b_act3:
                up_cal = st.file_uploader(
                    "导入已有标定表 (.csv/.xlsx)",
                    type=["csv", "xlsx", "xls"],
                    label_visibility="collapsed",
                    key="up_cal_inline",
                )
                if up_cal is not None and st.session_state.get("last_up_cal") != up_cal.name:
                    try:
                        ids_u, s_u, n_u = load_sensors_excel_or_csv(up_cal, bounds=bounds)
                        st.session_state["last_up_cal"] = up_cal.name
                        st.session_state["sensor_ids"] = ids_u
                        st.session_state["sensors"] = s_u
                        st.session_state["sensor_normals"] = compute_normals_for_sensors(s_u, geom)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"导入标定失败：{exc}")

    # -------------------- 4-Item Automatic Calibration Diagnostics (调检) --------------------
    with st.expander("🔍 传感器标定自动调检（贴面合法性 / 阵型 GDOP / 通道残差反查 / 断铅标定验证）", expanded=False):
        diag_c1, diag_c2 = st.columns(2, gap="medium")

        with diag_c1:
            st.markdown("**① 贴面合法性检查（距试样外表面 ≤ 0.5 mm）**")
            snap_rows = check_surface_snapping(sensors, sensor_ids, geom, tol_mm=0.5)
            snap_df = pd.DataFrame([{k: v for k, v in r.items() if k != "ok"} for r in snap_rows])
            st.dataframe(snap_df, use_container_width=True, hide_index=True)

            st.markdown("**② 空间构型体检（共面度 / GDOP / SiGMA 条件数）**")
            arr_diag = check_array_geometry(sensors, sensor_normals, geom)
            if arr_diag["level"] == "success":
                st.success(f"阵型评级：{arr_diag['rating']}")
            elif arr_diag["level"] == "info":
                st.info(f"阵型评级：{arr_diag['rating']}")
            elif arr_diag["level"] == "warning":
                st.warning(f"阵型评级：{arr_diag['rating']}")
            else:
                st.error(f"阵型评级：{arr_diag['rating']}")
            st.caption(
                f"中心 3D GDOP = `{arr_diag['gdop']:.2f}` ｜ "
                f"奇异值共面比 = `{arr_diag['coplanarity_ratio']:.2f}` ｜ "
                f"SiGMA 条件数 = `{arr_diag['sigma_cond']:.1f}` ｜ "
                f"最小通道间距 = `{arr_diag['min_pair_dist_mm']:.1f} mm`"
            )

        with diag_c2:
            st.markdown("**③ 实测通道到时残差反查（自动揪出接反/标错通道）**")
            res_diag = _cached_channel_residuals(
                picks["arrival_times_us"],
                dataset["channel_mask"],
                sensors,
                tuple(sensor_ids),
                geom,
                float(vp_default),
            )
            st.dataframe(pd.DataFrame(res_diag["rows"]), use_container_width=True, hide_index=True)
            if res_diag["flagged_channels"]:
                st.warning(
                    f"检测到异常残差通道：{', '.join(res_diag['flagged_channels'])}（门限 {res_diag['threshold_us']:.1f} µs），"
                    "请检查通道号是否接反或坐标面是否选错。"
                )
            else:
                st.success(
                    f"已抽检 {res_diag['checked_events']} 个多通道事件，全部通道平均残差正常（中位 {res_diag['median_res_us']:.2f} µs）。"
                )

            st.markdown("**④ 已知点断铅标定验证（输入断铅真实坐标检验定位误差）**")
            ctr = geom_center(geom)
            k_c1, k_c2, k_c3, k_c4 = st.columns(4)
            kx = k_c1.number_input("断铅 X (mm)", float(bounds[0, 0]), float(bounds[0, 1]), float(ctr[0]), 1.0, key="pb_x")
            ky = k_c2.number_input("断铅 Y (mm)", float(bounds[1, 0]), float(bounds[1, 1]), float(ctr[1]), 1.0, key="pb_y")
            kz = k_c3.number_input("断铅 Z (mm)", float(bounds[2, 0]), float(bounds[2, 1]), float(bounds[2, 1]), 1.0, key="pb_z")
            pb_ev = k_c4.selectbox("选择断铅事件", all_ev_indices, index=0, format_func=lambda i: f"#{i}", key="pb_ev")
            if st.button("▶ 运行断铅定位精度验证", key="btn_pb_verify"):
                vr = verify_known_source(
                    np.array([kx, ky, kz]),
                    picks["arrival_times_us"][pb_ev],
                    dataset["channel_mask"][pb_ev],
                    sensors,
                    geom,
                    vp=float(vp_default),
                )
                if vr["valid"]:
                    st.info(
                        f"反演坐标：({vr['est_xyz'][0]:.1f}, {vr['est_xyz'][1]:.1f}, {vr['est_xyz'][2]:.1f}) mm ｜ "
                        f"3D 定位误差：**{vr['err_mm']:.2f} mm** ｜ 走时 RMS = {vr['rms_us']:.2f} µs"
                    )
                else:
                    st.warning(vr["reason"])

    # -------------------- Bottom Card: 6-Channel Waveforms --------------------
    with st.container(border=True):
        _card_header("单事件 6 通道原始波形与自动拾取", "使用 上一个 / 下拉 / 下一个 切换事件，检查 P 波初至（红虚线）与初动极性（绿+/红-）")
        ev_idx_1 = _event_selector("当前查看的事件", all_ev_indices, "tab1_ev_sel")
        if ev_idx_1 is not None:
            src_name = str(dataset["source_files"][ev_idx_1]) if len(dataset["source_files"]) > ev_idx_1 else "-"
            st.caption(
                f"来源文件：`{src_name}` ｜ 触发时刻：`{dataset['event_times'][ev_idx_1]:.4f} s` ｜ "
                f"拾取算法：`{picker_key.upper()}`"
            )
            fig_wf = plot_6ch_waveforms(
                dataset["waveforms"][ev_idx_1],
                picks["k_picks"][ev_idx_1],
                picks["first_peak_idxs"][ev_idx_1],
                picks["polarities"][ev_idx_1],
                picks["snrs"][ev_idx_1],
                dataset["channel_mask"][ev_idx_1],
                fs=float(dataset["fs"]),
                pretrigger=int(dataset["pretrigger"]),
                sensor_ids=sensor_ids,
            )
            st.plotly_chart(fig_wf, use_container_width=True)

# ============================== TAB 2: Bayesian (Averbuch 2025) ==============================
with tabs[1]:
    with st.container(border=True):
        _card_header(
            "3D 煤岩联合贝叶斯反演参数设置",
            "基于 Averbuch et al. (2025) 推广至 3D 试样域：P(x_s, y_s, z_s, Vp | D) ∝ P(D | x_s, y_s, z_s, Vp) · P(x_s, y_s, z_s, Vp)",
        )
        bcol1, bcol2, bcol3, bcol4 = st.columns(4)
        vp_lo = bcol1.number_input("Vp 先验下限 (km/s)", 0.5, 2.5, 0.8, 0.1)
        vp_hi = bcol2.number_input("Vp 先验上限 (km/s)", 1.5, 5.0, 3.2, 0.1)
        n_vp = bcol3.slider("Vp 网格数", 12, 40, 25, 1)
        dx_b = bcol4.selectbox("3D 空间网格间距 (mm)", [2.0, 2.5, 3.0, 4.0], index=1)

    bayes_cur = _cached_bayesian(
        picks["arrival_times_us"],
        dataset["channel_mask"],
        sensors,
        bounds,
        float(vp_lo),
        float(vp_hi),
        int(n_vp),
        float(sigma_t),
        float(dx_b),
        geom,
    )

    valid_b = bayes_cur["valid"]
    valid_b_indices = [i for i in range(n_ev) if valid_b[i]]
    _render_kpi_cards(
        [
            ("成功定位事件", f"{len(valid_b_indices)} / {n_ev}", f"搜索域：{geom['label']}", True),
            ("中位走时残差 RMS", f"{np.nanmedian(bayes_cur['rms_us']):.2f} µs", "含亚毫米局部加密", False),
            ("反演波速 Vp 中位数", f"{np.nanmedian(bayes_cur['vp_maps']):.2f} km/s", f"先验 [{vp_lo:.1f}, {vp_hi:.1f}] km/s", False),
            ("平均空间不确定度", f"{np.nanmean(bayes_cur['stds']):.2f} mm", "后验边缘标准差", False),
        ]
    )

    c_bl, c_br = st.columns([1.0, 1.15], gap="medium")
    with c_bl:
        with st.container(border=True):
            _card_header("贝叶斯 3D 定位空间分布", "颜色表示反演等效波速 Vp (km/s)；支持下拉/按钮或点击 3D 事件点切换红十字")
            ev_idx_b = _event_selector("选择单事件查看边缘后验切片", valid_b_indices, "tab2_ev_sel")
            fig_b3d = plot_specimen_3d(
                sensors,
                bounds,
                sensor_ids=sensor_ids,
                events_xyz=bayes_cur["locs_map"],
                color_vals=bayes_cur["vp_maps"],
                color_title="反演 Vp (km/s)",
                highlight_idx=ev_idx_b,
                title="",
                geom=geom,
            )
            sel_b3d = st.plotly_chart(
                fig_b3d, use_container_width=True, key="b3d_chart", on_select="rerun", selection_mode="points"
            )
            _handle_3d_event_click(sel_b3d, valid_b_indices, "tab2_ev_sel")

    with c_br:
        with st.container(border=True):
            if ev_idx_b is not None and bayes_cur["details"][ev_idx_b]["valid"]:
                det_b = bayes_cur["details"][ev_idx_b]
                _card_header(
                    f"事件 #{ev_idx_b} 边缘后验概率切片与波速分布",
                    f"MAP 解：({det_b['x_map'][0]:.1f}, {det_b['x_map'][1]:.1f}, {det_b['x_map'][2]:.1f}) mm ｜ "
                    f"Vp = {det_b['vp_map']:.2f} ± {det_b['vp_std']:.2f} km/s ｜ RMS = {det_b['rms_us']:.2f} µs",
                )
                st.plotly_chart(plot_bayesian_slices(det_b, sensors), use_container_width=True)
            else:
                st.warning("当前无可展示的有效贝叶斯定位事件。")

    with st.expander("📖 查看 Averbuch et al. (2025) 原文南极冰山 2D 贝叶斯定位复现 (TDOA vs TDOA+Azimuth)"):
        demo = run_averbuch_2025_2d_demo()
        st.write(
            f"仅使用 TDOA 定位误差：**{demo['err_tdoa_m']:.1f} m**；加入台阵反方位角约束（TDOA + Azimuth）后收敛至：**{demo['err_both_m']:.1f} m**。"
        )
        fig_2d, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True, sharey=True, dpi=130)
        XX, YY = np.meshgrid(demo["gx"], demo["gy"])
        for ax, Z, est, ttl in [
            (axes[0], demo["post_tdoa"], demo["est_tdoa"], "仅 TDOA 后验概率"),
            (axes[1], demo["post_both"], demo["est_both"], "TDOA + 方位角约束"),
        ]:
            ax.contourf(XX, YY, Z, levels=18, cmap="Greys", alpha=0.78)
            ax.contour(XX, YY, Z, levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="#222", linewidths=0.7)
            ax.scatter([demo["true_src"][0]], [demo["true_src"][1]], c="#dc2626", marker="+", s=80, label="真实震源")
            ax.scatter([est[0]], [est[1]], c="#147d78", marker="o", s=32, label="MAP 估计")
            ax.set_title(ttl, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("东西偏移 (km)")
            ax.set_aspect("equal")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("南北偏移 (km)")
        fig_2d.subplots_adjust(wspace=0.20)
        fig_2d.tight_layout()
        st.pyplot(fig_2d)
        plt.close(fig_2d)

# ============================== TAB 3: NonLinLoc Oct-Tree + EDT ==============================
with tabs[2]:
    with st.container(border=True):
        _card_header(
            "NonLinLoc 风格非线性概率全局搜索参数",
            "纯 Python 复现 Lomax (2000, 2005) Oct-Tree 八叉树自适应重要性采样与抗粗差 EDT / L2 似然函数",
        )
        nc1, nc2, nc3 = st.columns(3)
        nll_like = nc1.selectbox("似然函数类型", ["edt (等差时抗粗差，推荐)", "l2 (经典高斯残差)"], index=0)
        nll_like_key = "edt" if nll_like.startswith("edt") else "l2"
        nll_vp = nc2.slider("固定速度模型 Vp (km/s)", 0.8, 3.5, float(vp_default), 0.1, key="nll_vp")
        nll_subdiv = nc3.slider("Oct-Tree 细分迭代次数", 200, 900, 450, 50)

    nll_res = _cached_nonlinloc(
        picks["arrival_times_us"],
        dataset["channel_mask"],
        sensors,
        bounds,
        float(nll_vp),
        float(sigma_t),
        nll_like_key,
        int(nll_subdiv),
        geom,
    )

    valid_n_indices = [i for i in range(n_ev) if nll_res["valid"][i]]
    _render_kpi_cards(
        [
            ("成功定位事件", f"{len(valid_n_indices)} / {n_ev}", f"似然函数：{nll_like_key.upper()}", True),
            ("中位走时残差 RMS", f"{np.nanmedian(nll_res['rms_us']):.2f} µs", f"固定 Vp = {nll_vp:.1f} km/s", False),
            ("平均期望标准差", f"{np.nanmean(nll_res['stds']):.2f} mm", "八叉树加权协方差", False),
            ("八叉树叶节点/事件", f"{nll_res['details'][0].get('n_leaves', 0)}", f"{nll_subdiv} 次自适应细分", False),
        ]
    )

    col_nl, col_nr = st.columns(2, gap="medium")
    with col_nl:
        with st.container(border=True):
            _card_header(f"NonLinLoc ({nll_like_key.upper()}) 全事件 3D 定位", "支持下拉/按钮或点击 3D 事件点切换右侧概率云与置信椭球")
            ev_idx_n = _event_selector("选择单事件查看 Oct-Tree 概率云", valid_n_indices, "tab3_ev_sel")
            fig_n_all = plot_specimen_3d(
                sensors,
                bounds,
                sensor_ids=sensor_ids,
                events_xyz=nll_res["locs_ml"],
                color_vals=nll_res["rms_us"],
                color_title="RMS (µs)",
                highlight_idx=ev_idx_n,
                title="",
                geom=geom,
            )
            sel_n3d = st.plotly_chart(
                fig_n_all, use_container_width=True, key="n3d_chart", on_select="rerun", selection_mode="points"
            )
            _handle_3d_event_click(sel_n3d, valid_n_indices, "tab3_ev_sel")

    with col_nr:
        with st.container(border=True):
            if ev_idx_n is not None and nll_res["details"][ev_idx_n]["valid"]:
                det_n = nll_res["details"][ev_idx_n]
                _card_header(
                    f"事件 #{ev_idx_n} Oct-Tree 后验采样云与 68%/95% 置信椭球",
                    f"ML 解：({det_n['x_ml'][0]:.1f}, {det_n['x_ml'][1]:.1f}, {det_n['x_ml'][2]:.1f}) mm ｜ "
                    f"68% 椭球半轴：{np.round(det_n['ellipsoid_68']['radii'], 2).tolist()} mm",
                )
                fig_n_single = plot_specimen_3d(
                    sensors,
                    bounds,
                    sensor_ids=sensor_ids,
                    events_xyz=np.array([det_n["x_ml"]]),
                    ellipsoid=det_n["ellipsoid_68"],
                    ellipsoid_outer=det_n["ellipsoid_95"],
                    scatter_pts=det_n["scatter_pts"],
                    scatter_w=det_n["scatter_w"],
                    title="",
                    geom=geom,
                )
                st.plotly_chart(fig_n_single, use_container_width=True)
            else:
                st.warning("该事件无法进行 Oct-Tree 定位。")

# ============================== TAB 4: HypoDD Relative Relocation ==============================
with tabs[3]:
    with st.container(border=True):
        _card_header(
            "HypoDD / relocDD-py 双差相对重定位参数",
            "结合目录到时差与 P 波波形互相关精确时差（WCC），通过稀疏阻尼 LSQR 迭代消除共路径误差",
        )
        hc1, hc2, hc3, hc4, hc5 = st.columns(5)
        init_src = hc1.selectbox("初始定位来源", ["贝叶斯 3D (MAP)", "NonLinLoc (ML)"], index=0)
        dd_max_sep = hc2.slider("最大事件对间距 (mm)", 10.0, 60.0, 30.0, 5.0)
        dd_use_wcc = hc3.checkbox("启用波形互相关 (WCC)", value=True)
        dd_cc_min = hc4.slider("最小互相关系数 CC", 0.40, 0.90, 0.60, 0.05)
        dd_damp = hc5.slider("LSQR 阻尼系数 damp", 0.5, 5.0, 1.5, 0.25)

    init_locs = bayes_res["locs_map"] if "贝叶斯" in init_src else nll_res["locs_ml"]
    dd_res = _cached_hypodd(
        init_locs,
        picks["arrival_times_us"],
        dataset["channel_mask"],
        sensors,
        bounds,
        float(vp_default),
        dataset["waveforms"],
        picks["k_picks"],
        float(dataset["fs"]),
        float(dd_max_sep),
        4,
        bool(dd_use_wcc),
        float(dd_cc_min),
        6,
        float(dd_damp),
        geom,
    )

    if not dd_res["valid"]:
        st.warning(dd_res["reason"])
    else:
        pct_drop = (1.0 - dd_res["dd_rms_final"] / max(dd_res["dd_rms_init"], 1e-9)) * 100.0
        mean_shift = float(np.mean(np.linalg.norm(dd_res["shifts"][dd_res["relocated_mask"]], axis=1)))
        _render_kpi_cards(
            [
                ("有效事件对数", f"{dd_res['n_pairs']}", f"最大间距 ≤ {dd_max_sep:.0f} mm", False),
                ("目录 / WCC 观测数", f"{dd_res['n_cat_obs']} / {dd_res['n_cc_obs']}", f"CC 门限 ≥ {dd_cc_min:.2f}", False),
                ("双差残差 RMS", f"{dd_res['dd_rms_final']:.2f} µs", f"较初始 {dd_res['dd_rms_init']:.2f} µs 下降 {pct_drop:.1f}%", pct_drop > 0),
                ("平均相对校正位移", f"{mean_shift:.2f} mm", "重定位簇收敛幅度", False),
            ]
        )

        col_dl, col_dr = st.columns([1.28, 0.92], gap="medium")
        with col_dl:
            with st.container(border=True):
                _card_header("双差重定位前后 3D 空间对比", "灰点 = 初始定位，蓝点 = HypoDD 重定位，灰线 = 相对校正位移矢量")
                fig_dd = plot_specimen_3d(
                    sensors,
                    bounds,
                    sensor_ids=sensor_ids,
                    events_xyz=dd_res["reloc_locs"],
                    reloc_from=init_locs,
                    title="",
                    geom=geom,
                )
                st.plotly_chart(fig_dd, use_container_width=True)

        with col_dr:
            with st.container(border=True):
                _card_header("迭代残差收敛与位移分布", "验证 LSQR 迭代稳定性与微破裂群重定位效果")
                fig_conv = go.Figure()
                fig_conv.add_trace(
                    go.Scatter(
                        x=list(range(len(dd_res["dd_rms_history"]))),
                        y=dd_res["dd_rms_history"],
                        mode="lines+markers",
                        line=dict(color="#147d78", width=2.5),
                        marker=dict(size=8),
                        name="双差 RMS",
                    )
                )
                fig_conv.update_layout(
                    title=dict(text="HypoDD 迭代双差残差收敛曲线", font=dict(size=13, family=FONT_STACK)),
                    font=dict(family=FONT_STACK, size=11, color="#1e293b"),
                    xaxis_title="迭代次数 (Iteration)",
                    yaxis_title="双差 RMS (µs)",
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    height=265,
                    margin=dict(l=54, r=18, t=40, b=42),
                )
                st.plotly_chart(fig_conv, use_container_width=True)

                shift_norms = np.linalg.norm(dd_res["shifts"][dd_res["relocated_mask"]], axis=1)
                fig_hist = go.Figure(go.Histogram(x=shift_norms, nbinsx=18, marker_color="#1d6f8a"))
                fig_hist.update_layout(
                    title=dict(text="重定位空间位移量分布", font=dict(size=13, family=FONT_STACK)),
                    font=dict(family=FONT_STACK, size=11, color="#1e293b"),
                    xaxis_title="相对校正位移 (mm)",
                    yaxis_title="事件数",
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    height=230,
                    margin=dict(l=54, r=18, t=40, b=42),
                )
                st.plotly_chart(fig_hist, use_container_width=True)

# ============================== TAB 5: FOCMEC / HASH Polarity ==============================
with tabs[4]:
    with st.container(border=True):
        _card_header(
            "FOCMEC / HASH (SKHASH 风格) P 波初动极性震源机制反演",
            "实验室 6 通道纯极性约束偏少易多解，灰色细线直观展示 HASH 位置扰动下的可行解云，右侧同步提供 16 台站标准验证算例",
        )
        fc1, fc2, fc3 = st.columns([1.4, 0.8, 0.9])
        with fc1:
            ev_idx_f = _event_selector("选择反演事件", valid_b_indices, "tab5_ev_sel")
        f_max_mf = fc2.selectbox("允许最大极性误判数", [0, 1], index=0)
        f_loc_err = fc3.slider("HASH 位置扰动标准差 (mm)", 1.0, 6.0, 3.0, 0.5)

    if ev_idx_f is not None and np.all(np.isfinite(bayes_res["locs_map"][ev_idx_f])):
        f_res = invert_focal_mechanism_hash(
            bayes_res["locs_map"][ev_idx_f],
            sensors,
            picks["polarities"][ev_idx_f],
            dataset["channel_mask"][ev_idx_f],
            max_misfit=int(f_max_mf),
            n_trials=40,
            loc_err_mm=float(f_loc_err),
            grid_step=10,
        )
    else:
        f_res = {"valid": False, "reason": "当前事件无有效定位结果"}

    bench = generate_synthetic_16sta_benchmark()

    col_fl, col_fr = st.columns(2, gap="medium")
    with col_fl:
        with st.container(border=True):
            _card_header(f"煤岩 6 通道实测事件 #{ev_idx_f} 反演结果", "Aki & Richards 全震源球网格搜索 + HASH 扰动平均解")
            if f_res["valid"]:
                _render_kpi_cards(
                    [
                        ("走向 Strike", f"{f_res['strike']:.1f}°", "优选断层面", False),
                        ("倾角 Dip", f"{f_res['dip']:.1f}°", "优选断层面", False),
                        ("滑动角 Rake", f"{f_res['rake']:.1f}°", "优选断层面", False),
                        ("HASH 等级", f"{f_res['grade']} 级", f"节面离散 ±{f_res['rms_uncert_deg']:.1f}°", False),
                    ]
                )
                fig_bb = plot_beachball_dc(
                    f_res["strike"],
                    f_res["dip"],
                    f_res["rake"],
                    az_deg=f_res["az_deg"],
                    ih_deg=f_res["ih_deg"],
                    pol_obs=f_res["pol_obs"],
                    alt_planes=f_res["alt_planes"],
                    title=f"事件 #{ev_idx_f} 沙滩球 (可行解 {f_res['n_acceptable']} 个, 误判 {f_res['pref_misfit']}/{f_res['n_valid_pol']})",
                )
                st.pyplot(fig_bb)
                plt.close(fig_bb)
            else:
                st.warning(f_res["reason"])

    with col_fr:
        with st.container(border=True):
            _card_header("16 台站标准合成验证 (SKHASH 约束对比)", "对比台站覆盖密度对沙滩球唯一性与 HASH 评级的影响")
            _render_kpi_cards(
                [
                    ("反演 Strike", f"{bench['strike']:.1f}°", f"真值 {bench['true_sdr'][0]:.0f}°", True),
                    ("反演 Dip", f"{bench['dip']:.1f}°", f"真值 {bench['true_sdr'][1]:.0f}°", True),
                    ("反演 Rake", f"{bench['rake']:.1f}°", f"真值 {bench['true_sdr'][2]:.0f}°", True),
                    ("HASH 等级", f"{bench['grade']} 级", f"离散 ±{bench['rms_uncert_deg']:.1f}° · 0 误判", True),
                ]
            )
            fig_bench = plot_beachball_dc(
                bench["strike"],
                bench["dip"],
                bench["rake"],
                az_deg=bench["az_deg"],
                ih_deg=bench["ih_deg"],
                pol_obs=bench["pol_obs"],
                alt_planes=bench["alt_planes"],
                title=f"16 台站验证算例 (可行解 {bench['n_acceptable']} 个, 误判 {bench['pref_misfit']}/16)",
            )
            st.pyplot(fig_bench)
            plt.close(fig_bench)

# ============================== TAB 6: SiGMA Full Moment Tensor (replaces gCAP) ==============================
with tabs[5]:
    with st.container(border=True):
        _card_header(
            "SiGMA 6 通道声发射全矩张量反演 (替代地壳尺度 gCAP)",
            "原版 gCAP 面向地壳层状介质体波+面波拟合，不适用于实验室有限试样；此处采用 Ohtsu (1995) SiGMA 求解 6 分量全矩张量 + Vavryčuk (2015) ISO/CLVD/DC 分解",
        )
        sc1, sc2, sc3 = st.columns(3)
        mt_loc_src = sc1.selectbox("震源坐标来源", ["贝叶斯 3D (MAP)", "HypoDD 双差重定位"], index=0)
        mt_use_normal = sc2.checkbox("计入传感器表面法向投影因子 (γ·n)", value=True)
        mt_reg = sc3.select_slider("SVD 正则化系数", options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2], value=1e-3)

    mt_locs = dd_res["reloc_locs"] if ("HypoDD" in mt_loc_src and dd_res["valid"]) else bayes_res["locs_map"]
    sigma_res = _cached_sigma(
        mt_locs,
        sensors,
        sensor_normals,
        picks["first_amps"],
        dataset["channel_mask"],
        float(mt_reg),
        bool(mt_use_normal),
    )

    valid_mt = sigma_res["valid"]
    valid_mt_indices = [i for i in range(n_ev) if valid_mt[i]]
    ctype_counts = Counter([ct for ct, v in zip(sigma_res["crack_types"], valid_mt) if v])
    _render_kpi_cards(
        [
            ("成功反演全矩张量", f"{len(valid_mt_indices)} / {n_ev}", "仅 6 通道完整事件可解", len(valid_mt_indices) > 0),
            ("剪切裂纹 (X > 60%)", f"{ctype_counts.get('剪切裂纹 (Shear)', 0)}", "Ohtsu 判别标准", False),
            ("混合裂纹 (40–60%)", f"{ctype_counts.get('混合裂纹 (Mixed)', 0)}", "Ohtsu 判别标准", False),
            ("张拉/压缩 (X < 40%)", f"{ctype_counts.get('张拉/压缩裂纹 (Tensile/Implosive)', 0)}", "Ohtsu 判别标准", False),
        ]
    )

    col_ml, col_mr = st.columns([1.15, 1.0], gap="medium")
    with col_ml:
        with st.container(border=True):
            _card_header("试样内微破裂类型 3D 空间分布", "自动过滤仅展示有效 6 通道事件；支持下拉/按钮或点击 3D 事件点切换红十字")
            ev_idx_m = _event_selector(
                f"选择有效 6 通道事件 (共 {len(valid_mt_indices)} 个)",
                valid_mt_indices,
                "tab6_ev_sel",
            )
            fig_mt3d = plot_specimen_3d(
                sensors,
                bounds,
                sensor_ids=sensor_ids,
                events_xyz=mt_locs,
                crack_types=sigma_res["crack_types"],
                highlight_idx=ev_idx_m,
                title="",
                geom=geom,
            )
            sel_m3d = st.plotly_chart(
                fig_mt3d, use_container_width=True, key="mt3d_chart", on_select="rerun", selection_mode="points"
            )
            _handle_3d_event_click(sel_m3d, valid_mt_indices, "tab6_ev_sel")

    with col_mr:
        with st.container(border=True):
            _card_header("Hudson (1989) 煤岩声发射震源类型图", "星标为当前选中事件，展示 ISO / CLVD / DC 空间分布特征")
            fig_hud = plot_hudson_diagram(
                sigma_res["hudson_u"],
                sigma_res["hudson_v"],
                crack_types=sigma_res["crack_types"],
                highlight_idx=ev_idx_m,
                title="",
            )
            st.pyplot(fig_hud)
            plt.close(fig_hud)

    if ev_idx_m is not None and sigma_res["details"][ev_idx_m]["valid"]:
        det_m = sigma_res["details"][ev_idx_m]
        with st.container(border=True):
            _card_header(
                f"事件 #{ev_idx_m} 全矩张量分解详情",
                f"判定类型：{det_m['crack_type']} ｜ 拟合优度 R² = {det_m['r2']:.4f} ｜ 条件数 cond(G) = {det_m['cond']:.1f}",
            )
            _render_kpi_cards(
                [
                    ("Ohtsu 剪切比例 X", f"{det_m['ohtsu_X']:.1f}%", det_m["crack_type"], True),
                    ("DC 占比 (双力偶)", f"{det_m['pct_dc']:.1f}%", "纯剪切分量", False),
                    ("CLVD 占比", f"{det_m['pct_clvd']:+.1f}%", "补偿线性矢量偶极", False),
                    ("ISO 占比 (各向同性)", f"{det_m['pct_iso']:+.1f}%", "体积膨胀(+)/塌陷(-)", False),
                ]
            )
            c_mt1, c_mt2 = st.columns([0.85, 1.25], gap="medium")
            with c_mt1:
                az_m, ih_m = compute_takeoff_azimuth(mt_locs[ev_idx_m], sensors)
                fig_mbb = plot_beachball_mt(
                    det_m["M_norm"],
                    az_deg=az_m,
                    ih_deg=ih_m,
                    pol_obs=picks["polarities"][ev_idx_m],
                    title=f"事件 #{ev_idx_m} 全矩张量沙滩球",
                )
                st.pyplot(fig_mbb)
                plt.close(fig_mbb)

            with c_mt2:
                fig_bar = go.Figure(
                    go.Bar(
                        x=["ISO (各向同性)", "CLVD (线性偶极)", "DC (双力偶剪切)"],
                        y=[abs(det_m["pct_iso"]), abs(det_m["pct_clvd"]), det_m["pct_dc"]],
                        marker_color=["#dc2626", "#f59e0b", "#147d78"],
                        text=[f"{det_m['pct_iso']:+.1f}%", f"{det_m['pct_clvd']:+.1f}%", f"{det_m['pct_dc']:.1f}%"],
                        textposition="outside",
                    )
                )
                fig_bar.update_layout(
                    font=dict(family=FONT_STACK, size=11, color="#1e293b"),
                    yaxis_title="成分占比 (%)",
                    yaxis_range=[0, 124],
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    height=265,
                    margin=dict(t=22, b=28, l=52, r=16),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

                M_df = pd.DataFrame(
                    np.round(det_m["M_norm"], 4),
                    index=["X", "Y", "Z"],
                    columns=["X", "Y", "Z"],
                )
                st.caption("归一化对称矩张量 M（3×3）")
                st.dataframe(M_df, use_container_width=True)

    # ============================== Unified CSV Export ==============================
    with st.container(border=True):
        _card_header("📥 一键导出多方法综合反演结果表 (CSV)", "汇总贝叶斯 3D、NonLinLoc、HypoDD 与 SiGMA 全矩张量结果，可直接用于课程报告与论文制图")
        export_df = pd.DataFrame(
            {
                "event_id": np.arange(n_ev),
                "source_file": dataset["source_files"],
                "event_time_s": np.round(dataset["event_times"], 6),
                "bayes_x_mm": np.round(bayes_res["locs_map"][:, 0], 2),
                "bayes_y_mm": np.round(bayes_res["locs_map"][:, 1], 2),
                "bayes_z_mm": np.round(bayes_res["locs_map"][:, 2], 2),
                "bayes_vp_kms": np.round(bayes_res["vp_maps"], 3),
                "bayes_rms_us": np.round(bayes_res["rms_us"], 3),
                "nll_x_mm": np.round(nll_res["locs_ml"][:, 0], 2),
                "nll_y_mm": np.round(nll_res["locs_ml"][:, 1], 2),
                "nll_z_mm": np.round(nll_res["locs_ml"][:, 2], 2),
                "nll_rms_us": np.round(nll_res["rms_us"], 3),
                "hypodd_x_mm": np.round(dd_res["reloc_locs"][:, 0], 2),
                "hypodd_y_mm": np.round(dd_res["reloc_locs"][:, 1], 2),
                "hypodd_z_mm": np.round(dd_res["reloc_locs"][:, 2], 2),
                "sigma_ohtsu_X_pct": np.round(sigma_res["ohtsu_X"], 1),
                "sigma_pct_iso": np.round(sigma_res["pct_iso"], 1),
                "sigma_pct_clvd": np.round(sigma_res["pct_clvd"], 1),
                "sigma_pct_dc": np.round(sigma_res["pct_dc"], 1),
                "sigma_crack_type": sigma_res["crack_types"],
                "hudson_u": np.round(sigma_res["hudson_u"], 3),
                "hudson_v": np.round(sigma_res["hudson_v"], 3),
            }
        )
        st.dataframe(export_df.head(12), use_container_width=True, hide_index=True)
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ 下载完整综合反演结果 (.csv)",
            data=csv_bytes,
            file_name="coal_ae_multi_method_inversion_results.csv",
            mime="text/csv",
        )
