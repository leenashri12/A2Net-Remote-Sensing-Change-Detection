import os
import sys
import time
import io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import cv2
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from models.model import BaseNet

# Page configuration
st.set_page_config(
    page_title="A2Net | Bitemporal Remote Sensing Change Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Attractive Modern Light Theme Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* App background */
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    
    /* Header hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 50%, #2563eb 100%);
        border-radius: 16px;
        padding: 28px 32px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }
    .hero-tag {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        backdrop-filter: blur(8px);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 10px;
        border: 1px solid rgba(255, 255, 255, 0.25);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 8px;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #e2e8f0;
        font-weight: 400;
        max-width: 900px;
        line-height: 1.5;
    }
    
    /* Modern Light KPI Metric Cards */
    .metric-card-1 {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }
    .metric-card-2 {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #7c3aed;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }
    .metric-card-3 {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #059669;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }
    .metric-card-4 {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #d97706;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }
    
    .metric-val {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0f172a;
        margin: 4px 0;
    }
    .metric-lbl {
        font-size: 0.8rem;
        color: #64748b;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .metric-sub {
        font-size: 0.85rem;
        color: #475569;
        font-weight: 500;
    }
    
    /* Content cards */
    .ui-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
        margin-bottom: 20px;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        background: #ffffff;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.95rem;
        color: #475569;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: #eff6ff !important;
        color: #2563eb !important;
        font-weight: 700 !important;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 10px 24px;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2);
    }
    
    /* Universal Selectbox & Input Contrast */
    .stSelectbox [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
    }
    .stSelectbox [data-baseweb="select"] span {
        color: #0f172a !important;
    }
    div[data-baseweb="popover"] div {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    div[data-baseweb="popover"] li {
        color: #0f172a !important;
    }
    div[data-baseweb="popover"] li:hover {
        background-color: #eff6ff !important;
    }
    
    /* File Uploader High-Contrast Light Styling */
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] .stWidgetLabel p,
    [data-testid="stFileUploader"] span {
        color: #0f172a !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #ffffff !important;
        border: 2px dashed #94a3b8 !important;
        border-radius: 12px !important;
        padding: 18px 24px !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #2563eb !important;
        background-color: #f8fafc !important;
    }
    [data-testid="stFileUploader"] section p,
    [data-testid="stFileUploader"] section span,
    [data-testid="stFileUploader"] section div {
        color: #1e293b !important;
        font-weight: 500 !important;
    }
    [data-testid="stFileUploader"] section small {
        color: #64748b !important;
        font-weight: 400 !important;
    }
    [data-testid="stFileUploader"] section button {
        background-color: #eff6ff !important;
        color: #2563eb !important;
        border: 1px solid #2563eb !important;
        border-radius: 8px !important;
        padding: 6px 18px !important;
        font-weight: 700 !important;
        box-shadow: 0 1px 3px rgba(37, 99, 235, 0.12) !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stFileUploader"] section button:hover {
        background-color: #2563eb !important;
        color: #ffffff !important;
    }
    [data-testid="stFileUploader"] section button * {
        color: inherit !important;
    }
    
    /* Comprehensive Sidebar Light Theme Enforcement */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0 !important;
    }
    [data-testid="stSidebar"] * {
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] .stWidgetLabel p {
        color: #0f172a !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] div {
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
    }
    [data-testid="stSidebar"] .stSelectbox svg {
        fill: #0f172a !important;
    }
    [data-testid="stSidebar"] input {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button {
        background-color: #f1f5f9 !important;
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMin"], 
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] {
        color: #64748b !important;
    }
    
    /* Image containers */
    img {
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)

# Dataset Profiles & Model Paths
WEIGHT_PROFILES = {
    "LEVIR-CD (Urban & Buildings)": {
        "path": "results_LEVIR_iter_40000_lr_0.0005/best_model.pth",
        "gsd": 0.50
    },
    "BCDD (High-Res Architectural)": {
        "path": "results_BCDD_iter_40000_lr_0.0005/best_model.pth",
        "gsd": 0.075
    },
    "SYSU-CD (Dense Urban & Landcover)": {
        "path": "results_SYSU_iter_40000_lr_0.0005/best_model.pth",
        "gsd": 0.50
    }
}

# Clean benchmark presets
BENCHMARK_PRESETS = {
    "LEVIR-CD: Urban Expansion": {
        "path_a": "d:/projects/btp2/Levir_256_patches/test/A/test_1_3.png",
        "path_b": "d:/projects/btp2/Levir_256_patches/test/B/test_1_3.png",
        "profile": "LEVIR-CD (Urban & Buildings)"
    },
    "LEVIR-CD: Residential Block": {
        "path_a": "d:/projects/btp2/Levir_256_patches/test/A/test_2_2.png",
        "path_b": "d:/projects/btp2/Levir_256_patches/test/B/test_2_2.png",
        "profile": "LEVIR-CD (Urban & Buildings)"
    },
    "BCDD: High-Res Architectural Change": {
        "path_a": "d:/projects/btp2/BCDD/test/A/7430.png",
        "path_b": "d:/projects/btp2/BCDD/test/B/7430.png",
        "profile": "BCDD (High-Res Architectural)"
    },
    "SYSU-CD: Vegetation & Urban Change": {
        "path_a": "d:/projects/btp2/SYSU-CD/test/A/00019.png",
        "path_b": "d:/projects/btp2/SYSU-CD/test/B/00019.png",
        "profile": "SYSU-CD (Dense Urban & Landcover)"
    }
}

# Initialize session state keys
if "active_profile" not in st.session_state:
    st.session_state["active_profile"] = "LEVIR-CD (Urban & Buildings)"
if "upload_run_triggered" not in st.session_state:
    st.session_state["upload_run_triggered"] = False
if "upload_prob_cache" not in st.session_state:
    st.session_state["upload_prob_cache"] = None
if "upload_meta_cache" not in st.session_state:
    st.session_state["upload_meta_cache"] = {}

if "benchmark_run_triggered" not in st.session_state:
    st.session_state["benchmark_run_triggered"] = False
if "benchmark_prob_cache" not in st.session_state:
    st.session_state["benchmark_prob_cache"] = None
if "benchmark_meta_cache" not in st.session_state:
    st.session_state["benchmark_meta_cache"] = {}

# Model loader with caching
@st.cache_resource
def load_model(weights_rel_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BaseNet(3, 1)
    
    candidate_paths = [
        weights_rel_path,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), weights_rel_path),
        os.path.join("d:/projects/btp2/A2Net", weights_rel_path)
    ]
    
    found_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            found_path = p
            break
            
    if found_path is not None:
        try:
            checkpoint = torch.load(found_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(found_path, map_location=device)
        state = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        model.load_state_dict(state)
        model.to(device).eval()
        return model, device, found_path
    return None, device, None

def preprocess_pair(img1_rgb, img2_rgb, device):
    """Normalize and construct A2Net input tensors for a 256x256 patch."""
    if img1_rgb.shape[:2] != (256, 256):
        img1_resized = cv2.resize(img1_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    else:
        img1_resized = img1_rgb
        
    if img2_rgb.shape[:2] != (256, 256):
        img2_resized = cv2.resize(img2_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    else:
        img2_resized = img2_rgb
    
    img1_bgr = cv2.cvtColor(img1_resized, cv2.COLOR_RGB2BGR)
    img2_bgr = cv2.cvtColor(img2_resized, cv2.COLOR_RGB2BGR)
    
    mean = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]
    std = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
    
    concat = np.concatenate([img1_bgr, img2_bgr], axis=2).astype(np.float32) / 255.0
    for i in range(6):
        concat[:, :, i] = (concat[:, :, i] - mean[i]) / std[i]
    concat = concat[:, :, ::-1].copy()
    tensor_in = torch.from_numpy(concat.transpose((2, 0, 1))).unsqueeze(0).float().to(device)
    return tensor_in[:, 0:3], tensor_in[:, 3:6]

def run_satellite_inference(img1_rgb, img2_rgb, model, device, progress_placeholder=None):
    """
    Executes change detection. If image is 256x256, runs single forward pass.
    If image is high-resolution (e.g. 512x512, 1024x1024), automatically executes
    tiled sliding-window inference at native resolution to prevent building scale distortion.
    """
    h, w = img1_rgb.shape[:2]
    patch_size = 256
    
    if h == patch_size and w == patch_size:
        pre_t, post_t = preprocess_pair(img1_rgb, img2_rgb, device)
        with torch.no_grad():
            mask_p2, _, _, _ = model(pre_t, post_t)
            prob_map = mask_p2[0, 0].cpu().numpy()
        return prob_map, 1
        
    pad_h = (patch_size - (h % patch_size)) % patch_size
    pad_w = (patch_size - (w % patch_size)) % patch_size
    
    p1 = cv2.copyMakeBorder(img1_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h or pad_w) else img1_rgb
    p2 = cv2.copyMakeBorder(img2_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h or pad_w) else img2_rgb
    
    ph, pw = p1.shape[:2]
    prob_full = np.zeros((ph, pw), dtype=np.float32)
    
    y_steps = list(range(0, ph, patch_size))
    x_steps = list(range(0, pw, patch_size))
    total_tiles = len(y_steps) * len(x_steps)
    tile_count = 0
    
    for y in y_steps:
        for x in x_steps:
            c1 = p1[y:y+patch_size, x:x+patch_size]
            c2 = p2[y:y+patch_size, x:x+patch_size]
            pre_t, post_t = preprocess_pair(c1, c2, device)
            with torch.no_grad():
                out, _, _, _ = model(pre_t, post_t)
                prob_full[y:y+patch_size, x:x+patch_size] = out[0, 0].cpu().numpy()
            tile_count += 1
            if progress_placeholder is not None:
                progress_placeholder.progress(tile_count / total_tiles, text=f"Processing Tile {tile_count}/{total_tiles} ({w}x{h} px)...")
                
    return prob_full[:h, :w], total_tiles

# Sidebar Controls
st.sidebar.markdown("""
<div style="padding: 10px 0 15px 0;">
    <span style="font-size: 1.25rem; font-weight: 800; color: #1e3a8a;">🛰️ System Controls</span>
    <div style="font-size: 0.8rem; color: #64748b;">A2Net Model Parameters</div>
</div>
""", unsafe_allow_html=True)

profile_options = list(WEIGHT_PROFILES.keys())
current_idx = profile_options.index(st.session_state["active_profile"]) if st.session_state["active_profile"] in profile_options else 0

selected_profile = st.sidebar.selectbox(
    "Active Model Weights Profile",
    profile_options,
    index=current_idx,
    help="Select neural network weights calibrated for target sensor resolution."
)

if selected_profile != st.session_state["active_profile"]:
    st.session_state["active_profile"] = selected_profile
    st.session_state["upload_prob_cache"] = None
    st.session_state["benchmark_prob_cache"] = None

profile_info = WEIGHT_PROFILES[st.session_state["active_profile"]]
model_rel_path = profile_info["path"]
default_gsd = profile_info["gsd"]

st.sidebar.markdown(f"""
<div style="background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #2563eb; border-radius: 8px; padding: 10px 12px; margin-top: 10px; font-size: 0.82rem; color: #1e40af; line-height: 1.45;">
    ⚙️ <strong>Tip:</strong> Make sure to change the model weights above according to the dataset or image type you are testing!
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("<div style='font-size:0.9rem; font-weight:700; color:#1e293b; margin-bottom:8px;'>📐 Metrology Calibration</div>", unsafe_allow_html=True)

resolution = st.sidebar.number_input(
    "Ground Spatial Resolution (m/px)",
    min_value=0.01,
    max_value=10.0,
    value=float(default_gsd),
    step=0.05,
    help="Size in meters represented by each pixel. Used to calculate real-world area in m² and hectares."
)

threshold = st.sidebar.slider(
    "Confidence Decision Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Pixels with change probability exceeding this value are classified as changed."
)

min_building_pixels = st.sidebar.slider(
    "Noise Suppression Filter (Min Pixels)",
    min_value=1,
    max_value=150,
    value=15,
    step=5,
    help="Suppresses small noisy false positive clusters smaller than this pixel area."
)



# Top Hero Banner
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">A2Net: Bitemporal Remote Sensing Change Detection</div>
    <div class="hero-subtitle">
        Automated architectural and environmental change mapping using deep attention aggregation networks. 
        Detect new construction, monitor landscape evolution, and extract quantitative geospatial metrics.
    </div>
</div>
""", unsafe_allow_html=True)

# Function to render full analytics and visual panels
def render_analysis_view(img1_rgb, img2_rgb, prob_map_orig, num_tiles, latency_ms, source_label, mode_prefix):
    orig_h, orig_w = img1_rgb.shape[:2]
    
    # Thresholding & connected components
    raw_mask = (prob_map_orig > threshold).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((raw_mask > 0).astype(np.uint8))
    
    clean_mask = np.zeros_like(raw_mask)
    pixel_area_m2 = resolution * resolution
    building_list = []
    
    for label_id in range(1, num_labels):
        area_pixels = stats[label_id, cv2.CC_STAT_AREA]
        if area_pixels >= min_building_pixels:
            clean_mask[labels == label_id] = 255
            b_area_m2 = area_pixels * pixel_area_m2
            cx, cy = centroids[label_id]
            building_list.append({
                'Structure ID': f"#{len(building_list) + 1}",
                'Centroid X (px)': int(round(cx)),
                'Centroid Y (px)': int(round(cy)),
                'Area (m²)': round(b_area_m2, 2),
                'Footprint (px)': int(area_pixels)
            })
            
    changed_pixels = np.count_nonzero(clean_mask)
    total_pixels = orig_h * orig_w
    total_changed_m2 = changed_pixels * pixel_area_m2
    percent_growth = (changed_pixels / total_pixels) * 100.0
    
    st.markdown(f"#### 📊 Geospatial Intelligence Report: `{source_label}`")
    
    # Metric cards row with modern pastel accent borders
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card-1">
            <div class="metric-lbl">Total Changed Area</div>
            <div class="metric-val">{total_changed_m2:,.1f} m²</div>
            <div class="metric-sub">{total_changed_m2 / 10000:.3f} hectares</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card-2">
            <div class="metric-lbl">Landscape Growth Rate</div>
            <div class="metric-val">{percent_growth:.2f}%</div>
            <div class="metric-sub">{changed_pixels:,} changed pixels</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card-3">
            <div class="metric-lbl">Identified Structures</div>
            <div class="metric-val">{len(building_list)}</div>
            <div class="metric-sub">Filter: ≥ {min_building_pixels} px</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card-4">
            <div class="metric-lbl">Inference Latency</div>
            <div class="metric-val">{latency_ms:.1f} ms</div>
            <div class="metric-sub">{num_tiles} tile{'s' if num_tiles > 1 else ''} ({orig_w}×{orig_h} px)</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Result Panels
    res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs([
        "🖼️ Multi-Modal Visual Inspection",
        "🔥 Continuous Confidence Heatmap",
        "📋 Building Metrology Breakdown",
        "💾 Export Data Center"
    ])
    
    # Prepare annotated overlay image
    annotated_overlay = img2_rgb.copy()
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    red_layer = np.zeros_like(img2_rgb)
    red_layer[clean_mask > 0] = [239, 68, 68]
    annotated_overlay = cv2.addWeighted(red_layer, 0.45, annotated_overlay, 0.55, 0)
    cv2.drawContours(annotated_overlay, contours, -1, (255, 235, 59), 2)
    
    for i, b in enumerate(building_list[:15]):
        cx = b['Centroid X (px)']
        cy = b['Centroid Y (px)']
        cv2.circle(annotated_overlay, (cx, cy), 3, (255, 255, 255), -1)
        cv2.putText(annotated_overlay, b['Structure ID'], (cx + 5, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
                    
    with res_tab1:
        st.markdown("##### 4-Panel Synchronized Change Mapping")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(img1_rgb, caption="1. Time 1 (Before Change)", use_container_width=True)
        with c2:
            st.image(img2_rgb, caption="2. Time 2 (After Change)", use_container_width=True)
        with c3:
            st.image(clean_mask, caption=f"3. Binary Change Mask (Thresh > {threshold})", use_container_width=True)
        with c4:
            st.image(annotated_overlay, caption="4. Vector Overlay (#IDs & Contours)", use_container_width=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### 🎚️ Dynamic Mask Blend & Transparency Control")
        alpha = st.slider(
            "Adjust Mask Highlight Intensity Over Time 2 Satellite Photo",
            0.0, 1.0, 0.45, 0.05,
            key=f"{mode_prefix}_transparency_slider"
        )
        blended = img2_rgb.copy()
        mask_color = np.zeros_like(img2_rgb)
        mask_color[clean_mask > 0] = [255, 50, 50]
        blended = cv2.addWeighted(mask_color, alpha, blended, 1.0 - alpha * 0.5, 0)
        cv2.drawContours(blended, contours, -1, (255, 255, 0), 2)
        st.image(blended, caption="Custom Dynamic Blend Overlay", use_container_width=True)

    with res_tab2:
        col_h1, col_h2 = st.columns([3, 2])
        with col_h1:
            fig, ax = plt.subplots(figsize=(7, 7), facecolor='#ffffff')
            ax.set_facecolor('#ffffff')
            im = ax.imshow(prob_map_orig, cmap='inferno', vmin=0.0, vmax=1.0)
            ax.set_title("A2Net Continuous Soft Probability Heatmap", fontsize=12, fontweight='bold', pad=12, color='#0f172a')
            ax.axis('off')
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Change Probability / Confidence", rotation=270, labelpad=15, fontsize=10, color='#334155')
            cbar.ax.yaxis.set_tick_params(color='#64748b')
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#334155')
            st.pyplot(fig)
            plt.close()
            
        with col_h2:
            st.markdown("""
            <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.03);">
                <h4 style="color: #1e3a8a; margin-top: 0;">Interpreting Confidence Heatmaps</h4>
                <ul style="color: #334155; font-size: 0.92rem; line-height: 1.6;">
                    <li><strong style="color: #d97706;">Bright Yellow / White (≥ 0.85):</strong> High model certainty of genuine physical change (new building rooftops, land clearing).</li>
                    <li><strong style="color: #dc2626;">Red / Orange (0.50 – 0.80):</strong> Moderate certainty structural transitions and perimeter zones.</li>
                    <li><strong style="color: #475569;">Deep Violet / Black (< 0.30):</strong> Invariant ground truth, shadows, and seasonal foliage variation suppressed by A2Net's attention mechanism.</li>
                </ul>
                <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 12px; border-radius: 4px; font-size: 0.85rem; color: #1e40af; margin-top: 15px;">
                    <strong>Academic Significance:</strong> Unlike baseline models producing fixed binary cuts, A2Net preserves continuous probabilities for calibrated spatial decision-making.
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    with res_tab3:
        st.markdown("##### Detected Building Structures & Parcel Metrology")
        if building_list:
            df = pd.DataFrame(building_list)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                st.markdown(f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; text-align:center;'><span style='color:#64748b; font-size:0.8rem;'>MEAN STRUCTURE SIZE</span><br><strong style='font-size:1.2rem; color:#0f172a;'>{df['Area (m²)'].mean():.2f} m²</strong></div>", unsafe_allow_html=True)
            with col_s2:
                st.markdown(f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; text-align:center;'><span style='color:#64748b; font-size:0.8rem;'>MAX STRUCTURE SIZE</span><br><strong style='font-size:1.2rem; color:#0f172a;'>{df['Area (m²)'].max():.2f} m² ({df.loc[df['Area (m²)'].idxmax()]['Structure ID']})</strong></div>", unsafe_allow_html=True)
            with col_s3:
                st.markdown(f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; text-align:center;'><span style='color:#64748b; font-size:0.8rem;'>MIN STRUCTURE SIZE</span><br><strong style='font-size:1.2rem; color:#0f172a;'>{df['Area (m²)'].min():.2f} m² ({df.loc[df['Area (m²)'].idxmin()]['Structure ID']})</strong></div>", unsafe_allow_html=True)
        else:
            st.info("No structural changes detected matching the current threshold and noise suppression filter.")
            
    with res_tab4:
        st.markdown("##### 💾 Export Geospatial Results")
        col_d1, col_d2, col_d3 = st.columns(3)
        
        with col_d1:
            mask_pil = Image.fromarray(clean_mask)
            buf_mask = io.BytesIO()
            mask_pil.save(buf_mask, format="PNG")
            st.download_button(
                label="📥 Download Binary Mask (PNG)",
                data=buf_mask.getvalue(),
                file_name=f"{mode_prefix}_change_mask.png",
                mime="image/png",
                key=f"{mode_prefix}_dl_mask",
                use_container_width=True
            )
            
        with col_d2:
            overlay_pil = Image.fromarray(annotated_overlay)
            buf_overlay = io.BytesIO()
            overlay_pil.save(buf_overlay, format="PNG")
            st.download_button(
                label="📥 Download Vector Overlay (PNG)",
                data=buf_overlay.getvalue(),
                file_name=f"{mode_prefix}_annotated_overlay.png",
                mime="image/png",
                key=f"{mode_prefix}_dl_overlay",
                use_container_width=True
            )
            
        with col_d3:
            if building_list:
                csv_data = pd.DataFrame(building_list).to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Metrology Table (CSV)",
                    data=csv_data,
                    file_name=f"{mode_prefix}_structure_metrics.csv",
                    mime="text/csv",
                    key=f"{mode_prefix}_dl_csv",
                    use_container_width=True
                )

# Mode Selector Tabs
tab_upload, tab_benchmark = st.tabs(["📤 Upload Before & After Images", "🧪 Load Benchmark Demo Examples"])

# ----------------- TAB 1: USER UPLOADS ONLY -----------------
with tab_upload:
    st.markdown("""
    <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; margin-bottom: 20px;">
        <h4 style="margin-top: 0; color: #1e3a8a;">📤 Upload Custom Satellite Pair</h4>
        <p style="color: #64748b; font-size: 0.92rem; margin-bottom: 8px;">
            Upload pre-change (Time 1) and post-change (Time 2) imagery. Only your uploaded files and their results will appear here.
        </p>
        <div style="background: #f0fdf4; border: 1px solid #bbf7d0; border-left: 4px solid #16a34a; border-radius: 8px; padding: 10px 14px; font-size: 0.85rem; color: #166534; margin-top: 12px;">
            ⚙️ <strong>Model Weights Reminder:</strong> Make sure to change the model weights in the left sidebar according to the dataset or scene type you upload (<strong>LEVIR-CD</strong> for suburban houses, <strong>BCDD</strong> for sharp building outlines, or <strong>SYSU-CD</strong> for complex urban and vegetation changes).
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        file1 = st.file_uploader(
            "Upload Time 1 (Before Change)",
            type=["png", "jpg", "jpeg", "tif", "bmp"],
            key="user_upload_file_1"
        )
    with col_u2:
        file2 = st.file_uploader(
            "Upload Time 2 (After Change)",
            type=["png", "jpg", "jpeg", "tif", "bmp"],
            key="user_upload_file_2"
        )
        
    if file1 is not None and file2 is not None:
        up_img1 = np.array(Image.open(file1).convert("RGB"))
        up_img2 = np.array(Image.open(file2).convert("RGB"))
        
        # Ensure compatible dimensions
        h1, w1 = up_img1.shape[:2]
        h2, w2 = up_img2.shape[:2]
        if (h1, w1) != (h2, w2):
            st.warning(f"Note: Uploaded images had different dimensions ({w1}x{h1} vs {w2}x{h2}). Time 2 was automatically aligned to Time 1.")
            up_img2 = cv2.resize(up_img2, (w1, h1), interpolation=cv2.INTER_CUBIC)
            
        # Display side-by-side previews of ONLY the uploaded images
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### 📷 Uploaded Imagery Preview")
        prev1, prev2 = st.columns(2)
        with prev1:
            st.image(up_img1, caption=f"Time 1: {file1.name} ({w1}×{h1} px)", use_container_width=True)
        with prev2:
            st.image(up_img2, caption=f"Time 2: {file2.name} ({w1}×{h1} px)", use_container_width=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        btn_detect = st.button("🚀 Run Change Detection", type="primary", key="btn_run_custom_upload", use_container_width=True)
        
        pair_id = f"{file1.name}_{file2.name}_{file1.size}_{file2.size}_{st.session_state['active_profile']}"
        
        if btn_detect or (st.session_state["upload_run_triggered"] and st.session_state["upload_meta_cache"].get("pair_id") == pair_id):
            st.session_state["upload_run_triggered"] = True
            
            if st.session_state["upload_prob_cache"] is None or st.session_state["upload_meta_cache"].get("pair_id") != pair_id:
                model, device, _ = load_model(model_rel_path)
                if model is None:
                    st.error(f"Checkpoint not found for '{st.session_state['active_profile']}'.")
                    st.stop()
                    
                t_start = time.time()
                prog_bar = st.progress(0, text="Initializing A2Net inference...") if (h1 > 256 or w1 > 256) else None
                with st.spinner(f"Analyzing changes via A2Net ({st.session_state['active_profile']})..."):
                    prob_map, num_tiles = run_satellite_inference(up_img1, up_img2, model, device, prog_bar)
                if prog_bar is not None:
                    prog_bar.empty()
                lat_ms = (time.time() - t_start) * 1000.0
                
                st.session_state["upload_prob_cache"] = prob_map
                st.session_state["upload_meta_cache"] = {
                    "pair_id": pair_id,
                    "tiles": num_tiles,
                    "latency": lat_ms
                }
                
            cached_prob = st.session_state["upload_prob_cache"]
            meta = st.session_state["upload_meta_cache"]
            
            st.markdown("<br>", unsafe_allow_html=True)
            render_analysis_view(
                up_img1, up_img2, cached_prob,
                meta["tiles"], meta["latency"],
                f"Custom: {file1.name} & {file2.name}",
                "custom_up"
            )
    else:
        st.info("👆 Please select and upload both **Time 1 (Before)** and **Time 2 (After)** images above, then click **Run Change Detection**.")

# ----------------- TAB 2: BENCHMARK DATASETS ONLY -----------------
with tab_benchmark:
    st.markdown("""
    <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; margin-bottom: 20px;">
        <h4 style="margin-top: 0; color: #1e3a8a;">🧪 Benchmark Test Scenarios</h4>
        <p style="color: #64748b; font-size: 0.92rem; margin-bottom: 0;">
            Select from standard international benchmark datasets (LEVIR-CD, BCDD, SYSU-CD) to test model performance.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    preset_keys = list(BENCHMARK_PRESETS.keys())
    chosen_preset = st.selectbox(
        "Choose Benchmark Pair",
        preset_keys,
        index=0,
        key="benchmark_preset_select"
    )
    
    btn_load_benchmark = st.button("⚡ Load Benchmark Dataset", type="primary", key="btn_load_benchmark", use_container_width=True)
    
    if btn_load_benchmark:
        info = BENCHMARK_PRESETS[chosen_preset]
        if os.path.exists(info["path_a"]) and os.path.exists(info["path_b"]):
            b_img1 = cv2.cvtColor(cv2.imread(info["path_a"]), cv2.COLOR_BGR2RGB)
            b_img2 = cv2.cvtColor(cv2.imread(info["path_b"]), cv2.COLOR_BGR2RGB)
            
            st.session_state["active_profile"] = info["profile"]
            
            model, device, _ = load_model(WEIGHT_PROFILES[info["profile"]]["path"])
            t_start = time.time()
            prob_map, num_tiles = run_satellite_inference(b_img1, b_img2, model, device)
            lat_ms = (time.time() - t_start) * 1000.0
            
            st.session_state["benchmark_run_triggered"] = True
            st.session_state["benchmark_prob_cache"] = prob_map
            st.session_state["benchmark_meta_cache"] = {
                "img1": b_img1,
                "img2": b_img2,
                "label": chosen_preset,
                "tiles": num_tiles,
                "latency": lat_ms
            }
            st.rerun()
        else:
            st.error(f"Sample paths not found at: {info['path_a']}")
            
    if st.session_state["benchmark_run_triggered"] and st.session_state["benchmark_prob_cache"] is not None:
        b_meta = st.session_state["benchmark_meta_cache"]
        st.markdown("<br>", unsafe_allow_html=True)
        render_analysis_view(
            b_meta["img1"], b_meta["img2"], st.session_state["benchmark_prob_cache"],
            b_meta["tiles"], b_meta["latency"],
            b_meta["label"],
            "bench"
        )
