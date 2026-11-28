import os
import io
import time
import base64
import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from models.model import BaseNet

app = FastAPI(title="A2Net Remote Sensing Change Detection Web App & API")

# Profiles
PROFILES = {
    "LEVIR-CD": {
        "path": "results_LEVIR_iter_40000_lr_0.0005/best_model.pth",
        "gsd": 0.50
    },
    "BCDD": {
        "path": "results_BCDD_iter_40000_lr_0.0005/best_model.pth",
        "gsd": 0.075
    },
    "SYSU-CD": {
        "path": "results_SYSU_iter_40000_lr_0.0005/best_model.pth",
        "gsd": 0.50
    }
}

BENCHMARK_PRESETS = {
    "levir_suburban": {
        "title": "LEVIR-CD: Suburban Expansion (test_77)",
        "file1": "samples/test/A/test_77_0512_0256.png",
        "file2": "samples/test/B/test_77_0512_0256.png",
        "profile": "LEVIR-CD",
        "resolution": 0.50,
        "desc": "Suburban woodlands converted into a new residential development with multiple building footprints."
    },
    "levir_residential": {
        "title": "LEVIR-CD: Residential Block (test_2)",
        "file1": "samples/test/A/test_2_0000_0000.png",
        "file2": "samples/test/B/test_2_0000_0000.png",
        "profile": "LEVIR-CD",
        "resolution": 0.50,
        "desc": "Residential community grid capturing structural housing changes."
    },
    "bcdd_building": {
        "title": "BCDD: High-Resolution Architectural Change (7430)",
        "file1": "samples/test/A/bcdd_7430.png",
        "file2": "samples/test/B/bcdd_7430.png",
        "profile": "BCDD",
        "resolution": 0.075,
        "desc": "Ultra-fine aerial photography (0.075 m/px GSD) capturing precise building geometry."
    },
    "sysu_urban": {
        "title": "SYSU-CD: Urban Landcover & Construction (00019)",
        "file1": "samples/test/A/sysu_00019.png",
        "file2": "samples/test/B/sysu_00019.png",
        "profile": "SYSU-CD",
        "resolution": 0.50,
        "desc": "Dense urban sector with extensive building developments and vegetation conversion."
    }
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
loaded_models = {}

def get_model(profile_key):
    if profile_key not in PROFILES:
        profile_key = "LEVIR-CD"
    if profile_key in loaded_models:
        return loaded_models[profile_key]
        
    p = PROFILES[profile_key]["path"]
    full_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), p) if not os.path.exists(p) else p
    model = BaseNet(3, 1)
    if os.path.exists(full_path):
        ckpt = torch.load(full_path, map_location=device, weights_only=False)
        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        model.load_state_dict(state)
        model.to(device).eval()
        loaded_models[profile_key] = model
        return model
    return None

def preprocess_pair(img1_rgb, img2_rgb):
    if img1_rgb.shape[:2] != (256, 256):
        img1_rgb = cv2.resize(img1_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    if img2_rgb.shape[:2] != (256, 256):
        img2_rgb = cv2.resize(img2_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        
    img1_bgr = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2BGR)
    img2_bgr = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2BGR)
    
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    
    t1 = (img1_bgr.astype(np.float32) - mean) / std
    t2 = (img2_bgr.astype(np.float32) - mean) / std
    
    t1 = torch.from_numpy(t1.transpose((2, 0, 1))).unsqueeze(0).to(device)
    t2 = torch.from_numpy(t2.transpose((2, 0, 1))).unsqueeze(0).to(device)
    return t1, t2

def run_tiled_inference(img1_rgb, img2_rgb, model, patch_size=256):
    h, w = img1_rgb.shape[:2]
    if h <= patch_size and w <= patch_size:
        t1, t2 = preprocess_pair(img1_rgb, img2_rgb)
        with torch.no_grad():
            out, _, _, _ = model(t1, t2)
            prob = out[0, 0].cpu().numpy()
        return cv2.resize(prob, (w, h)), 1
        
    pad_h = (patch_size - (h % patch_size)) % patch_size
    pad_w = (patch_size - (w % patch_size)) % patch_size
    p1 = cv2.copyMakeBorder(img1_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h or pad_w) else img1_rgb
    p2 = cv2.copyMakeBorder(img2_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h or pad_w) else img2_rgb
    ph, pw = p1.shape[:2]
    prob_full = np.zeros((ph, pw), dtype=np.float32)
    y_steps = list(range(0, ph, patch_size))
    x_steps = list(range(0, pw, patch_size))
    tile_count = 0
    for y in y_steps:
        for x in x_steps:
            c1 = p1[y:y+patch_size, x:x+patch_size]
            c2 = p2[y:y+patch_size, x:x+patch_size]
            pre_t, post_t = preprocess_pair(c1, c2)
            with torch.no_grad():
                out, _, _, _ = model(pre_t, post_t)
                prob_full[y:y+patch_size, x:x+patch_size] = out[0, 0].cpu().numpy()
            tile_count += 1
    return prob_full[:h, :w], tile_count

def mat_to_base64_png(bgr_or_gray):
    _, buffer = cv2.imencode('.png', bgr_or_gray)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"

def compute_metrics_and_artifacts(img1, img2, prob_map, threshold, resolution, latency_ms, num_tiles):
    h1, w1 = img1.shape[:2]
    raw_mask = (prob_map > threshold).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((raw_mask > 0).astype(np.uint8))
    
    clean_mask = np.zeros_like(raw_mask)
    pixel_area_m2 = resolution * resolution
    building_count = 0
    
    for lid in range(1, num_labels):
        area_px = stats[lid, cv2.CC_STAT_AREA]
        if area_px >= 15:
            clean_mask[labels == lid] = 255
            building_count += 1
            
    changed_pixels = int(np.count_nonzero(clean_mask))
    total_pixels = h1 * w1
    total_changed_m2 = float(changed_pixels * pixel_area_m2)
    growth_rate = float((changed_pixels / total_pixels) * 100.0) if total_pixels > 0 else 0.0
    
    annotated_overlay = img2.copy()
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    red_layer = np.zeros_like(img2)
    red_layer[clean_mask > 0] = [239, 68, 68]
    annotated_overlay = cv2.addWeighted(red_layer, 0.45, annotated_overlay, 0.55, 0)
    cv2.drawContours(annotated_overlay, contours, -1, (255, 235, 59), 2)
    
    return {
        "total_changed_m2": round(total_changed_m2, 2),
        "growth_rate": round(growth_rate, 2),
        "changed_pixels": changed_pixels,
        "num_structures": building_count,
        "latency_ms": round(latency_ms, 1),
        "tiles": num_tiles,
        "width": w1,
        "height": h1,
        "img1_b64": mat_to_base64_png(cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)),
        "img2_b64": mat_to_base64_png(cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)),
        "mask_b64": mat_to_base64_png(clean_mask),
        "overlay_b64": mat_to_base64_png(cv2.cvtColor(annotated_overlay, cv2.COLOR_RGB2BGR))
    }

def render_results_html(tag_id):
    return f"""
    <div id="results-{tag_id}" style="display: none; margin-top: 25px;">
        <div class="metrics-grid">
            <div class="m-card c1">
                <div class="m-lbl">Total Changed Area</div>
                <div class="m-val" id="m-area-{tag_id}">0.0 m²</div>
                <div class="m-sub" id="m-ha-{tag_id}">0.000 ha</div>
            </div>
            <div class="m-card c2">
                <div class="m-lbl">Landscape Change Rate</div>
                <div class="m-val" id="m-rate-{tag_id}">0.00%</div>
                <div class="m-sub" id="m-px-{tag_id}">0 px</div>
            </div>
            <div class="m-card c3">
                <div class="m-lbl">Identified Structures</div>
                <div class="m-val" id="m-structures-{tag_id}">0</div>
                <div class="m-sub">Noise filter: ≥ 15 px</div>
            </div>
            <div class="m-card c4">
                <div class="m-lbl">Inference Latency</div>
                <div class="m-val" id="m-latency-{tag_id}">0 ms</div>
                <div class="m-sub" id="m-tiles-{tag_id}">1 tile</div>
            </div>
        </div>

        <div class="card">
            <h3>🖼️ Multi-Modal Detection Outputs</h3>
            <div class="results-gallery">
                <div class="res-box">
                    <img id="out-t1-{tag_id}">
                    <span>1. Time 1 (Before)</span>
                </div>
                <div class="res-box">
                    <img id="out-t2-{tag_id}">
                    <span>2. Time 2 (After)</span>
                </div>
                <div class="res-box">
                    <img id="out-mask-{tag_id}">
                    <span>3. Binary Change Mask</span>
                </div>
                <div class="res-box">
                    <img id="out-overlay-{tag_id}">
                    <span>4. Vector Contour Overlay</span>
                </div>
            </div>
        </div>
    </div>
    """

# Single-Page Modern Web Interface
HTML_TEMPLATE = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>A2Net | Bitemporal Remote Sensing Change Detection</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --primary: #2563eb;
            --primary-hover: #1d4ed8;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --text-dark: #0f172a;
            --text-muted: #64748b;
            --border: #e2e8f0;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; }}
        body {{ background: var(--bg); color: var(--text-dark); padding: 30px 20px; line-height: 1.5; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        
        .hero {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 50%, #2563eb 100%);
            border-radius: 16px;
            padding: 28px 32px;
            color: #ffffff;
            margin-bottom: 22px;
            box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
        }}
        .hero h1 {{ font-size: 2rem; font-weight: 800; margin-bottom: 6px; }}
        .hero p {{ color: #e2e8f0; font-size: 0.95rem; }}
        
        /* Navigation Tabs */
        .tab-bar {{
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            background: #ffffff;
            padding: 8px;
            border-radius: 12px;
            border: 1px solid var(--border);
        }}
        .tab-btn {{
            flex: 1;
            padding: 12px 20px;
            border: none;
            background: transparent;
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-muted);
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
            text-align: center;
        }}
        .tab-btn.active {{
            background: #eff6ff;
            color: var(--primary);
            font-weight: 700;
            box-shadow: 0 2px 4px rgba(37, 99, 235, 0.1);
        }}
        
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
        
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
            margin-bottom: 20px;
        }}
        .card h3 {{ font-size: 1.15rem; color: #1e3a8a; margin-bottom: 15px; }}
        
        .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
        @media(max-width: 768px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
        
        .dropzone {{
            border: 2px dashed #cbd5e1;
            border-radius: 10px;
            padding: 24px;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
            margin-bottom: 12px;
            background: #f8fafc;
        }}
        .dropzone:hover {{ border-color: var(--primary); background: #eff6ff; }}
        .dropzone input {{ display: none; }}
        .preview-img {{ max-width: 100%; max-height: 220px; border-radius: 8px; display: none; margin-top: 10px; object-fit: contain; }}
        
        .preset-preview-box {{
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 16px;
            text-align: center;
        }}
        .preset-preview-box img {{ max-width: 100%; max-height: 220px; border-radius: 8px; margin-top: 8px; }}
        
        .controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 15px; }}
        label {{ font-size: 0.85rem; font-weight: 700; color: #334155; display: block; margin-bottom: 6px; }}
        select, input[type="number"], input[type="range"] {{
            width: 100%; padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; background: #fff; font-size: 0.9rem;
        }}
        
        .btn-detect {{
            width: 100%; background: var(--primary); color: #fff; border: none; border-radius: 10px;
            padding: 15px; font-size: 1.05rem; font-weight: 700; cursor: pointer; margin-top: 22px;
            transition: all 0.2s; box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25);
        }}
        .btn-detect:hover {{ background: var(--primary-hover); transform: translateY(-1px); }}
        .btn-detect:disabled {{ background: #94a3b8; cursor: not-allowed; }}
        
        .info-pill {{
            background: #eff6ff; border-left: 4px solid var(--primary); padding: 12px 16px;
            border-radius: 8px; font-size: 0.88rem; color: #1e3a8a; margin-bottom: 18px;
        }}
        
        /* Metric cards */
        .metrics-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 25px 0; }}
        @media(max-width: 900px) {{ .metrics-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
        .m-card {{
            background: #fff; border: 1px solid var(--border); border-radius: 12px; padding: 20px; text-align: center;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.04);
        }}
        .m-card.c1 {{ border-top: 4px solid #2563eb; }}
        .m-card.c2 {{ border-top: 4px solid #7c3aed; }}
        .m-card.c3 {{ border-top: 4px solid #059669; }}
        .m-card.c4 {{ border-top: 4px solid #d97706; }}
        .m-lbl {{ font-size: 0.78rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; }}
        .m-val {{ font-size: 1.7rem; font-weight: 800; color: var(--text-dark); margin: 6px 0; }}
        .m-sub {{ font-size: 0.82rem; color: #64748b; }}
        
        /* Image gallery */
        .results-gallery {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-top: 15px; }}
        @media(max-width: 900px) {{ .results-gallery {{ grid-template-columns: repeat(2, 1fr); }} }}
        .res-box {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }}
        .res-box img {{ width: 100%; border-radius: 8px; display: block; margin-bottom: 8px; border: 1px solid var(--border); }}
        .res-box span {{ font-size: 0.85rem; font-weight: 700; color: #334155; }}
        
        .loader {{ display: none; text-align: center; margin: 20px 0; font-weight: 600; color: var(--primary); }}
    </style>
</head>
<body>
<div class="container">
    <div class="hero">
        <h1>🛰️ A2Net: Bitemporal Remote Sensing Change Detection</h1>
        <p>Bitemporal aerial & satellite change detection with continuous confidence heatmaps and automated geospatial metrology.</p>
    </div>

    <!-- Mode Selector Tabs -->
    <div class="tab-bar">
        <button class="tab-btn active" id="tabBtn1" onclick="switchTab(1)">🧪 Load Benchmark Demo Presets</button>
        <button class="tab-btn" id="tabBtn2" onclick="switchTab(2)">📤 Upload Custom Image Pair</button>
    </div>

    <!-- TAB 1: BENCHMARK DATASETS -->
    <div class="tab-content active" id="tabContent1">
        <div class="card">
            <h3>🧪 Benchmark Dataset Presets (LEVIR-CD, BCDD, SYSU-CD)</h3>
            <div class="info-pill" id="presetDesc">
                Select a benchmark preset below to evaluate model performance without manual uploading.
            </div>

            <div style="margin-bottom: 18px;">
                <label>Choose Benchmark Scenario</label>
                <select id="presetSelect" onchange="onPresetChange()">
                    <option value="levir_suburban">LEVIR-CD: Suburban Expansion (test_77)</option>
                    <option value="levir_residential">LEVIR-CD: Residential Block (test_2)</option>
                    <option value="bcdd_building">BCDD: High-Resolution Architectural Change (7430)</option>
                    <option value="sysu_urban">SYSU-CD: Urban Landcover & Construction (00019)</option>
                </select>
            </div>

            <div class="grid-2">
                <div class="preset-preview-box">
                    <label>Time 1 (Before Change)</label>
                    <img id="presetImg1" src="" alt="Time 1">
                </div>
                <div class="preset-preview-box">
                    <label>Time 2 (After Change)</label>
                    <img id="presetImg2" src="" alt="Time 2">
                </div>
            </div>

            <div class="controls">
                <div>
                    <label>Model Profile</label>
                    <input type="text" id="presetProfile" readonly style="background: #f1f5f9; font-weight: 600;">
                </div>
                <div>
                    <label>Ground Resolution (GSD)</label>
                    <input type="text" id="presetGsd" readonly style="background: #f1f5f9; font-weight: 600;">
                </div>
                <div>
                    <label>Decision Threshold (<span id="th-val-preset">0.50</span>)</label>
                    <input type="range" id="thresholdPreset" min="0.1" max="0.95" step="0.05" value="0.5" oninput="document.getElementById('th-val-preset').innerText=this.value">
                </div>
            </div>

            <button class="btn-detect" id="btnRunPreset" onclick="runPresetDetection()">⚡ Run Change Detection</button>
            <div class="loader" id="loaderPreset">⏳ Analyzing benchmark imagery with A2Net...</div>
        </div>

        <!-- Dedicated Tab 1 Results Container -->
        {render_results_html("preset")}
    </div>

    <!-- TAB 2: USER UPLOAD -->
    <div class="tab-content" id="tabContent2">
        <div class="card">
            <h3>📤 Upload Custom Satellite Pair</h3>
            <div class="info-pill">
                Upload your own pre-change (Time 1) and post-change (Time 2) satellite or drone imagery. High-resolution images are automatically analyzed with sliding-window tiled inference.
            </div>
            <div class="grid-2">
                <div>
                    <label>Time 1 (Before Change)</label>
                    <div class="dropzone" onclick="document.getElementById('file1').click()">
                        <span id="label1">📁 Click to choose Time 1 image</span>
                        <input type="file" id="file1" accept="image/*" onchange="previewFile(this, 'prev1', 'label1')">
                        <img id="prev1" class="preview-img">
                    </div>
                </div>
                <div>
                    <label>Time 2 (After Change)</label>
                    <div class="dropzone" onclick="document.getElementById('file2').click()">
                        <span id="label2">📁 Click to choose Time 2 image</span>
                        <input type="file" id="file2" accept="image/*" onchange="previewFile(this, 'prev2', 'label2')">
                        <img id="prev2" class="preview-img">
                    </div>
                </div>
            </div>

            <div class="controls">
                <div>
                    <label>Active Model Weights Profile</label>
                    <select id="profile" onchange="updateUploadResolution()">
                        <option value="LEVIR-CD">LEVIR-CD (Urban & Buildings)</option>
                        <option value="BCDD">BCDD (High-Res Architectural)</option>
                        <option value="SYSU-CD">SYSU-CD (Dense Urban & Landcover)</option>
                    </select>
                </div>
                <div>
                    <label>Ground Spatial Resolution (m/px)</label>
                    <input type="number" id="resolution" value="0.50" step="0.05">
                </div>
                <div>
                    <label>Decision Threshold (<span id="th-val">0.50</span>)</label>
                    <input type="range" id="threshold" min="0.1" max="0.95" step="0.05" value="0.5" oninput="document.getElementById('th-val').innerText=this.value">
                </div>
            </div>

            <button class="btn-detect" id="btnRunUpload" onclick="runUploadDetection()">🚀 Run Change Detection</button>
            <div class="loader" id="loaderUpload">⏳ Executing A2Net inference across satellite tiles...</div>
        </div>

        <!-- Dedicated Tab 2 Results Container -->
        {render_results_html("upload")}
    </div>
</div>

<script>
    let presetsData = {{}};

    function switchTab(idx) {{
        document.getElementById('tabBtn1').classList.toggle('active', idx === 1);
        document.getElementById('tabBtn2').classList.toggle('active', idx === 2);
        document.getElementById('tabContent1').classList.toggle('active', idx === 1);
        document.getElementById('tabContent2').classList.toggle('active', idx === 2);
    }}

    async function initPresets() {{
        try {{
            const res = await fetch('/api/presets');
            presetsData = await res.json();
            onPresetChange();
        }} catch(e) {{
            console.error('Failed to load presets', e);
        }}
    }}

    function onPresetChange() {{
        // Reset Tab 1 results when user selects a different scenario
        const resBox = document.getElementById('results-preset');
        if (resBox) resBox.style.display = 'none';

        const key = document.getElementById('presetSelect').value;
        const p = presetsData[key];
        if (!p) return;
        document.getElementById('presetDesc').innerText = p.desc;
        document.getElementById('presetProfile').value = p.profile;
        document.getElementById('presetGsd').value = p.resolution + ' m/px';
        document.getElementById('presetImg1').src = p.img1_b64;
        document.getElementById('presetImg2').src = p.img2_b64;
    }}

    function previewFile(input, imgId, labelId) {{
        // Reset Tab 2 results when user selects a new image
        const resBox = document.getElementById('results-upload');
        if (resBox) resBox.style.display = 'none';

        if (input.files && input.files[0]) {{
            const reader = new FileReader();
            reader.onload = function(e) {{
                const img = document.getElementById(imgId);
                img.src = e.target.result;
                img.style.display = 'block';
                document.getElementById(labelId).innerText = input.files[0].name;
            }}
            reader.readAsDataURL(input.files[0]);
        }}
    }}

    function updateUploadResolution() {{
        const p = document.getElementById('profile').value;
        if (p === 'BCDD') document.getElementById('resolution').value = '0.075';
        else document.getElementById('resolution').value = '0.50';
    }}

    function displayResults(data, tagId) {{
        document.getElementById('m-area-' + tagId).innerText = data.total_changed_m2.toLocaleString() + ' m²';
        document.getElementById('m-ha-' + tagId).innerText = (data.total_changed_m2 / 10000).toFixed(3) + ' hectares';
        document.getElementById('m-rate-' + tagId).innerText = data.growth_rate.toFixed(2) + '%';
        document.getElementById('m-px-' + tagId).innerText = data.changed_pixels.toLocaleString() + ' px';
        document.getElementById('m-structures-' + tagId).innerText = data.num_structures;
        document.getElementById('m-latency-' + tagId).innerText = data.latency_ms.toFixed(1) + ' ms';
        document.getElementById('m-tiles-' + tagId).innerText = data.tiles + ' tile(s) (' + data.width + 'x' + data.height + ' px)';

        document.getElementById('out-t1-' + tagId).src = data.img1_b64;
        document.getElementById('out-t2-' + tagId).src = data.img2_b64;
        document.getElementById('out-mask-' + tagId).src = data.mask_b64;
        document.getElementById('out-overlay-' + tagId).src = data.overlay_b64;

        const resBox = document.getElementById('results-' + tagId);
        resBox.style.display = 'block';
        resBox.scrollIntoView({{ behavior: 'smooth' }});
    }}

    async function runPresetDetection() {{
        const key = document.getElementById('presetSelect').value;
        const th = document.getElementById('thresholdPreset').value;

        const formData = new FormData();
        formData.append('preset_key', key);
        formData.append('threshold', th);

        document.getElementById('loaderPreset').style.display = 'block';
        document.getElementById('btnRunPreset').disabled = true;

        try {{
            const res = await fetch('/predict_preset', {{ method: 'POST', body: formData }});
            const data = await res.json();
            if (data.error) {{
                alert('Error: ' + data.error);
                return;
            }}
            displayResults(data, 'preset');
        }} catch(err) {{
            alert('Preset inference failed: ' + err);
        }} finally {{
            document.getElementById('loaderPreset').style.display = 'none';
            document.getElementById('btnRunPreset').disabled = false;
        }}
    }}

    async function runUploadDetection() {{
        const f1 = document.getElementById('file1').files[0];
        const f2 = document.getElementById('file2').files[0];
        if (!f1 || !f2) {{
            alert('Please select both Time 1 and Time 2 images first.');
            return;
        }}

        const formData = new FormData();
        formData.append('file1', f1);
        formData.append('file2', f2);
        formData.append('profile', document.getElementById('profile').value);
        formData.append('resolution', document.getElementById('resolution').value);
        formData.append('threshold', document.getElementById('threshold').value);

        document.getElementById('loaderUpload').style.display = 'block';
        document.getElementById('btnRunUpload').disabled = true;

        try {{
            const res = await fetch('/predict', {{ method: 'POST', body: formData }});
            const data = await res.json();
            if (data.error) {{
                alert('Error: ' + data.error);
                return;
            }}
            displayResults(data, 'upload');
        }} catch (err) {{
            alert('Inference failed: ' + err);
        }} finally {{
            document.getElementById('loaderUpload').style.display = 'none';
            document.getElementById('btnRunUpload').disabled = false;
        }}
    }}

    window.onload = initPresets;
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=HTML_TEMPLATE)

@app.get("/api/presets")
def get_presets():
    res = {}
    for key, val in BENCHMARK_PRESETS.items():
        img1 = cv2.imread(val["file1"])
        img2 = cv2.imread(val["file2"])
        res[key] = {
            "title": val["title"],
            "profile": val["profile"],
            "resolution": val["resolution"],
            "desc": val["desc"],
            "img1_b64": mat_to_base64_png(img1) if img1 is not None else "",
            "img2_b64": mat_to_base64_png(img2) if img2 is not None else ""
        }
    return JSONResponse(content=res)

@app.post("/predict_preset")
async def predict_preset(
    preset_key: str = Form("levir_suburban"),
    threshold: float = Form(0.50)
):
    try:
        if preset_key not in BENCHMARK_PRESETS:
            return JSONResponse(status_code=400, content={"error": f"Unknown preset {preset_key}"})
            
        p = BENCHMARK_PRESETS[preset_key]
        img1_bgr = cv2.imread(p["file1"])
        img2_bgr = cv2.imread(p["file2"])
        
        if img1_bgr is None or img2_bgr is None:
            return JSONResponse(status_code=500, content={"error": f"Preset files could not be read: {p['file1']}"})
            
        img1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2RGB)
        
        model = get_model(p["profile"])
        if model is None:
            return JSONResponse(status_code=500, content={"error": f"Model profile {p['profile']} not found."})
            
        t0 = time.time()
        prob_map, num_tiles = run_tiled_inference(img1, img2, model)
        latency_ms = (time.time() - t0) * 1000.0
        
        results = compute_metrics_and_artifacts(
            img1, img2, prob_map, threshold, p["resolution"], latency_ms, num_tiles
        )
        return results
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/predict")
async def predict(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    profile: str = Form("LEVIR-CD"),
    resolution: float = Form(0.50),
    threshold: float = Form(0.50)
):
    try:
        content1 = await file1.read()
        content2 = await file2.read()
        
        img1_pil = Image.open(io.BytesIO(content1)).convert("RGB")
        img2_pil = Image.open(io.BytesIO(content2)).convert("RGB")
        
        img1 = np.array(img1_pil)
        img2 = np.array(img2_pil)
        
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        if (h1, w1) != (h2, w2):
            img2 = cv2.resize(img2, (w1, h1), interpolation=cv2.INTER_CUBIC)
            
        model = get_model(profile)
        if model is None:
            return JSONResponse(status_code=500, content={"error": f"Model profile {profile} not found."})
            
        t0 = time.time()
        prob_map, num_tiles = run_tiled_inference(img1, img2, model)
        latency_ms = (time.time() - t0) * 1000.0
        
        results = compute_metrics_and_artifacts(
            img1, img2, prob_map, threshold, resolution, latency_ms, num_tiles
        )
        return results
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
