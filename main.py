"""
🐟 Fish Species Classifier — Streamlit App
==========================================
Run with:  streamlit run fish_classifier_app.py

Place this file in the SAME folder as your saved checkpoint:
  fish_classifier_resnet50.pth  (or whichever model you trained)
"""

import time, warnings
warnings.filterwarnings("ignore")
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   #

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fish Species Classifier",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --emerald:   #00E5B4;
    --emerald-2: #00C9A7;
    --navy:      #050D1A;
    --card:      #0B1626;
    --card-2:    #0F1E33;
    --border:    rgba(0,229,180,0.12);
    --border-2:  rgba(255,255,255,0.06);
    --text:      #EEF6FF;
    --text-2:    #A8C4D8;
    --muted:     #5A7A96;
    --orange:    #FF7A45;
    --purple:    #7C5CFC;
    --gold:      #FFD166;
    --glow:      rgba(0,229,180,0.15);
}

@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 20px rgba(0,229,180,0.1); }
    50%       { box-shadow: 0 0 40px rgba(0,229,180,0.25); }
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes bar-grow {
    from { width: 0 !important; }
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--navy);
    color: var(--text);
}

/* ── Global bg ── */
.stApp {
    background: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(0,229,180,0.06) 0%, transparent 60%),
                radial-gradient(ellipse 60% 40% at 80% 80%, rgba(124,92,252,0.05) 0%, transparent 55%),
                var(--navy);
}

/* ── Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem; max-width: 1440px; }

/* ── Hide the tiny default collapsed control arrow ── */
[data-testid="collapsedControl"] { display: none !important; }

/* ══════════════════════════════════════════════
   HERO
══════════════════════════════════════════════ */
.hero {
    background: linear-gradient(135deg, #0B1626 0%, #0D2035 45%, #0B1626 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 3rem 3.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    animation: fadeInUp 0.5s ease;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60%;  right: -5%;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(0,229,180,0.10) 0%, transparent 65%);
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -40%; left: -5%;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(124,92,252,0.07) 0%, transparent 65%);
    pointer-events: none;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--emerald);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
    opacity: 0.85;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #FFFFFF 0%, var(--emerald) 60%, #00A589 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -1.5px;
    line-height: 1.05;
}
.hero-sub {
    font-size: 0.9rem;
    color: var(--text-2);
    margin-top: 0.9rem;
    font-weight: 400;
    letter-spacing: 0.01em;
}
.hero-tags {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 1.4rem;
}
.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(0,229,180,0.08);
    border: 1px solid rgba(0,229,180,0.2);
    color: var(--emerald-2);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    letter-spacing: 0.06em;
    font-weight: 500;
}
.hero-tag.purple {
    background: rgba(124,92,252,0.08);
    border-color: rgba(124,92,252,0.2);
    color: #A78BFA;
}

/* ══════════════════════════════════════════════
   METRIC CARDS
══════════════════════════════════════════════ */
.metric-card {
    background: var(--card);
    border: 1px solid var(--border-2);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.25s, transform 0.25s;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--emerald), var(--purple));
    opacity: 0.6;
}
.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--emerald);
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.7rem;
    color: var(--muted);
    margin-top: 0.25rem;
}

/* ══════════════════════════════════════════════
   RESULT CARD
══════════════════════════════════════════════ */
.result-card {
    background: linear-gradient(145deg, var(--card-2), var(--card));
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 2rem 2.25rem;
    margin-top: 1.5rem;
    animation: fadeInUp 0.4s ease;
    animation: pulse-glow 3s ease-in-out infinite;
}
.result-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.pred-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: #FFFFFF;
    text-transform: capitalize;
    letter-spacing: -0.8px;
    line-height: 1.1;
}
.pred-label span.highlight {
    background: linear-gradient(135deg, var(--emerald), #00A589);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.conf-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 1.1rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    margin-top: 0.75rem;
    letter-spacing: 0.03em;
}
.conf-high   { background: rgba(0,229,180,0.12); color: #00E5B4; border: 1px solid rgba(0,229,180,0.35); }
.conf-medium { background: rgba(255,209,102,0.1); color: #FFD166; border: 1px solid rgba(255,209,102,0.35); }
.conf-low    { background: rgba(255,122,69,0.1);  color: #FF7A45; border: 1px solid rgba(255,122,69,0.35); }

.latency-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-top: 1.1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
}
.latency-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 6px var(--emerald);
}

/* ══════════════════════════════════════════════
   TOP-K BARS
══════════════════════════════════════════════ */
.bars-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin: 1.75rem 0 0.9rem;
}
.bar-row { margin: 0.65rem 0; }
.bar-label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.3rem;
}
.bar-name {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    color: var(--text-2);
    font-weight: 500;
}
.bar-name.top { color: var(--emerald); font-weight: 600; }
.bar-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text);
    font-weight: 500;
}
.bar-track {
    height: 7px;
    background: rgba(255,255,255,0.05);
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
    animation: bar-grow 0.8s cubic-bezier(0.22,1,0.36,1) both;
}

/* ══════════════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════════════ */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ══════════════════════════════════════════════
   UPLOAD ZONE
══════════════════════════════════════════════ */
.upload-hint {
    font-size: 0.8rem;
    color: var(--muted);
    text-align: center;
    padding: 2.5rem 1.5rem;
    border: 1.5px dashed rgba(0,229,180,0.15);
    border-radius: 14px;
    margin-top: 1rem;
    background: rgba(0,229,180,0.02);
    line-height: 1.8;
}
.upload-hint .icon { font-size: 2rem; display: block; margin-bottom: 0.5rem; }
.upload-hint .formats { font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; color: var(--muted); letter-spacing: 0.08em; }

/* ══════════════════════════════════════════════
   EMPTY STATE
══════════════════════════════════════════════ */
.empty-state {
    height: 320px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: var(--card);
    border: 1px solid var(--border-2);
    border-radius: 18px;
    color: var(--muted);
    text-align: center;
    gap: 0.6rem;
}
.empty-icon { font-size: 2.5rem; opacity: 0.4; }
.empty-text { font-size: 0.82rem; line-height: 1.6; }

/* ══════════════════════════════════════════════
   IMAGE META
══════════════════════════════════════════════ */
.img-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    color: var(--muted);
    text-align: center;
    margin-top: 0.4rem;
    letter-spacing: 0.04em;
}

/* ══════════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1626 0%, #0A1422 100%);
    border-right: 1px solid var(--border-2);
}
section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.25rem; }

.sidebar-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--emerald);
    margin-bottom: 1.25rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.device-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
}
.device-gpu { background: rgba(0,229,180,0.1); color: var(--emerald); border: 1px solid rgba(0,229,180,0.25); }
.device-cpu { background: rgba(255,122,69,0.1); color: var(--orange);  border: 1px solid rgba(255,122,69,0.25); }

/* ══════════════════════════════════════════════
   STREAMLIT COMPONENT OVERRIDES
══════════════════════════════════════════════ */
.stButton > button {
    background: linear-gradient(135deg, var(--emerald), #00A589);
    color: #050D1A;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.5rem;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
    width: 100%;
    transition: opacity 0.2s, transform 0.15s;
    box-shadow: 0 4px 20px rgba(0,229,180,0.2);
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }
.stButton > button:active { transform: translateY(0); }

.stFileUploader { background: transparent !important; }
div[data-testid="stFileUploadDropzone"] {
    background: rgba(0,229,180,0.03) !important;
    border: 1.5px dashed rgba(0,229,180,0.18) !important;
    border-radius: 14px !important;
    transition: border-color 0.2s;
}
div[data-testid="stFileUploadDropzone"]:hover {
    border-color: rgba(0,229,180,0.35) !important;
}

/* Slider */
.stSlider [data-baseweb="slider"] { padding: 0.5rem 0; }
div[data-testid="stSlider"] > div > div > div { background: var(--emerald) !important; }

/* Select box */
div[data-baseweb="select"] > div {
    background: var(--card-2) !important;
    border: 1px solid var(--border-2) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}

/* Toggle */
div[data-testid="stToggle"] span[data-checked="true"] { background-color: var(--emerald) !important; }

/* Expander */
div[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--border-2) !important;
    border-radius: 14px !important;
}
div[data-testid="stExpander"] summary {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    color: var(--text) !important;
}

/* Dataframe */
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* Divider */
hr { border-color: var(--border-2); margin: 1.5rem 0; }

/* Spinner */
div[data-testid="stSpinner"] { color: var(--emerald) !important; }

/* Image captions */
div[data-testid="caption"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem !important;
    color: var(--muted) !important;
    text-align: center;
}

/* ══════════════════════════════════════════════
   GRADCAM SECTION
══════════════════════════════════════════════ */
.gradcam-note {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    padding: 0.6rem 1rem;
    background: rgba(0,229,180,0.05);
    border: 1px solid rgba(0,229,180,0.12);
    border-radius: 10px;
    margin-top: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
}

/* ══════════════════════════════════════════════
   FOOTER
══════════════════════════════════════════════ */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.06em;
    border-top: 1px solid var(--border-2);
    margin-top: 2rem;
}
.footer span { color: var(--emerald); }
</style>
""", unsafe_allow_html=True)

# ── Floating sidebar toggle button (JS-injected) ───────────────────────────────
st.components.v1.html("""
<style>
  #sidebar-fab {
    position: fixed;
    top: 50%;
    left: 0;
    transform: translateY(-50%);
    z-index: 99999;
    width: 32px;
    height: 68px;
    background: linear-gradient(180deg, #0F1E33, #0B1626);
    border: 1px solid rgba(0,229,180,0.30);
    border-left: none;
    border-radius: 0 12px 12px 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    box-shadow: 3px 0 20px rgba(0,229,180,0.15);
    transition: width 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    gap: 4px;
  }
  #sidebar-fab:hover {
    width: 40px;
    box-shadow: 3px 0 28px rgba(0,229,180,0.30);
    border-color: rgba(0,229,180,0.55);
  }
  #sidebar-fab svg {
    transition: transform 0.3s ease;
  }
  #sidebar-fab .fab-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0;
    color: #00E5B4;
    letter-spacing: 0.08em;
    writing-mode: vertical-rl;
    white-space: nowrap;
    transition: font-size 0.2s;
    overflow: hidden;
  }
  #sidebar-fab:hover .fab-label {
    font-size: 0.58rem;
  }
</style>

<div id="sidebar-fab" title="Toggle sidebar">
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#00E5B4" stroke-width="2.5" stroke-linecap="round">
    <line x1="3" y1="6"  x2="21" y2="6"/>
    <line x1="3" y1="12" x2="21" y2="12"/>
    <line x1="3" y1="18" x2="21" y2="18"/>
  </svg>
  <span class="fab-label">MENU</span>
</div>

<script>
  const fab = document.getElementById('sidebar-fab');
  fab.addEventListener('click', function() {
    // Try the collapsed control button first (sidebar is closed)
    const collapsed = window.parent.document.querySelector('[data-testid="collapsedControl"] button');
    if (collapsed) { collapsed.click(); return; }

    // Try the sidebar close button (sidebar is open)
    const expanded = window.parent.document.querySelector('[data-testid="baseButton-headerNoPadding"]');
    if (expanded) { expanded.click(); return; }

    // Fallback: any button inside the sidebar header
    const fallback = window.parent.document.querySelector('section[data-testid="stSidebar"] button');
    if (fallback) { fallback.click(); }
  });
</script>
""", height=0)
# ── Constants ──────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMG_SIZE      = 224
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FISH_EMOJI = {
    "rui": "🐟", "katla": "🐠", "pangash": "🐡", "tilapia": "🐟",
    "hilsa": "🐠", "silver carp": "🐡", "grass carp": "🐟",
    "mrigal": "🐠", "rohu": "🐟", "common carp": "🐡",
}

# ── Model builder (mirrors training code) ─────────────────────────────────────
def build_model(name: str, num_classes: int):
    if name == "resnet50":
        model = models.resnet50(weights=None)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(in_f, 512),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_classes)
        )
    elif name == "mobilenetv2":
        model = models.mobilenet_v2(weights=None)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(in_f, 256),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )
    elif name == "efficientnetb0":
        model = models.efficientnet_b0(weights=None)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(in_f, 256),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return model


# ── Load checkpoint (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model = build_model(ckpt["model_name"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, ckpt["classes"], ckpt["model_name"]


# ── Inference ──────────────────────────────────────────────────────────────────
transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

def predict(model, pil_image: Image.Image, classes: list, top_k: int = 5):
    img = np.array(pil_image.convert("RGB"))
    tensor = transform(image=img)["image"].unsqueeze(0).to(DEVICE)
    t0 = time.time()
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu()
    elapsed = (time.time() - t0) * 1000
    top_probs, top_idxs = probs.topk(min(top_k, len(classes)))
    results = [(classes[i], p.item()) for i, p in zip(top_idxs, top_probs)]
    return results, elapsed


# ── Grad-CAM ───────────────────────────────────────────────────────────────────
def gradcam(model, model_name: str, pil_image: Image.Image, target_idx: int):
    img_np = np.array(pil_image.convert("RGB"))
    tensor = transform(image=img_np)["image"].unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(False)

    features_out, grads_out = [], []

    if model_name == "resnet50":
        layer = model.layer4[-1]
    elif model_name == "mobilenetv2":
        layer = model.features[-1]
    else:
        layer = model.features[-1]

    h1 = layer.register_forward_hook(lambda m, i, o: features_out.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads_out.append(go[0]))

    model.zero_grad()
    out = model(tensor)
    out[0, target_idx].backward()

    h1.remove(); h2.remove()

    w   = grads_out[0].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * features_out[0]).sum(dim=1)).squeeze().cpu().detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))

    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay  = (img_np * 0.55 + heatmap * 0.45).clip(0, 255).astype(np.uint8)
    return overlay, cam


# ══════════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════════

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">▸ Deep Learning · Computer Vision</div>
  <div class="hero-title">Fish Species<br>Classifier</div>
  <div class="hero-sub">AI-powered identification of freshwater fish using transfer learning on ResNet50, MobileNetV2 &amp; EfficientNetB0</div>
  <div class="hero-tags">
    <span class="hero-tag">ResNet50</span>
    <span class="hero-tag">MobileNetV2</span>
    <span class="hero-tag">EfficientNetB0</span>
    <span class="hero-tag purple">Grad-CAM</span>
    <span class="hero-tag purple">PyTorch</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div class='sidebar-heading'>⚙ Configuration</div>", unsafe_allow_html=True)

    # Find .pth files automatically
    pth_files = sorted(Path(".").glob("*.pth"))
    if not pth_files:
        st.error("No `.pth` checkpoint found in current folder.\n\nPlace `fish_classifier_*.pth` here.")
        st.stop()

    ckpt_choice = st.selectbox(
        "Model checkpoint",
        options=[str(p) for p in pth_files],
        help="Select the trained model checkpoint file"
    )

    top_k = st.slider("Top-K predictions", min_value=3, max_value=10, value=5)
    show_gradcam = st.toggle("Show Grad-CAM heatmap", value=True)

    st.markdown("---")
    st.markdown("<div class='metric-label' style='margin-bottom:0.4rem'>Compute Device</div>", unsafe_allow_html=True)
    if DEVICE.type == "cuda":
        device_label = torch.cuda.get_device_name(0)
        st.markdown(f"<div class='device-chip device-gpu'>▸ GPU · {device_label}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='device-chip device-cpu'>▸ CPU · No GPU detected</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div class='metric-label' style='margin-bottom:0.5rem;margin-top:0.8rem'>Supported Formats</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-family:JetBrains Mono,monospace;font-size:0.68rem;color:#5A7A96;letter-spacing:0.05em'>JPG · PNG · WEBP · BMP</div>", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    try:
        model, classes, model_name = load_model(ckpt_choice)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

num_classes = len(classes)

# ── Model info bar ─────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>Architecture</div>
        <div class='metric-value' style='font-size:1.25rem;letter-spacing:-0.5px'>{model_name}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>Classes</div>
        <div class='metric-value'>{num_classes}</div>
        <div class='metric-sub'>fish species</div>
    </div>""", unsafe_allow_html=True)
with c3:
    params = sum(p.numel() for p in model.parameters()) / 1e6
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>Parameters</div>
        <div class='metric-value'>{params:.1f}M</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>Input Resolution</div>
        <div class='metric-value'>224²</div>
        <div class='metric-sub'>pixels</div>
    </div>""", unsafe_allow_html=True)

# ── Main layout ────────────────────────────────────────────────────────────────
left, right = st.columns([1, 1.3], gap="large")

with left:
    st.markdown("<div class='section-title'>📤 Upload Fish Image</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label="upload",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        label_visibility="collapsed"
    )

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        st.image(pil_img, caption=uploaded.name, use_container_width=True)
        w, h = pil_img.size
        st.markdown(f"<div class='img-meta'>{w} × {h} px &nbsp;·&nbsp; {uploaded.size/1024:.1f} KB</div>", unsafe_allow_html=True)
    else:
        st.markdown("""<div class='upload-hint'>
            <span class='icon'>🐟</span>
            Drop a fish image here or click to browse<br>
            <span class='formats'>JPG &nbsp;·&nbsp; PNG &nbsp;·&nbsp; WEBP &nbsp;·&nbsp; BMP</span>
        </div>""", unsafe_allow_html=True)

with right:
    if uploaded:
        st.markdown("<div class='section-title'>🔬 Prediction Results</div>", unsafe_allow_html=True)

        with st.spinner("Running inference..."):
            results, latency_ms = predict(model, pil_img, classes, top_k)

        top_class, top_conf = results[0]
        emoji = FISH_EMOJI.get(top_class.lower(), "🐟")

        # Confidence badge
        if top_conf >= 0.75:
            badge_cls, badge_txt = "conf-high", f"✦ High confidence · {top_conf*100:.1f}%"
        elif top_conf >= 0.45:
            badge_cls, badge_txt = "conf-medium", f"◈ Medium confidence · {top_conf*100:.1f}%"
        else:
            badge_cls, badge_txt = "conf-low", f"◇ Low confidence · {top_conf*100:.1f}%"

        st.markdown(f"""
        <div class='result-card'>
            <div class='result-eyebrow'>Predicted species</div>
            <div class='pred-label'>{emoji} <span class='highlight'>{top_class}</span></div>
            <div><span class='conf-badge {badge_cls}'>{badge_txt}</span></div>
            <div class='latency-row'>
                <span class='latency-dot'></span>
                Inference: {latency_ms:.1f} ms &nbsp;·&nbsp; {DEVICE.type.upper()}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Top-K bar chart
        st.markdown("<div class='bars-header'>Top predictions</div>", unsafe_allow_html=True)

        bar_colors = [
            "linear-gradient(90deg,#00E5B4,#00A589)",
            "linear-gradient(90deg,#7C5CFC,#5B3FD4)",
            "linear-gradient(90deg,#FFD166,#E6B800)",
            "linear-gradient(90deg,#FF7A45,#D95A25)",
            "linear-gradient(90deg,#4ECDC4,#2EADA4)",
        ]
        for i, (cls, prob) in enumerate(results):
            pct = prob * 100
            color = bar_colors[i] if i < len(bar_colors) else "linear-gradient(90deg,#334,#223)"
            name_cls = "bar-name top" if i == 0 else "bar-name"
            st.markdown(f"""
            <div class='bar-row'>
                <div class='bar-label'>
                    <span class='{name_cls}'>{cls.capitalize()}</span>
                    <span class='bar-pct'>{pct:.2f}%</span>
                </div>
                <div class='bar-track'>
                    <div class='bar-fill' style='width:{pct:.1f}%;background:{color}'></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='empty-state'>
            <div class='empty-icon'>🔬</div>
            <div class='empty-text'>Upload an image on the left<br>to see predictions here</div>
        </div>""", unsafe_allow_html=True)

# ── Grad-CAM section ───────────────────────────────────────────────────────────
if uploaded and show_gradcam:
    st.markdown("---")
    st.markdown("<div class='section-title'>🧠 Grad-CAM — What the Model Sees</div>", unsafe_allow_html=True)

    try:
        # Need grad for grad-cam, temporarily enable
        for p in model.parameters():
            p.requires_grad_(True)

        target_idx = classes.index(top_class)
        overlay, cam = gradcam(model, model_name, pil_img, target_idx)

        for p in model.parameters():
            p.requires_grad_(False)

        g1, g2, g3 = st.columns(3)
        with g1:
            st.image(pil_img, caption="Original", use_container_width=True)
        with g2:
            st.image(overlay, caption=f"Grad-CAM → {top_class}", use_container_width=True)
        with g3:
            fig, ax = plt.subplots(figsize=(4, 4), facecolor="#0B1626")
            ax.imshow(cam, cmap="jet")
            ax.set_title("Activation Heatmap", color="#A8C4D8", fontsize=9, pad=6, fontfamily="monospace")
            ax.axis("off")
            fig.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("<div class='gradcam-note'>🔴 Red = high attention &nbsp;·&nbsp; 🔵 Blue = low attention &nbsp;·&nbsp; Model explains its decision visually</div>", unsafe_allow_html=True)

    except Exception as e:
        st.warning(f"Grad-CAM skipped: {e}")

# ── Batch testing tab ──────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📦 Batch test — upload multiple images at once"):
    batch_files = st.file_uploader(
        "Upload multiple fish images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch"
    )

    if batch_files:
        st.markdown(f"<div style='font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#5A7A96;margin-bottom:1rem'>{len(batch_files)} images uploaded</div>", unsafe_allow_html=True)
        cols = st.columns(min(len(batch_files), 4))
        batch_results = []

        for i, f in enumerate(batch_files):
            pil = Image.open(f).convert("RGB")
            preds, lat = predict(model, pil, classes, top_k=3)
            top_c, top_p = preds[0]
            batch_results.append({"File": f.name, "Predicted": top_c, "Confidence": f"{top_p*100:.1f}%",
                                   "2nd": preds[1][0] if len(preds)>1 else "-",
                                   "Latency(ms)": f"{lat:.1f}"})
            with cols[i % 4]:
                st.image(pil, use_container_width=True)
                conf_col = "#00E5B4" if top_p >= 0.75 else "#FFD166" if top_p >= 0.45 else "#FF7A45"
                st.markdown(f"<div style='text-align:center;font-size:0.72rem;margin-top:0.25rem'>"
                            f"<span style='color:{conf_col};font-weight:600;font-family:Space Grotesk,sans-serif'>{top_c}</span><br>"
                            f"<span style='color:#5A7A96;font-family:JetBrains Mono,monospace;font-size:0.65rem'>{top_p*100:.1f}%</span></div>",
                            unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        import pandas as pd
        df = pd.DataFrame(batch_results)
        st.dataframe(df, use_container_width=True, hide_index=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='footer'>
    Fish Classifier &nbsp;·&nbsp; <span>{model_name.upper()}</span> &nbsp;·&nbsp;
    <span>{num_classes}</span> species &nbsp;·&nbsp;
    Device: <span>{DEVICE.type.upper()}</span> &nbsp;·&nbsp;
    Input: <span>{IMG_SIZE}×{IMG_SIZE}px</span>
</div>
""", unsafe_allow_html=True)