"""
Traffic Violation Detection — Streamlit Dashboard
==================================================

Run several traffic-violation models on an image or a video, either all
together or one model at a time. Every run produces an annotated image/video,
a per-class summary, interactive analytics, and a downloadable CSV of detections.

Models:
    1. Helmet Violation Detection            (YOLOv11m)      -> models/helmet.pt
    2. Driver Monitoring System (DMS)        (YOLOv8n)       -> models/driver.pt
    3. Illegal Parking Detection             (YOLOv11m/COCO) -> models/illegalpark.pt
    4. Traffic Signal & Sign Violations      (YOLOv8m)       -> models/stopwait.pt
    5. Vehicle Type Classification           (Keras CNN)     -> models/complete_model_model.h5
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from ultralytics import YOLO

import matplotlib
matplotlib.use("Agg")  # headless backend for server environments
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
#                          Page Configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Traffic Violation Detection",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
#                          Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CONFIGS_DIR = BASE_DIR / "configs"

DEFAULT_CONF = 0.25
MAX_VIDEO_FRAMES = 200

FONT = cv2.FONT_HERSHEY_SIMPLEX

VEHICLE_LABELS = [
    "Ambulance", "Bicycle", "Boat", "Bus", "Car", "Helicopter", "Limousine",
    "Motorcycle", "PickUp", "Segway", "Snowmobile", "Tank", "Taxi", "Truck",
    "Van",
]

MODELS: list[dict] = [
    {
        "id": "helmet",
        "name": "Helmet Violation Detection",
        "type": "detect",
        "weights": MODELS_DIR / "helmet.pt",
        "config": CONFIGS_DIR / "helmet.yaml",
        "framework": "YOLOv11m",
        "short": "HEL",
        "color": (0, 200, 0),
        "details": (
            "Detects two-wheeler riders and whether they are **wearing a "
            "helmet**, along with the number plate — the core of automated "
            "helmet-violation enforcement. Trained on a Roboflow "
            "helmet-violations dataset.\n\n"
            "**Classes:** `Plate` · `WithHelmet` · `WithoutHelmet`"
        ),
        "keep": None,
    },
    {
        "id": "driver",
        "name": "Driver Monitoring System (DMS)",
        "type": "detect",
        "weights": MODELS_DIR / "driver.pt",
        "config": None,
        "framework": "YOLOv8",
        "short": "DMS",
        "color": (255, 120, 0),
        "details": (
            "Watches the driver for **drowsiness and distraction** — eye state, "
            "phone & cigarette use, and seatbelt compliance — the signals behind "
            "in-cabin safety alerts.\n\n"
            "**Classes:** `Open Eye` · `Closed Eye` · `Cigarette` · `Phone` · "
            "`Seatbelt`"
        ),
        "keep": None,
    },
    {
        "id": "illegalpark",
        "name": "Illegal Parking Detection",
        "type": "parking",
        "weights": MODELS_DIR / "illegalpark.pt",
        "vehicle_weights": "yolo11m.pt",
        "config": None,
        "framework": "Dual-YOLO · spots + vehicles",
        "short": "PARK",
        "color": (200, 0, 255),
        "details": (
            "**Dynamic parking-compliance enforcement** with two models. A "
            "spot-detector (`illegalpark.pt`) maps the legal parking zones "
            "(shaded green); a COCO vehicle detector (`yolo11m.pt`) finds cars, "
            "motorcycles, buses and trucks. A vehicle is flagged as a "
            "**violation** (red box) when its tyre-contact point falls outside "
            "every legal zone, and **compliant** (green box) when it sits inside "
            "one.\n\n"
            "**Reports:** `Legal:<type>` · `Violation:<type>` for car · "
            "motorcycle · bus · truck"
        ),
        "keep": None,
    },
    {
        "id": "stopwait",
        "name": "Traffic Signal & Sign Violations",
        "type": "detect",
        "weights": MODELS_DIR / "stopwait.pt",
        "config": None,
        "framework": "YOLOv8m",
        "short": "SIGN",
        "color": (0, 140, 255),
        "details": (
            "Targets **red-light running**, **stop-line violations** and "
            "**wrong-side driving** by detecting traffic lights, stop lines, road "
            "direction and a wide range of regulatory signs. A YOLOv8m model "
            "fine-tuned on a multi-class traffic dataset.\n\n"
            "**Detects:** traffic lights (red/green) · stop line · wrong side · "
            "no-entry / no-overtaking / no-turn signs · speed-limit signs · "
            "vehicles"
        ),
        "keep": None,
    },
    {
        "id": "vehicle_cls",
        "name": "Vehicle Type Classification (CNN)",
        "type": "classify",
        "weights": MODELS_DIR / "complete_model_model.h5",
        "config": None,
        "framework": "Keras CNN · 224×224",
        "short": "VEH",
        "color": (255, 60, 90),
        "labels": VEHICLE_LABELS,
        "details": (
            "A convolutional neural network that **classifies the whole image into "
            "one of 15 vehicle types**. Unlike the detectors above it draws no "
            "boxes — it labels the dominant vehicle in the frame and reports the "
            "top matches with confidence. Trained on a 15-class vehicle dataset "
            "(see `notebooks/classification_vehicle`).\n\n"
            "**Classes:** Ambulance · Bicycle · Boat · Bus · Car · Helicopter · "
            "Limousine · Motorcycle · PickUp · Segway · Snowmobile · Tank · Taxi "
            "· Truck · Van"
        ),
        "keep": None,
    },
]

MODEL_BY_ID = {spec["id"]: spec for spec in MODELS}


# --------------------------------------------------------------------------- #
#                                  Loading
# --------------------------------------------------------------------------- #
def _is_real_weights(path: Path) -> bool:
    if not path.exists() or not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        if path.read_bytes()[:64].startswith(b"version https://git-lfs.github.com"):
            return False
    except OSError:
        return False
    return True


def _names_from_config(config_path) -> dict | None:
    if not config_path or not Path(config_path).exists():
        return None
    try:
        data = yaml.safe_load(Path(config_path).read_text()) or {}
    except yaml.YAMLError:
        return None
    names = data.get("names")
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return None


def _load_classifier(path: Path):
    """Load the Keras .h5 vehicle classifier (TensorFlow imported lazily)."""
    import tensorflow as tf
    return tf.keras.models.load_model(str(path), compile=False)


@st.cache_resource(show_spinner="Loading detection models into memory...")
def load_models() -> dict[str, dict]:
    """Build a lightweight registry; models are loaded lazily on first use."""
    registry: dict[str, dict] = {}
    for spec in MODELS:
        entry = dict(spec)
        entry.update(model=None, vehicle_model=None, loaded=False,
                     status="ready (lazy)", names={})
        if not _is_real_weights(spec["weights"]):
            entry["status"] = "weights not found"
        registry[spec["id"]] = entry
    return registry


REGISTRY = load_models()
CSV_HEADERS = ["source", "model", "class", "confidence", "x1", "y1", "x2", "y2"]


@st.cache_resource(show_spinner=False)
def _load_model_bundle(model_id: str) -> dict:
    """Load a single model bundle and cache it across Streamlit reruns."""
    spec = MODEL_BY_ID[model_id]
    if not _is_real_weights(spec["weights"]):
        raise FileNotFoundError(f"Weights not found for {model_id}")

    entry = dict(spec)
    entry.update(model=None, vehicle_model=None, loaded=False,
                 status="", names={})

    if spec.get("type") == "classify":
        entry["model"] = _load_classifier(spec["weights"])
        entry["names"] = {i: n for i, n in enumerate(spec["labels"])}
    elif spec.get("type") == "parking":
        entry["model"] = YOLO(str(spec["weights"]))
        entry["vehicle_model"] = YOLO(spec["vehicle_weights"])
    else:
        model = YOLO(str(spec["weights"]))
        entry["model"] = model
        entry["names"] = _names_from_config(spec["config"]) or model.names

    entry["loaded"] = True
    entry["status"] = "loaded"
    return entry


def _ensure_model_loaded(model_id: str) -> dict:
    """Return a registry entry, loading the model only when needed."""
    entry = REGISTRY[model_id]
    if entry.get("loaded") or entry.get("status") == "weights not found":
        return entry

    try:
        bundle = _load_model_bundle(model_id)
        entry.update(bundle)
        entry["loaded"] = True
        entry["status"] = "loaded"
        loaded_ids = set(st.session_state.get("_lazy_loaded_models", set()))
        loaded_ids.add(model_id)
        st.session_state["_lazy_loaded_models"] = loaded_ids
    except Exception as exc:  # noqa: BLE001
        entry["status"] = f"failed to load: {exc}"
    return entry


# --------------------------------------------------------------------------- #
#                           Drawing + Inference
# --------------------------------------------------------------------------- #
def _draw(image, x1, y1, x2, y2, label, color_rgb):
    cv2.rectangle(image, (x1, y1), (x2, y2), color_rgb, 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
    ty = max(y1, th + 5)
    cv2.rectangle(image, (x1, ty - th - 5), (x1 + tw + 4, ty), color_rgb, -1)
    cv2.putText(image, label, (x1 + 2, ty - 4), FONT, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def _draw_banner(image, text, color_rgb, slot=0):
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.7, 2)
    y0 = 8 + slot * (th + 16)
    cv2.rectangle(image, (8, y0), (8 + tw + 14, y0 + th + 14), color_rgb, -1)
    cv2.putText(image, text, (15, y0 + th + 5), FONT, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)


def _run_detector(entry, img_rgb, conf, canvas, source, tag_model):
    model = entry["model"]
    names = entry.get("names") or model.names
    keep = entry.get("keep")
    rows = []
    results = model.predict(source=img_rgb, conf=float(conf), verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return rows
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), c, p in zip(xyxy, cls_ids, confs):
        cname = str(names.get(int(c), f"class_{int(c)}"))
        if keep is not None and cname not in keep:
            continue
        prefix = f"{entry['short']}: " if tag_model else ""
        _draw(canvas, x1, y1, x2, y2, f"{prefix}{cname} {p * 100:.0f}%",
              entry["color"])
        rows.append([source, entry["name"], cname, round(float(p), 4),
                     int(x1), int(y1), int(x2), int(y2)])
    return rows


def _run_classifier(entry, img_rgb, conf, canvas, source, tag_model):
    model = entry["model"]
    labels = entry["labels"]
    x = cv2.resize(np.asarray(img_rgb), (224, 224)).astype("float32") / 255.0
    preds = np.asarray(model.predict(x[None, ...], verbose=0))[0]
    top = int(np.argmax(preds))
    p = float(preds[top])
    cname = labels[top] if top < len(labels) else f"class_{top}"
    if p < float(conf):
        return []
    prefix = f"{entry['short']}: " if tag_model else "Vehicle: "
    _draw_banner(canvas, f"{prefix}{cname} {p * 100:.0f}%", entry["color"])
    return [[source, entry["name"], cname, round(p, 4), 0, 0, 0, 0]]


PARK_SPOT_CONF = 0.4
PARK_VEHICLE_CONF = 0.35
PARK_MARGIN = 15
VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}


def _run_parking(entry, img_rgb, conf, canvas, source, tag_model):
    spot_model = entry["model"]
    vehicle_model = entry["vehicle_model"]
    bgr = np.asarray(img_rgb)[..., ::-1]
    rows = []

    spot_res = spot_model.predict(source=bgr, conf=PARK_SPOT_CONF, verbose=False)
    sb = spot_res[0].boxes
    legal_spots = (sb.xyxy.cpu().numpy() if sb is not None and len(sb)
                   else np.empty((0, 4)))

    if len(legal_spots):
        overlay = canvas.copy()
        for sx1, sy1, sx2, sy2 in legal_spots:
            cv2.rectangle(overlay, (int(sx1), int(sy1)), (int(sx2), int(sy2)),
                          (0, 255, 0), -1)
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, canvas)

    veh_res = vehicle_model.predict(source=bgr, conf=PARK_VEHICLE_CONF, verbose=False)
    for v in veh_res[0].boxes:
        cls_id = int(v.cls[0].item())
        if cls_id not in VEHICLE_CLASSES:
            continue
        v_type = VEHICLE_CLASSES[cls_id]
        p = float(v.conf[0].item())
        vx1, vy1, vx2, vy2 = map(int, v.xyxy[0])
        contact_x = (vx1 + vx2) // 2
        contact_y = int(vy2 - (vy2 - vy1) * 0.1)
        legal = any(
            (sx1 - PARK_MARGIN < contact_x < sx2 + PARK_MARGIN)
            and (sy1 - PARK_MARGIN < contact_y < sy2 + PARK_MARGIN)
            for sx1, sy1, sx2, sy2 in legal_spots
        )
        if legal:
            cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), (0, 255, 0), 2)
            cv2.putText(canvas, v_type, (vx1, max(vy1 - 5, 12)), FONT, 0.5,
                        (0, 255, 0), 2, cv2.LINE_AA)
            status = f"Legal:{v_type}"
        else:
            cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), (255, 0, 0), 3)
            label = f"VIOLATION: {v_type}"
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
            cv2.rectangle(canvas, (vx1, vy1 - th - 10), (vx1 + tw, vy1),
                          (255, 0, 0), -1)
            cv2.putText(canvas, label, (vx1, vy1 - 5), FONT, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            status = f"Violation:{v_type}"
        rows.append([source, entry["name"], status, round(p, 4),
                     vx1, vy1, vx2, vy2])
    return rows


def _run_one(entry, img_rgb, conf, canvas, source, tag_model):
    if entry.get("type") == "classify":
        return _run_classifier(entry, img_rgb, conf, canvas, source, tag_model)
    if entry.get("type") == "parking":
        return _run_parking(entry, img_rgb, conf, canvas, source, tag_model)
    return _run_detector(entry, img_rgb, conf, canvas, source, tag_model)


def _annotate_image(models, img_rgb, conf, source):
    canvas = img_rgb.copy()
    rows = []
    multi = len(models) > 1
    for entry in models:
        rows += _run_one(entry, img_rgb, conf, canvas, source, tag_model=multi)
    return canvas, rows


def _process_video(models, video_bytes: bytes, conf: float):
    """Process video bytes using temp file and return annotated video bytes."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_in:
        temp_in.write(video_bytes)
        temp_in_path = temp_in.name

    cap = cv2.VideoCapture(temp_in_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    stride = max(1, total // MAX_VIDEO_FRAMES) if total else 1

    out_dir = tempfile.mkdtemp(prefix="tv_")
    out_path = os.path.join(out_dir, "annotated.mp4")
    out_fps = max(1.0, fps / stride)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), # type: ignore
                             out_fps, (w, h))
    rows = []
    idx = processed = 0
    multi = len(models) > 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            rgb = frame[..., ::-1].copy()
            canvas = rgb.copy()
            for entry in models:
                rows += _run_one(entry, rgb, conf, canvas, f"frame_{idx}", multi)
            writer.write(canvas[..., ::-1])
            processed += 1
            if processed >= MAX_VIDEO_FRAMES:
                break
        idx += 1
    cap.release()
    writer.release()

    with open(out_path, "rb") as f:
        annotated_bytes = f.read()

    # Clean up temporary files
    try:
        os.remove(temp_in_path)
        os.remove(out_path)
        os.rmdir(out_dir)
    except OSError:
        pass

    return annotated_bytes, rows, processed


def _csv_bytes(rows: list) -> bytes:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(CSV_HEADERS)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _summary(models, rows, is_video, processed=0):
    if not rows:
        return ("### ✅ No violations detected\n"
                "Nothing was found above the confidence threshold. "
                "Try lowering it or using a clearer image/video.")
    head = (f"### 📊 {len(rows)} detections across {processed} processed frames"
            if is_video else f"### 📊 {len(rows)} detections")
    lines = [head, ""]
    for entry in models:
        m_rows = [r for r in rows if r[1] == entry["name"]]
        if not m_rows:
            continue
        counts = {}
        for r in m_rows:
            counts.setdefault(r[2], []).append(r[3])
        lines.append(f"**{entry['name']}** ({entry['framework']}) — {len(m_rows)}")
        lines.append("| Class | Count | Avg. conf |")
        lines.append("| --- | :---: | :---: |")
        for cname in sorted(counts, key=lambda k: len(counts[k]), reverse=True):
            ps = counts[cname]
            lines.append(f"| {cname} | {len(ps)} | {sum(ps) / len(ps) * 100:.1f}% |")
        lines.append("")
    return "\n".join(lines)


VIOLATION_HINTS = ("violation", "without", "no-helmet", "nohelmet", "red",
                   "wrong", "phone", "cigarette", "closed")
CHART_COLORS = ["#22d3ee", "#818cf8", "#f472b6", "#34d399", "#fbbf24",
                "#fb7185", "#a78bfa", "#60a5fa", "#f59e0b", "#2dd4bf"]


def _is_violation(label: str) -> bool:
    low = label.lower()
    return any(h in low for h in VIOLATION_HINTS)


def _analytics(rows, is_video, processed=0):
    if not rows:
        return None, "_Run a detection to see analytics here._"

    df = pd.DataFrame(rows, columns=CSV_HEADERS)
    df["confidence"] = df["confidence"].astype(float)
    total = len(df)
    avg_conf = df["confidence"].mean() * 100
    top_class = df["class"].value_counts().idxmax()
    busiest = df["model"].value_counts().idxmax()
    violations = int(df["class"].map(_is_violation).sum())

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    fig.patch.set_alpha(0.0)
    for ax in axes:
        ax.set_facecolor("none")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for s in ax.spines.values():
            s.set_color("#475569")

    # 1) Detections per class
    cls_counts = df["class"].value_counts().head(10)[::-1]
    axes[0].barh(cls_counts.index.astype(str), cls_counts.values,
                 color=CHART_COLORS[0])
    axes[0].set_title("Detections by class", color="#e2e8f0", fontsize=11)

    # 2) Detections per model
    mdl_counts = df["model"].value_counts()
    short = [m.split("(")[0].strip()[:14] for m in mdl_counts.index]
    axes[1].bar(short, mdl_counts.values,
                color=CHART_COLORS[1:1 + len(mdl_counts)])
    axes[1].set_title("Detections by model", color="#e2e8f0", fontsize=11)
    axes[1].tick_params(axis="x", rotation=30)

    # 3) Video trend / Image distribution
    if is_video:
        df["frame"] = (df["source"].str.replace("frame_", "", regex=False)
                       .astype(int))
        per_frame = df.groupby("frame").size()
        axes[2].plot(per_frame.index, per_frame.values, color=CHART_COLORS[2],
                     marker="o", ms=3)
        axes[2].set_title("Detections per frame", color="#e2e8f0", fontsize=11)
        axes[2].set_xlabel("frame", color="#cbd5e1", fontsize=8)
    else:
        axes[2].hist(df["confidence"] * 100, bins=10, color=CHART_COLORS[3])
        axes[2].set_title("Confidence distribution", color="#e2e8f0",
                          fontsize=11)
        axes[2].set_xlabel("confidence %", color="#cbd5e1", fontsize=8)
    fig.tight_layout()

    scope = f"across **{processed}** frames" if is_video else "in this image"
    md = (
        "### 📈 Analytics\n"
        f"- **Total detections:** {total} {scope}\n"
        f"- **Likely violations / risk events:** {violations} "
        f"({violations / total * 100:.0f}% of detections)\n"
        f"- **Most frequent class:** {top_class}\n"
        f"- **Busiest model:** {busiest}\n"
        f"- **Average confidence:** {avg_conf:.1f}%"
    )
    return fig, md


# --------------------------------------------------------------------------- #
#                          Streamlit UI Builders
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    .hero {
        text-align: center;
        padding: 24px 16px 18px;
        margin-bottom: 16px;
        border-radius: 14px;
        background: linear-gradient(135deg, #0e7490 0%, #4338ca 100%);
        color: #f8fafc;
    }
    .hero h1 { font-size: 2.2rem; margin: 0 0 6px; font-weight: 700; color: #ffffff; }
    .hero p { opacity: .92; margin: 0; font-size: 1.04rem; }
    .statusbar { text-align: center; margin: 8px 0 18px; color: #cbd5e1; }
    </style>
    <div class="hero">
        <h1>🚦 Traffic Violation Detection</h1>
        <p>Helmet · Driver Monitoring · Illegal Parking · Signal &amp; Sign ·
        Vehicle Type — on images &amp; video, with analytics and CSV export.
        Powered by YOLOv8 / YOLOv11 and a Keras CNN.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

loaded_ids = sorted(st.session_state.get("_lazy_loaded_models", set()))
n_loaded = len(loaded_ids)
status_str = " · ".join(
    f"{'🟢' if m['id'] in loaded_ids else '⚪'} {m['name']}"
    for m in MODELS
)
st.markdown(
    f"<div class='statusbar'><b>{n_loaded}/{len(MODELS)} models cached this session</b> &nbsp;·&nbsp; {status_str}</div>",
    unsafe_allow_html=True,
)


def render_panel(model_ids: list[str], key_prefix: str):
    """Render an upload, inference, and results panel in Streamlit."""
    available_models = [REGISTRY[m] for m in model_ids]
    unavailable = [entry for entry in available_models
                   if entry.get("status") == "weights not found"]

    col_in, col_out = st.columns([4, 6])

    with col_in:
        st.subheader("1 · Input")
        uploaded_file = st.file_uploader(
            "Upload image or video",
            type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
            key=f"{key_prefix}_uploader",
        )
        conf_val = st.slider(
            "Confidence threshold",
            min_value=0.1,
            max_value=1.0,
            value=DEFAULT_CONF,
            step=0.05,
            key=f"{key_prefix}_conf",
        )
        run_clicked = st.button("🔍 Run detection", type="primary", key=f"{key_prefix}_btn", use_container_width=True)

    with col_out:
        st.subheader("2 · Results")
        tab_anno, tab_sum, tab_chart, tab_csv = st.tabs(["🖼️ Annotated", "📊 Summary", "📈 Analytics", "⬇️ Export"])

        if unavailable:
            st.warning(
                "Unavailable models in this section: "
                + "; ".join(f"{entry['name']} ({entry['status']})" for entry in unavailable)
            )

        if run_clicked:
            if uploaded_file is None:
                st.warning("⚠️ Upload an **image** or a **video** first.")
                return

            is_video = uploaded_file.name.lower().endswith((".mp4", ".avi", ".mov"))
            file_bytes = uploaded_file.read()

            loaded_models = []
            load_errors = []
            for model_id in model_ids:
                entry = _ensure_model_loaded(model_id)
                if entry.get("loaded"):
                    loaded_models.append(entry)
                else:
                    load_errors.append(entry)

            if load_errors:
                st.warning(
                    "Some models could not be loaded: "
                    + "; ".join(f"{entry['name']} ({entry['status']})" for entry in load_errors)
                )

            if not loaded_models:
                st.error("🔴 No models loaded for this section.")
                return

            with st.spinner("Processing detection..."):
                if not is_video:
                    # Image processing
                    file_array = np.frombuffer(file_bytes, np.uint8)
                    img_bgr = cv2.imdecode(file_array, cv2.IMREAD_COLOR)
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                    canvas, rows = _annotate_image(loaded_models, img_rgb, conf_val, "image")
                    summary_md = _summary(loaded_models, rows, is_video=False)
                    fig, insights_md = _analytics(rows, is_video=False)
                    csv_data = _csv_bytes(rows)

                    with tab_anno:
                        st.image(canvas, caption="Annotated Result", use_container_width=True)
                    with tab_sum:
                        st.markdown(summary_md)
                        if rows:
                            table_df = pd.DataFrame(
                                [[r[1], r[2], f"{r[3] * 100:.1f}%"] for r in rows],
                                columns=["Model", "Class", "Confidence"],
                            )
                            st.dataframe(table_df, use_container_width=True)
                    with tab_chart:
                        st.markdown(insights_md)
                        if fig:
                            st.pyplot(fig)
                    with tab_csv:
                        st.download_button(
                            label="⬇️ Download Detections (CSV)",
                            data=csv_data,
                            file_name=f"detections_{key_prefix}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
                else:
                    # Video processing
                    annotated_video_bytes, rows, processed = _process_video(loaded_models, file_bytes, conf_val)
                    summary_md = _summary(loaded_models, rows, is_video=True, processed=processed)
                    fig, insights_md = _analytics(rows, is_video=True, processed=processed)
                    csv_data = _csv_bytes(rows)

                    with tab_anno:
                        st.video(annotated_video_bytes)
                    with tab_sum:
                        st.markdown(summary_md)
                        if rows:
                            table_df = pd.DataFrame(
                                [[r[1], r[2], f"{r[3] * 100:.1f}%"] for r in rows],
                                columns=["Model", "Class", "Confidence"],
                            )
                            st.dataframe(table_df, use_container_width=True)
                    with tab_chart:
                        st.markdown(insights_md)
                        if fig:
                            st.pyplot(fig)
                    with tab_csv:
                        st.download_button(
                            label="⬇️ Download Detections (CSV)",
                            data=csv_data,
                            file_name=f"detections_{key_prefix}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
        else:
            with tab_anno:
                st.info("Upload media and click **Run detection**.")
            with tab_sum:
                st.info("Results summary will appear here after running detection.")
            with tab_chart:
                st.info("Analytics charts will appear here after running detection.")
            with tab_csv:
                st.info("CSV export will be available after running detection.")


# Main UI Tabs
main_tab1, main_tab2 = st.tabs(["🔀 Run All Models", "🎯 Individual Models"])

with main_tab1:
    st.markdown(
        "Runs **every loaded model** on one image or video and overlays "
        "all results together. Detectors draw boxes in their own color "
        "with a short prefix (HEL / DMS / PARK / SIGN); the vehicle "
        "classifier (VEH) adds a label banner. One combined CSV is "
        "produced for download."
    )
    render_panel([m["id"] for m in MODELS], key_prefix="all_models")

with main_tab2:
    st.markdown(
        "Each model has its own description, upload and results below — "
        "open an expander section and run it independently."
    )
    for i, spec in enumerate(MODELS):
        entry = REGISTRY[spec["id"]]
        title = f"{spec['name']}  ·  {spec['framework']}"
        if entry["status"] == "weights not found":
            title += "  (unavailable)"
        else:
            title += "  (lazy load)"

        with st.expander(title, expanded=(i == 0)):
            st.markdown(spec["details"])
            if entry["status"] == "weights not found":
                st.error(
                    f"🔴 Weights `{Path(spec['weights']).name}` are not "
                    f"available ({entry['status']}). Add them to `models/` "
                    f"and restart."
                )
            else:
                render_panel([spec["id"]], key_prefix=f"indiv_{spec['id']}")

st.caption(
    "Tip: video is processed frame-by-frame (sampled, up to "
    f"{MAX_VIDEO_FRAMES} frames) to stay responsive. Every run offers a "
    "downloadable CSV of all detections."
)
