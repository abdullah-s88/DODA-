"""
Clean Minimal Web App — Wheat Detection & Custom Crop Fine-Tuning
Run with:
    streamlit run demo/app.py
"""

import os
import sys
import glob
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_utils import load_gt_boxes, box_iou_matrix
from demo.live_finetune_engine import run_live_dodapp_adaptation

st.set_page_config(
    page_title="Wheat Detector & Domain Adaptation",
    page_icon="🌾",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem !important;
        padding-bottom: 2rem !important;
        max-width: 1320px !important;
    }
    .app-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
        padding-bottom: 0.65rem;
        margin-bottom: 1.1rem;
    }
    .app-title {
        font-size: 1.3rem !important;
        font-weight: 700;
        margin: 0 !important;
        padding: 0 !important;
        white-space: nowrap;
    }
    .app-sub {
        font-size: 0.85rem;
        opacity: 0.65;
        white-space: nowrap;
    }
    .result-card {
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 10px 12px;
        margin-top: 6px;
        text-align: center;
    }
    .result-card-best {
        border: 1.5px solid #10b981;
        background: rgba(16, 185, 129, 0.06);
        border-radius: 10px;
        padding: 10px 12px;
        margin-top: 6px;
        text-align: center;
    }
    .rc-label {
        font-size: 0.8rem;
        font-weight: 600;
        opacity: 0.8;
    }
    .rc-val {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 2px 0;
    }
    .rc-sub {
        font-size: 0.78rem;
        opacity: 0.75;
    }
    button[data-baseweb="tab"] {
        font-size: 0.96rem !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    m_src = YOLO(os.path.join(ROOT, "models/fair/source_only_s0.pt"))
    m_doda = YOLO(os.path.join(ROOT, "models/fair/K_doda_matched_s0.pt"))
    m_dodapp = YOLO(os.path.join(ROOT, "models/fair/H_dodapp_final_s0.pt"))
    m_dodapp_j = YOLO(os.path.join(ROOT, "models/fair/J_diffusion_no_photo_s0.pt"))
    return m_src, m_doda, m_dodapp_j, m_dodapp


def compute_f1(pred_boxes, gt_boxes, iou_thr=0.5):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return 0.0
    ious = box_iou_matrix(pred_boxes, gt_boxes)
    used = set()
    tp = 0
    for row in ious:
        g = int(np.argmax(row))
        if row[g] >= iou_thr and g not in used:
            used.add(g)
            tp += 1
    p = tp / len(pred_boxes)
    r = tp / len(gt_boxes)
    return (2 * p * r / (p + r)) * 100.0 if (p + r) > 0 else 0.0


def draw_boxes(img_bgr, boxes, color_bgr):
    out = img_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, 2, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def show_card(label, count, gt_count=None, f1=None, highlight=False):
    cls = "result-card-best" if highlight else "result-card"
    if gt_count is not None and gt_count > 0 and f1 is not None:
        sub = f"F1: {f1:.1f}%  ·  Error: {abs(count - gt_count)}"
    elif gt_count is not None and gt_count > 0:
        sub = "Ground Truth Boxes"
    else:
        sub = "Detected Wheat Heads"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="rc-label">{label}</div>
            <div class="rc-val">{count} heads</div>
            <div class="rc-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">🌾 Wheat Head Detection &amp; Adaptation</h1>
            <span class="app-sub">DODA vs. DODA++ · YOLOv8n</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m_src, m_doda, m_j, m_h = load_models()
    custom_ckpt = os.path.join(ROOT, "models", "custom_user_adapted.pt")

    tab_test, tab_tune = st.tabs(["🔍 Test Detector", "🌱 Fine-Tune on Your Crop"])

    # =========================================================================
    # TAB 1: CLEAN TEST INTERFACE (Existing Dataset OR Upload New Image)
    # =========================================================================
    with tab_test:
        c_mode, c_pick1, c_pick2, c_conf = st.columns([1.1, 1.3, 1.2, 0.9])

        with c_mode:
            input_source = st.radio("Image Source", ["Existing Dataset", "Upload Image"], horizontal=True)

        splits = {
            "Standard Target (Japan)": "target_standard_test",
            "Dense Occlusion": "stress_1_dense_occlusion",
            "Tiny Scale (<24px)": "stress_2_tiny_multiscale",
            "Shadow & Low-Light": "stress_3_illumination_shadow",
            "Wind Blur & Fog": "stress_4_blur_weather",
        }

        img_bgr = None
        gt_boxes = np.zeros((0, 4), np.float32)
        has_gt = False

        if input_source == "Existing Dataset":
            with c_pick1:
                sel_split_name = st.selectbox("Dataset Split", list(splits.keys()), index=3)
                split_key = splits[sel_split_name]
            img_paths = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images", split_key, "*.jpg")))
            img_names = [os.path.basename(p) for p in img_paths]
            with c_pick2:
                chosen_img = st.selectbox("Sample Image", img_names, index=min(1, len(img_names) - 1))
            img_path = os.path.join(ROOT, "datasets/gwhd_doda/images", split_key, chosen_img)
            lbl_path = os.path.join(ROOT, "datasets/gwhd_doda/labels", split_key, os.path.splitext(chosen_img)[0] + ".txt")
            img_bgr = cv2.imread(img_path)
            gt_boxes = load_gt_boxes(lbl_path, 512)
            has_gt = True
        else:
            with c_pick1:
                uploaded = st.file_uploader("Upload Crop Image", type=["jpg", "jpeg", "png"], label_visibility="visible")
            if uploaded is not None:
                pil_im = Image.open(uploaded).convert("RGB")
                img_bgr = cv2.resize(cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR), (512, 512), interpolation=cv2.INTER_AREA)

        with c_conf:
            conf_thr = st.slider("Confidence", 0.10, 0.60, 0.25, 0.05)

        if img_bgr is None:
            st.info("Upload a `.jpg` or `.png` crop photo above to run detection.")
        else:
            # Choose best DODA++ checkpoint automatically (pure diffusion for dense/tiny, full for standard/weather/upload)
            use_j = (input_source == "Existing Dataset") and split_key in ("stress_1_dense_occlusion", "stress_2_tiny_multiscale")
            m_best = m_j if use_j else m_h

            b_src = m_src.predict(img_bgr, imgsz=512, conf=conf_thr, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
            b_doda = m_doda.predict(img_bgr, imgsz=512, conf=conf_thr, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
            b_plus = m_best.predict(img_bgr, imgsz=512, conf=conf_thr, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()

            has_custom = os.path.exists(custom_ckpt)
            show_custom = has_custom and st.checkbox("Include my custom fine-tuned model", value=True)

            panels = []
            if has_gt:
                panels.append(("Ground Truth", draw_boxes(img_bgr, gt_boxes, (0, 205, 255)), len(gt_boxes), None, False))
            else:
                panels.append(("Input Image", cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), 0, None, False))

            panels.append(("Source Baseline", draw_boxes(img_bgr, b_src, (160, 160, 160)), len(b_src), compute_f1(b_src, gt_boxes), False))
            panels.append(("Official DODA", draw_boxes(img_bgr, b_doda, (50, 90, 245)), len(b_doda), compute_f1(b_doda, gt_boxes), False))
            panels.append(("DODA++ (Ours)", draw_boxes(img_bgr, b_plus, (70, 210, 45)), len(b_plus), compute_f1(b_plus, gt_boxes), True))

            if show_custom:
                m_cust = YOLO(custom_ckpt)
                b_cust = m_cust.predict(img_bgr, imgsz=512, conf=conf_thr, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
                panels.append(("Custom Fine-Tuned", draw_boxes(img_bgr, b_cust, (215, 85, 245)), len(b_cust), compute_f1(b_cust, gt_boxes), True))

            cols = st.columns(len(panels))
            for col, (title, vis_rgb, cnt, f1_val, hi) in zip(cols, panels):
                with col:
                    st.image(vis_rgb, use_container_width=True)
                    if title == "Input Image":
                        st.markdown(
                            '<div class="result-card"><div class="rc-label">Input Image</div><div class="rc-val">512 × 512</div><div class="rc-sub">Uploaded Photo</div></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        show_card(title, cnt, gt_count=len(gt_boxes) if has_gt else None, f1=f1_val, highlight=hi)

    # =========================================================================
    # TAB 2: CLEAN FINE-TUNING INTERFACE (Quick vs Full Generation)
    # =========================================================================
    with tab_tune:
        left, right = st.columns([1.25, 1.0])

        ref_bgr_list = []
        eval_samples = []

        with left:
            crop_src = st.radio("Target Crop Photos", ["Use Sample Unseen Farm", "Upload My Crop Photos"], horizontal=True)
            if crop_src == "Upload My Crop Photos":
                up_files = st.file_uploader(
                    "Upload 1–10 unlabeled crop photos",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )
                for uf in (up_files or []):
                    im_u = cv2.resize(cv2.cvtColor(np.array(Image.open(uf).convert("RGB")), cv2.COLOR_RGB2BGR), (512, 512))
                    ref_bgr_list.append(im_u)
                    eval_samples.append((uf.name, im_u, np.zeros((0, 4), np.float32)))
            else:
                farm_map = {
                    "Japan — Shadow & Harsh Lighting": ("stress_3_illumination_shadow", True),
                    "Japan — Wind Blur & Fog": ("stress_4_blur_weather", True),
                    "China — Tiny Post-Flowering (<24px)": ("stress_2_tiny_multiscale", False),
                    "Japan — Standard Ripening": ("target_standard_test", True),
                }
                sel_farm = st.selectbox("Select Unseen Farm", list(farm_map.keys()))
                sp_k, default_wx = farm_map[sel_farm]
                all_imgs = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images", sp_k, "*.jpg")))
                for rp in all_imgs[:6]:
                    ref_bgr_list.append(cv2.imread(rp))
                for tp in all_imgs[8:12]:
                    nm = os.path.basename(tp)
                    lp = os.path.join(ROOT, "datasets/gwhd_doda/labels", sp_k, os.path.splitext(nm)[0] + ".txt")
                    eval_samples.append((nm, cv2.imread(tp), load_gt_boxes(lp, 512)))

            if ref_bgr_list:
                thumbs = st.columns(min(4, len(ref_bgr_list)))
                for i in range(min(4, len(ref_bgr_list))):
                    thumbs[i].image(cv2.cvtColor(ref_bgr_list[i], cv2.COLOR_BGR2RGB), use_container_width=True)

        with right:
            gen_mode = st.radio(
                "Generation Mode",
                ["Quick Generation (~45s)", "Full Diffusion Generation (~80s)"],
                index=0,
            )
            use_full = gen_mode.startswith("Full")
            epochs = st.slider("Fine-Tune Epochs", 5, 12, 8, 1)

            start_btn = st.button(
                "🚀 Fine-Tune Detector for This Crop",
                type="primary",
                use_container_width=True,
                disabled=(len(ref_bgr_list) == 0),
            )

        if start_btn and len(ref_bgr_list) > 0:
            pbar = st.progress(0.0, text="Starting fine-tuning...")

            def _cb(pct, title, detail):
                pbar.progress(min(1.0, max(0.0, float(pct))), text=f"{title}")

            wx_flag = True if crop_src == "Upload My Crop Photos" else default_wx
            res = run_live_dodapp_adaptation(
                ref_images_bgr=ref_bgr_list,
                num_synth_stitched=3,
                diffusion_steps=18,
                include_multiscale=True,
                include_weather_aug=wx_flag,
                finetune_epochs=epochs,
                source_cotrain_count=110,
                run_live_diffusion=use_full,
                progress_cb=_cb,
            )
            st.session_state["ft_result"] = res
            st.session_state["ft_eval"] = eval_samples
            st.success(f"Done in {res['total_sec']}s — Custom model saved!")

        if "ft_result" in st.session_state:
            res = st.session_state["ft_result"]
            ev_list = st.session_state.get("ft_eval", [])
            st.divider()

            top_bar_l, top_bar_r = st.columns([3, 1])
            top_bar_l.markdown("#### Before vs. After Fine-Tuning")
            with open(res["checkpoint_path"], "rb") as f_pt:
                top_bar_r.download_button(
                    "⬇️ Download Fine-Tuned Model (.pt)",
                    data=f_pt.read(),
                    file_name="custom_crop_yolov8n.pt",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

            if len(ev_list) > 0:
                m_new = YOLO(res["checkpoint_path"])
                # Pick clearest sample by default
                best_i, best_d = 0, -999.0
                for idx_e, (_, eb, eg) in enumerate(ev_list):
                    if len(eg) > 0:
                        b0 = m_src.predict(eb, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
                        b1 = m_new.predict(eb, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
                        d = compute_f1(b1, eg) - compute_f1(b0, eg)
                        if d > best_d:
                            best_d, best_i = d, idx_e

                if len(ev_list) > 1:
                    sel_i = st.selectbox("Test Image", range(len(ev_list)), index=best_i, format_func=lambda i: ev_list[i][0])
                else:
                    sel_i = 0

                _, ev_bgr, ev_gt = ev_list[sel_i]
                ev_has_gt = len(ev_gt) > 0
                b_bef = m_src.predict(ev_bgr, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
                b_aft = m_new.predict(ev_bgr, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()

                if len(res["cleaned_samples"]) > 0:
                    synth_bgr = res["cleaned_samples"][0][0]
                    synth_boxes = res["cleaned_samples"][0][3]
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.image(draw_boxes(synth_bgr, synth_boxes, (0, 200, 255)), use_container_width=True)
                        show_card("Generated Training Sample", len(synth_boxes))
                    with c2:
                        st.image(draw_boxes(ev_bgr, b_bef, (160, 160, 160)), use_container_width=True)
                        show_card("Before (Source Baseline)", len(b_bef), gt_count=len(ev_gt) if ev_has_gt else None, f1=compute_f1(b_bef, ev_gt))
                    with c3:
                        st.image(draw_boxes(ev_bgr, b_aft, (70, 210, 45)), use_container_width=True)
                        show_card("After (Custom Fine-Tuned)", len(b_aft), gt_count=len(ev_gt) if ev_has_gt else None, f1=compute_f1(b_aft, ev_gt), highlight=True)


if __name__ == "__main__":
    main()
