import streamlit as st
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase
import av
from PIL import Image
import io
import time
import math
import threading

# ---------------------------------------------------------
# 1. PAGE CONFIG & REFINED DARK STUDIO UI THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="TalkVision — Live Stage Presence & Movement Tracker",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 15% 10%, #17223b 0%, #090e1a 55%, #050811 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1527 0%, #070b14 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.20);
    }

    .studio-header {
        background: linear-gradient(135deg, rgba(20, 31, 56, 0.96) 0%, rgba(10, 16, 30, 0.99) 100%);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 16px;
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.58);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
    }
    .studio-title {
        font-size: 1.55rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .studio-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin: 4px 0 0 0;
    }
    .live-pill {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.40);
        color: #34d399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .kpi-box {
        background: rgba(15, 23, 42, 0.90);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 10px 14px;
        text-align: center;
        font-size: 0.88rem;
        color: #e2e8f0;
    }

    .info-card {
        background: linear-gradient(145deg, #111a2e 0%, #0b1120 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
    }
    .info-card-title {
        color: #38bdf8;
        font-weight: 700;
        font-size: 0.94rem;
        margin-bottom: 6px;
    }
    .info-card-text {
        color: #cbd5e1;
        font-size: 0.82rem;
        line-height: 1.5;
        margin: 0;
    }
    .report-box {
        background: linear-gradient(145deg, #111b30 0%, #0a101d 100%);
        border: 1px solid rgba(129, 140, 248, 0.30);
        border-radius: 14px;
        padding: 18px 20px;
        margin-top: 8px;
    }
    .tip-item {
        background: rgba(15, 23, 42, 0.78);
        border-left: 3px solid #38bdf8;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.86rem;
        color: #e2e8f0;
    }

    .stButton > button, .stDownloadButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.84rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: #141f36;
        color: #f8fafc;
        transition: all 0.18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #38bdf8;
        color: #38bdf8;
        background: #0d1628;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
    }

    [data-testid="stImage"] img, [data-testid="stVideo"] video {
        border-radius: 16px;
        border: 1.5px solid rgba(56, 189, 248, 0.32);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.65);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. SHARED STATE & MEDIAPIPE LOADER
# ---------------------------------------------------------
W_RES, H_RES = 960, 540

@st.cache_resource
def load_holistic_landmarker():
    try:
        base_options = python.BaseOptions(model_asset_path="holistic_landmarker.task")
        options = vision.HolisticLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=0.50,
            min_pose_presence_confidence=0.50,
            min_hand_landmarks_confidence=0.50
        )
        return vision.HolisticLandmarker.create_from_options(options), None
    except Exception as exc:
        return None, str(exc)

detector, model_err = load_holistic_landmarker()

class SharedStageTracker:
    """Thread-safe tracker shared between WebRTC background video thread and Streamlit UI."""
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.heatmap_acc = np.zeros((H_RES, W_RES), dtype=np.float32)
            self.open_frames = 0
            self.closed_frames = 0
            self.balanced_frames = 0
            self.total_samples = 0
            self.zone_counts = {"Left Stage": 0, "Center Stage": 0, "Right Stage": 0}
            self.distance_px = 0.0
            self.hand_motion_events = 0
            self.prev_hip_pt = None
            self.prev_hand_pt = None
            self.last_posture = "Standby"
            self.last_zone = "Center Stage"

    def snapshot(self):
        with self.lock:
            return {
                "heatmap_acc": self.heatmap_acc.copy(),
                "open_frames": self.open_frames,
                "closed_frames": self.closed_frames,
                "balanced_frames": self.balanced_frames,
                "total_samples": self.total_samples,
                "zone_counts": dict(self.zone_counts),
                "distance_px": self.distance_px,
                "hand_motion_events": self.hand_motion_events,
                "last_posture": self.last_posture,
                "last_zone": self.last_zone,
            }

@st.cache_resource
def get_shared_tracker():
    return SharedStageTracker()

tracker = get_shared_tracker()

def as_landmark_list(field):
    if not field:
        return []
    if isinstance(field, (list, tuple)):
        if len(field) > 0 and isinstance(field[0], (list, tuple)):
            return list(field[0])
        return list(field)
    return []

def analyze_speaker_posture(pose_lms):
    if not pose_lms or len(pose_lms) < 17:
        return "Balanced Posture", (56, 189, 248)

    l_sh, r_sh = pose_lms[11], pose_lms[12]
    l_el, r_el = pose_lms[13], pose_lms[14]
    l_wr, r_wr = pose_lms[15], pose_lms[16]

    sh_diff = l_sh.x - r_sh.x
    shoulder_width = max(0.05, abs(sh_diff))

    wrists_visible = (l_wr.y < 0.96 and r_wr.y < 0.96)
    if wrists_visible:
        arm_diff = l_wr.x - r_wr.x
        arm_span = abs(arm_diff)
        arms_crossed = (sh_diff * arm_diff) < -0.02
    else:
        arm_diff = l_el.x - r_el.x
        arm_span = abs(arm_diff)
        arms_crossed = False

    ratio = arm_span / shoulder_width

    if arms_crossed or ratio < 0.85:
        return "Closed Posture", (244, 63, 94)
    elif ratio >= 1.25:
        return "Open Posture", (52, 211, 153)
    return "Balanced Posture", (56, 189, 248)

def render_heatmap_bgr(acc_array):
    norm = cv2.normalize(acc_array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    return norm, colored

def process_frame_live(frame_bgr, view_mode, heat_gain, trail_radius, show_grid, show_pose_dots):
    frame = cv2.resize(frame_bgr, (W_RES, H_RES))
    h, w = H_RES, W_RES
    posture_label = "No Speaker Detected"
    posture_col = (148, 163, 184)
    current_zone = "N/A"

    with tracker.lock:
        heat_acc = tracker.heatmap_acc
        prev_hip = tracker.prev_hip_pt
        prev_hand = tracker.prev_hand_pt

        if detector is not None:
            small_rgb = cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
            result = detector.detect(mp_image)

            pose = as_landmark_list(getattr(result, "pose_landmarks", None))
            if len(pose) >= 13:
                posture_label, posture_col = analyze_speaker_posture(pose)

                tracker.total_samples += 1
                if posture_label == "Open Posture":
                    tracker.open_frames += 1
                elif posture_label == "Closed Posture":
                    tracker.closed_frames += 1
                else:
                    tracker.balanced_frames += 1

                if len(pose) > 24 and pose[23].y < 0.95 and pose[24].y < 0.95:
                    body_x = int(((pose[23].x + pose[24].x) / 2.0) * w)
                    body_y = int(((pose[23].y + pose[24].y) / 2.0) * h)
                else:
                    body_x = int(((pose[11].x + pose[12].x) / 2.0) * w)
                    body_y = int(((pose[11].y + pose[12].y) / 2.0) * h)

                if prev_hip is not None:
                    step_dist = math.hypot(body_x - prev_hip[0], body_y - prev_hip[1])
                    if 3.0 < step_dist < 95.0:
                        tracker.distance_px += step_dist
                tracker.prev_hip_pt = (body_x, body_y)

                if body_x < w // 3:
                    current_zone = "Left Stage"
                elif body_x > (2 * w) // 3:
                    current_zone = "Right Stage"
                else:
                    current_zone = "Center Stage"
                tracker.zone_counts[current_zone] += 1

                spot = np.zeros((h, w), dtype=np.float32)
                if 0 <= body_x < w and 0 <= body_y < h:
                    cv2.circle(spot, (body_x, body_y), trail_radius, float(heat_gain), -1)

                for raw_hand in [
                    getattr(result, "left_hand_landmarks", None),
                    getattr(result, "right_hand_landmarks", None)
                ]:
                    hand_group = as_landmark_list(raw_hand)
                    if len(hand_group) > 0:
                        wrist_pt = hand_group[0]
                        hwx, hwy = int(wrist_pt.x * w), int(wrist_pt.y * h)
                        if prev_hand is not None:
                            h_step = math.hypot(hwx - prev_hand[0], hwy - prev_hand[1])
                            if h_step > 28.0:
                                tracker.hand_motion_events += 1
                        prev_hand = (hwx, hwy)
                        tracker.prev_hand_pt = prev_hand

                        for h_pt in hand_group:
                            hx, hy = int(h_pt.x * w), int(h_pt.y * h)
                            if 0 <= hx < w and 0 <= hy < h:
                                cv2.circle(spot, (hx, hy), 14, float(heat_gain * 0.35), -1)
                                if show_pose_dots:
                                    cv2.circle(frame, (hx, hy), 3, (250, 204, 21), -1)

                spot = cv2.GaussianBlur(spot, (51, 51), 0)
                tracker.heatmap_acc = np.clip(heat_acc + spot, 0, 255)
                heat_acc = tracker.heatmap_acc

                if show_pose_dots:
                    for idx_p in [11, 12, 13, 14, 15, 16, 23, 24]:
                        if idx_p < len(pose):
                            px, py = int(pose[idx_p].x * w), int(pose[idx_p].y * h)
                            cv2.circle(frame, (px, py), 5, posture_col, -1)

        tracker.last_posture = posture_label
        tracker.last_zone = current_zone

    norm_heat, colored_heat = render_heatmap_bgr(heat_acc)

    if view_mode == "Pure Movement Heatmap":
        composed = colored_heat.copy()
    elif view_mode == "Pose Skeleton + Zone Grid":
        composed = frame.copy()
    else:
        mask = (norm_heat > 12).astype(np.uint8)
        heat_overlay = cv2.bitwise_and(colored_heat, colored_heat, mask=mask)
        composed = cv2.addWeighted(frame, 0.78, heat_overlay, 0.65, 0)

    if show_grid:
        cv2.line(composed, (w // 3, 0), (w // 3, h), (148, 163, 184), 1)
        cv2.line(composed, ((2 * w) // 3, 0), ((2 * w) // 3, h), (148, 163, 184), 1)
        cv2.putText(composed, "LEFT ZONE", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (226, 232, 240), 2)
        cv2.putText(composed, "CENTER ZONE", (w // 2 - 55, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (226, 232, 240), 2)
        cv2.putText(composed, "RIGHT ZONE", ((2 * w) // 3 + 18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (226, 232, 240), 2)

    cv2.rectangle(composed, (14, h - 46), (415, h - 14), (10, 15, 28), -1)
    cv2.circle(composed, (30, h - 30), 6, posture_col, -1)
    cv2.putText(
        composed,
        f"{posture_label} | {current_zone}",
        (44, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (248, 250, 252),
        2
    )
    return composed

def build_coaching_report(open_pct, closed_pct, balanced_pct, est_meters, hand_bursts, zone_counts, total_samples):
    if total_samples < 5:
        return (
            0,
            "Insufficient Data",
            ["Start the live camera stream and speak/move for a few seconds to generate personalized coaching suggestions."],
            "TalkVision — Speaker Coaching Report\nStatus: Not enough live frames analyzed yet.\n"
        )

    zone_total = max(1, sum(zone_counts.values()))
    zone_shares = {k: (v / zone_total) * 100.0 for k, v in zone_counts.items()}
    dominant_zone = max(zone_shares, key=zone_shares.get)
    dominant_share = zone_shares[dominant_zone]

    suggestions = []

    if open_pct >= 35.0 and closed_pct <= 25.0:
        posture_pts = 35
        suggestions.append("Strong open body language: you keep your arms and gestures open, projecting confidence and warmth.")
    elif closed_pct > 40.0:
        posture_pts = 15
        suggestions.append("Reduce closed posture: avoid crossing arms or pulling hands tightly inward; open your palms when making key points.")
    else:
        posture_pts = 26
        suggestions.append("Good baseline posture: hold open hand gestures slightly longer during main transitions to lift engagement.")

    if dominant_share > 75.0:
        zone_pts = 18
        suggestions.append(f"Expand zone coverage: you spent {dominant_share:.0f}% of the time in {dominant_zone}. Step into other zones when shifting ideas.")
    else:
        zone_pts = 35
        suggestions.append(f"Balanced zone coverage: you used multiple stage zones (most time in {dominant_zone} at {dominant_share:.0f}%).")

    if est_meters >= 1.5 and hand_bursts >= 5:
        energy_pts = 30
        suggestions.append(f"Dynamic stage presence: {est_meters:.1f} m of movement and {hand_bursts} hand gesture bursts keep attention active.")
    elif est_meters < 0.5 and hand_bursts < 3:
        energy_pts = 14
        suggestions.append("Add purposeful motion: take 1–2 slow steps during key takeaways and use natural hand emphasis instead of staying static.")
    else:
        energy_pts = 23
        suggestions.append("Steady delivery pace: your movement and hand cues are moderate—add a brief pause and step when starting a new point.")

    score = min(100, posture_pts + zone_pts + energy_pts)
    rating = "Stage Ready" if score >= 80 else ("Solid & Improving" if score >= 55 else "Needs Practice")

    report_txt = (
        "==================================================\n"
        "TALKVISION — SPEAKER COACHING REPORT\n"
        "==================================================\n"
        f"Overall Presence Score : {score}/100 ({rating})\n"
        f"Frames Analyzed        : {total_samples}\n"
        f"Open Posture           : {open_pct:.1f}%\n"
        f"Balanced Posture       : {balanced_pct:.1f}%\n"
        f"Closed Posture         : {closed_pct:.1f}%\n"
        f"Estimated Stage Travel : {est_meters:.2f} m\n"
        f"Hand Gesture Bursts    : {hand_bursts}\n"
        f"Zone Coverage          : Left {zone_shares['Left Stage']:.1f}% | "
        f"Center {zone_shares['Center Stage']:.1f}% | Right {zone_shares['Right Stage']:.1f}%\n\n"
        "PERSONALIZED SUGGESTIONS:\n"
        + "\n".join(f"- {s}" for s in suggestions)
        + "\n"
    )
    return score, rating, suggestions, report_txt

# ---------------------------------------------------------
# 3. SIDEBAR CONTROLS & LIVE KPI SUMMARY
# ---------------------------------------------------------
snap_data = tracker.snapshot()
total_s = max(1, snap_data["total_samples"])
open_pct = (snap_data["open_frames"] / total_s) * 100.0
closed_pct = (snap_data["closed_frames"] / total_s) * 100.0
balanced_pct = (snap_data["balanced_frames"] / total_s) * 100.0
est_meters = snap_data["distance_px"] / 180.0

with st.sidebar:
    st.markdown("### 🎛️ Stage & Heatmap Controls")
    stream_mode = st.radio(
        "Live Camera Mode",
        ["Browser WebRTC (Cloud & Local)", "Local OpenCV Webcam"],
        index=0,
        help="Browser WebRTC streams live video from any visitor's browser on Streamlit Cloud or locally."
    )
    view_mode = st.selectbox(
        "Visualization Mode",
        ["Live Camera + Heatmap Overlay", "Pure Movement Heatmap", "Pose Skeleton + Zone Grid"]
    )
    heat_gain = st.slider("Heatmap Intensity Gain", 1.0, 5.0, 2.5, 0.5)
    trail_radius = st.slider("Movement Footprint Size", 24, 70, 42, 2)
    show_grid = st.toggle("Show Stage Zone Grid (L / C / R)", value=True)
    show_pose_dots = st.toggle("Show Body & Hand Landmarks", value=True)

    st.markdown("---")
    st.markdown("### 📊 Live Session KPIs")
    st.metric("Open Posture", f"{open_pct:.1f}%")
    st.metric("Closed Posture", f"{closed_pct:.1f}%")
    st.metric("Stage Travel", f"{est_meters:.1f} m")
    st.metric("Hand Gesture Bursts", f"{snap_data['hand_motion_events']}")

    if st.button("🔄 Reset Session Data"):
        tracker.reset()
        st.rerun()

# ---------------------------------------------------------
# 4. HEADER & STATUS STRIP
# ---------------------------------------------------------
st.markdown("""
<div class="studio-header">
    <div>
        <p class="studio-title">TalkVision — Live Stage Presence & Movement Tracker</p>
        <p class="studio-sub">Presentation Practice Heatmap, Zone Coverage & Personalized Suggestions</p>
    </div>
    <div class="live-pill">● MediaPipe Holistic + WebRTC</div>
</div>
""", unsafe_allow_html=True)

if model_err:
    st.warning(f"MediaPipe Holistic engine warning: {model_err}")

top1, top2, top3, top4 = st.columns([1.15, 1.35, 1.25, 1.25])
with top1:
    run_local_cam = st.toggle("📷 Local Webcam Toggle", value=True)
with top2:
    posture_box = st.empty()
    posture_box.markdown(f"<div class='kpi-box'>Posture: <strong>{snap_data['last_posture']}</strong></div>", unsafe_allow_html=True)
with top3:
    zone_box = st.empty()
    zone_box.markdown(f"<div class='kpi-box'>Active Zone: <strong>{snap_data['last_zone']}</strong></div>", unsafe_allow_html=True)
with top4:
    open_box = st.empty()
    open_box.markdown(f"<div class='kpi-box'>Open Posture: <strong>{open_pct:.0f}%</strong></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. THREE TABS: STAGE STUDIO | ANALYTICS & REPORT | USER GUIDE
# ---------------------------------------------------------
tab_studio, tab_report, tab_guide = st.tabs([
    "🎥 Stage Studio",
    "📈 Analytics, Report & Export",
    "📖 User Guide"
])

with tab_studio:
    if stream_mode == "Browser WebRTC (Cloud & Local)":
        st.caption("Click **START** below and allow camera access in your browser for live real-time movement & posture tracking.")

        class TalkVisionProcessor(VideoProcessorBase):
            def __init__(self, v_mode, h_gain, t_rad, s_grid, s_dots):
                self.v_mode = v_mode
                self.h_gain = h_gain
                self.t_rad = t_rad
                self.s_grid = s_grid
                self.s_dots = s_dots

            def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                img_bgr = frame.to_ndarray(format="bgr24")
                mirrored = cv2.flip(img_bgr, 1)
                out_bgr = process_frame_live(
                    mirrored, self.v_mode, self.h_gain, self.t_rad, self.s_grid, self.s_dots
                )
                return av.VideoFrame.from_ndarray(out_bgr, format="bgr24")

        webrtc_streamer(
            key="talkvision-live-webrtc",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: TalkVisionProcessor(
                view_mode, heat_gain, trail_radius, show_grid, show_pose_dots
            ),
            media_stream_constraints={"video": {"width": {"ideal": 960}, "height": {"ideal": 540}}, "audio": False},
            async_processing=True,
        )
        st.markdown("#### 🔥 Latest Session Heatmap Snapshot")
        _, cur_heat = render_heatmap_bgr(snap_data["heatmap_acc"])
        st.image(cv2.cvtColor(cur_heat, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

    else:
        video_slot = st.empty()
        if run_local_cam:
            notice = st.info("📷 Initializing local webcam for live tracking...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

            ret, warm = cap.read()
            if not ret or warm is None:
                notice.error("❌ Unable to access local webcam. Close other camera apps or switch to Browser WebRTC.")
            else:
                notice.empty()
                frame_count = 0
                try:
                    while run_local_cam and cap.isOpened():
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            break

                        mirrored = cv2.flip(frame, 1)
                        composed = process_frame_live(
                            mirrored, view_mode, heat_gain, trail_radius, show_grid, show_pose_dots
                        )
                        cur = tracker.snapshot()

                        frame_count += 1
                        if frame_count % 6 == 0:
                            t_now = max(1, cur["total_samples"])
                            live_open = (cur["open_frames"] / t_now) * 100.0
                            posture_box.markdown(f"<div class='kpi-box'>Posture: <strong>{cur['last_posture']}</strong></div>", unsafe_allow_html=True)
                            zone_box.markdown(f"<div class='kpi-box'>Active Zone: <strong>{cur['last_zone']}</strong></div>", unsafe_allow_html=True)
                            open_box.markdown(f"<div class='kpi-box'>Open Posture: <strong>{live_open:.0f}%</strong></div>", unsafe_allow_html=True)

                        _, jpeg_bytes = cv2.imencode(".jpg", composed, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                        video_slot.image(jpeg_bytes.tobytes(), use_container_width=True)
                finally:
                    cap.release()
        else:
            st.info("Local camera is paused. Showing saved session heatmap.")
            _, saved_heat = render_heatmap_bgr(snap_data["heatmap_acc"])
            video_slot.image(cv2.cvtColor(saved_heat, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

with tab_report:
    st.markdown("### 📊 Posture & Stage Zone Breakdown")
    posture_df = pd.DataFrame({
        "Posture Category": ["Open Posture", "Balanced Posture", "Closed Posture"],
        "Share (%)": [
            round((snap_data["open_frames"] / total_s) * 100.0, 1),
            round((snap_data["balanced_frames"] / total_s) * 100.0, 1),
            round((snap_data["closed_frames"] / total_s) * 100.0, 1),
        ]
    })

    zone_total = max(1, sum(snap_data["zone_counts"].values()))
    zone_df = pd.DataFrame({
        "Stage Zone": list(snap_data["zone_counts"].keys()),
        "Frames": list(snap_data["zone_counts"].values()),
        "Time Share (%)": [round((v / zone_total) * 100.0, 1) for v in snap_data["zone_counts"].values()]
    })

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Posture Distribution (%)**")
        st.bar_chart(posture_df.set_index("Posture Category"))
        st.dataframe(posture_df, use_container_width=True, hide_index=True)
    with c_right:
        st.markdown("**Stage Zone Coverage**")
        st.bar_chart(zone_df.set_index("Stage Zone")["Time Share (%)"])
        st.dataframe(zone_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 🧠 Speaker Coaching Report & Suggestions")
    score_val, rating_label, tips_list, report_text = build_coaching_report(
        open_pct, closed_pct, balanced_pct, est_meters,
        snap_data["hand_motion_events"], snap_data["zone_counts"],
        snap_data["total_samples"]
    )

    st.markdown(f"""
    <div class="report-box">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <strong style="font-size:1.05rem; color:#38bdf8;">Overall Presence Score: {score_val} / 100</strong>
            <span style="background:rgba(129,140,248,0.18); border:1px solid rgba(129,140,248,0.45); color:#a5b4fc; padding:4px 12px; border-radius:999px; font-size:0.82rem; font-weight:600;">{rating_label}</span>
        </div>
        {''.join(f"<div class='tip-item'>💡 {tip}</div>" for tip in tips_list)}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💾 Export Report, Heatmap & CSV")
    _, export_heat = render_heatmap_bgr(snap_data["heatmap_acc"])
    pil_img = Image.fromarray(cv2.cvtColor(export_heat, cv2.COLOR_BGR2RGB))
    img_buf = io.BytesIO()
    pil_img.save(img_buf, format="PNG")

    summary_csv = pd.DataFrame([{
        "presence_score": score_val,
        "rating": rating_label,
        "total_frames": snap_data["total_samples"],
        "open_posture_pct": round(open_pct, 2),
        "balanced_posture_pct": round(balanced_pct, 2),
        "closed_posture_pct": round(closed_pct, 2),
        "movement_distance_px": round(snap_data["distance_px"], 1),
        "estimated_distance_m": round(est_meters, 2),
        "hand_gesture_bursts": snap_data["hand_motion_events"]
    }]).to_csv(index=False).encode("utf-8")

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="⬇️ Download Coaching Report (TXT)",
            data=report_text.encode("utf-8"),
            file_name=f"talkvision_coaching_report_{int(time.time())}.txt",
            mime="text/plain"
        )
    with d2:
        st.download_button(
            label="⬇️ Download Heatmap (PNG)",
            data=img_buf.getvalue(),
            file_name=f"talkvision_heatmap_{int(time.time())}.png",
            mime="image/png"
        )
    with d3:
        st.download_button(
            label="⬇️ Download Metrics (CSV)",
            data=summary_csv,
            file_name=f"talkvision_metrics_{int(time.time())}.csv",
            mime="text/csv"
        )

with tab_guide:
    st.markdown("### 📖 How to Use TalkVision")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">1. Live Browser WebRTC</div>
            <p class="info-card-text">Keep <strong>Browser WebRTC</strong> selected on Streamlit Cloud so any visitor can click <strong>START</strong>, allow browser camera permission, and stream live video.</p>
        </div>
        """, unsafe_allow_html=True)
    with g2:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">2. Movement & Posture</div>
            <p class="info-card-text">Move across <strong>Left</strong>, <strong>Center</strong>, and <strong>Right</strong> zones while speaking. Open arms show <strong>Open Posture</strong>; crossing arms or pulling hands tight shows <strong>Closed Posture</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    with g3:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">3. Coaching & Exports</div>
            <p class="info-card-text">Open the <strong>Analytics, Report & Export</strong> tab to review your score, personalized suggestions, and download your report (TXT), heatmap (PNG), or CSV.</p>
        </div>
        """, unsafe_allow_html=True)
