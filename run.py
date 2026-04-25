"""
run.py  —  ProctorAI  |  Just run:  python run.py
==================================================
Starts Flask web server + AI detection in one command.
Browser opens automatically at http://localhost:5000
Login: admin / admin123
"""

import cv2
import mediapipe as mp
import threading
import time
import math
import datetime
import os
import sys
import webbrowser
import signal

from flask import (Flask, render_template, Response,
                   request, redirect, url_for, session, jsonify)

# ══════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════
CAMERA_INDEX        = 0
NO_FACE_THRESHOLD   = 4.0    # seconds of no face before alert
HEAD_YAW_THRESHOLD  = 20.0   # degrees before head-turn alert
HEAD_PITCH_THRESHOLD= 15.0
HEAD_ALERT_COOLDOWN = 3.0    # seconds between head-turn alerts
MULTI_FACE_COOLDOWN = 5.0
YOLO_EVERY_N_FRAMES = 5      # run YOLO every N frames
PHONE_CONF_THRESH   = 0.35
PHONE_COOLDOWN      = 4.0

# ══════════════════════════════════════════════════════
# FLASK APP
# ══════════════════════════════════════════════════════
app = Flask(__name__)
app.secret_key = "proctorAI-secret-2024"
USERS = {"admin": "admin123"}

# ── Shared state (Flask + AI thread both access these) ──
_lock           = threading.Lock()
_alerts         = []
_alert_id       = 1
_stats          = {"total": 0, "phone": 0, "face": 0, "head": 0}
_session_active = False

# Shared camera frame (AI writes, Flask reads for stream)
_latest_frame   = None
_frame_lock     = threading.Lock()

# ─────────────────────────────────────────────
# Auth decorator
# ─────────────────────────────────────────────
from functools import wraps
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────
# Alert helper (thread-safe)
# ─────────────────────────────────────────────
def add_alert(alert_type, details="", confidence=None):
    global _alert_id, _latest_frame

    with _lock:
        if not _session_active:
            return

        now_time = datetime.datetime.now()
        now_str  = now_time.strftime("%H:%M:%S")

        # 📸 Save snapshot
        img_path = None
        if _latest_frame is not None:
            os.makedirs("static/snaps", exist_ok=True)
            filename = f"snap_{_alert_id}_{int(time.time())}.jpg"
            img_path = f"snaps/{filename}"
            full_path = os.path.join("static", img_path)
            cv2.imwrite(full_path, _latest_frame)

        alert = {
            "id":         _alert_id,
            "type":       alert_type,
            "details":    details,
            "confidence": confidence,
            "timestamp":  now_str,
            "image":      img_path   # 👈 NEW
        }

        _alerts.append(alert)
        _alert_id += 1
        _stats["total"] += 1

        if "Phone" in alert_type: _stats["phone"] += 1
        elif "Face" in alert_type: _stats["face"] += 1
        elif "Head" in alert_type: _stats["head"] += 1

        print(f"  [ALERT] {alert_type} — {details}")

# ─────────────────────────────────────────────
# MJPEG stream (serves latest annotated frame)
# ─────────────────────────────────────────────
def generate_frames():
    while True:
        with _frame_lock:
            frame = _latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")
        time.sleep(1 / 30)

# ══════════════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════════════
@app.route("/")
def index():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "").strip()
        if USERS.get(u) == p:
            session["user"] = u
            return redirect(url_for("dashboard"))
        error = "Invalid credentials. Please try again."
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session["user"])

@app.route("/video_feed")
@login_required
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/report")
@login_required
def report():
    with _lock:
        snapshot = list(_alerts)
    generated = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return render_template("report.html",
                           user=session["user"],
                           generated=generated,
                           alerts=snapshot)

@app.route("/api/session/start", methods=["POST"])
@login_required
def api_session_start():
    global _session_active, _alert_id
    with _lock:
        _session_active = True
        _alerts.clear()
        _alert_id = 1
        _stats.update({"total":0,"phone":0,"face":0,"head":0})
    print("\n  [SESSION] Started — detection active\n")
    return jsonify({"status": "started"})

@app.route("/api/session/stop", methods=["POST"])
@login_required
def api_session_stop():
    global _session_active
    with _lock:
        _session_active = False
    print("\n  [SESSION] Stopped\n")
    return jsonify({"status": "stopped"})

@app.route("/api/alerts")
@login_required
def api_alerts():
    with _lock:
        return jsonify(list(_alerts)[-50:])

@app.route("/api/stats")
@login_required
def api_stats():
    with _lock:
        return jsonify(dict(_stats))

# ══════════════════════════════════════════════════════
# AI DETECTION THREAD
# ══════════════════════════════════════════════════════
def ai_detection_thread():
    global _latest_frame

    print("  [AI] Loading MediaPipe face mesh…")
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=4,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_draw   = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    print("  [AI] MediaPipe ready ✓")

    # Try YOLO
    yolo_model     = None
    yolo_available = False
    try:
        from ultralytics import YOLO
        import os
        model_path = "yolov8n.pt"
        if not os.path.exists(model_path):
            print("  [AI] YOLO model not found, downloading...")
            yolo_model = YOLO(model_path)   # will download once
        else:
            print("  [AI] YOLO model found locally ✓")
            yolo_model = YOLO(model_path)
        yolo_available = True
        print("  [AI] YOLOv8 ready ✓ — phone detection active")
    except Exception as e:
        print(f"  [AI] YOLOv8 not available ({e}) — phone detection disabled")

    # Open camera
    print(f"  [AI] Opening camera {CAMERA_INDEX}…")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"  [AI] ERROR: Cannot open camera {CAMERA_INDEX}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"  [AI] Camera opened ✓  ({int(cap.get(3))}x{int(cap.get(4))})")
    print("\n  ✅ ProctorAI fully running — go to http://localhost:5000\n")

    # State
    last_face_seen   = time.time()
    no_face_alerted  = False
    last_head_alert  = 0.0
    last_multi_alert = 0.0
    last_phone_alert = 0.0
    frame_count      = 0

    def get_head_pose(landmarks, w, h):
        """Returns (yaw_deg, pitch_deg) from 468-landmark face mesh."""
        nose     = landmarks[4]
        l_eye    = landmarks[33]
        r_eye    = landmarks[263]
        chin     = landmarks[152]
        l_mouth  = landmarks[61]
        r_mouth  = landmarks[291]
        cx       = (l_eye.x + r_eye.x) / 2
        cy       = (l_eye.y + r_eye.y) / 2
        eye_w    = abs(r_eye.x - l_eye.x) + 1e-6
        yaw      = math.degrees(math.atan2(nose.x - cx, eye_w * 0.5))
        face_h   = abs(chin.y - cy) + 1e-6
        m_mid_y  = (l_mouth.y + r_mouth.y) / 2
        pitch    = math.degrees(math.atan2(-( nose.y - (cy + m_mid_y) / 2), face_h * 0.5))
        return yaw, pitch

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        frame_count += 1
        now = time.time()
        h, w = frame.shape[:2]

        # ── MediaPipe face detection ─────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = face_mesh.process(rgb)
        rgb.flags.writeable = True

        num_faces = len(results.multi_face_landmarks) if results.multi_face_landmarks else 0
        yaw = pitch = 0.0

        if num_faces == 0:
            elapsed = now - last_face_seen
            cv2.putText(frame, f"NO FACE  {elapsed:.1f}s",
                        (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 255), 2)
            if elapsed >= NO_FACE_THRESHOLD and not no_face_alerted:
                add_alert("Face Absent",
                          f"No face detected for {elapsed:.1f}s",
                          confidence=0.95)
                no_face_alerted = True
        else:
            last_face_seen  = now
            no_face_alerted = False

            # Multiple faces
            if num_faces > 1 and (now - last_multi_alert) > MULTI_FACE_COOLDOWN:
                add_alert("Face Multiple",
                          f"{num_faces} faces detected simultaneously",
                          confidence=round(min(0.99, 0.7 + num_faces * 0.05), 2))
                last_multi_alert = now

            # Head pose
            lm = results.multi_face_landmarks[0].landmark
            yaw, pitch = get_head_pose(lm, w, h)

            if (abs(yaw) > HEAD_YAW_THRESHOLD or abs(pitch) > HEAD_PITCH_THRESHOLD) \
               and (now - last_head_alert) > HEAD_ALERT_COOLDOWN:
                if abs(yaw) >= abs(pitch):
                    direction = "right" if yaw > 0 else "left"
                    detail    = f"Looking {direction} (yaw={yaw:+.1f}°)"
                else:
                    direction = "up" if pitch > 0 else "down"
                    detail    = f"Looking {direction} (pitch={pitch:+.1f}°)"
                conf = round(min(0.99, 0.55 + max(abs(yaw), abs(pitch)) / 80), 2)
                add_alert("Head Turn", detail, confidence=conf)
                last_head_alert = now

            # Draw face mesh on first face
            for fl in results.multi_face_landmarks:
                mp_draw.draw_landmarks(
                    image=frame, landmark_list=fl,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style(),
                )

        # ── YOLO phone detection ─────────────────────────
        if yolo_available and frame_count % YOLO_EVERY_N_FRAMES == 0:
            yolo_res = yolo_model(frame, verbose=False,
                                  conf=PHONE_CONF_THRESH, classes=[67])
            for r in yolo_res:
                for box in r.boxes:
                    conf     = float(box.conf[0])
                    cls_name = yolo_model.names[int(box.cls[0])].lower()
                    if "phone" not in cls_name:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 255), 2)
                    cv2.putText(frame, f"PHONE {conf:.0%}",
                                (x1, max(y1 - 8, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 255), 2)
                    if (now - last_phone_alert) > PHONE_COOLDOWN:
                        add_alert("Phone Detected",
                                  "Mobile device visible in frame",
                                  confidence=round(conf, 2))
                        last_phone_alert = now

        # ── HUD overlay ──────────────────────────────────
        # Top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 44), (10, 20, 36), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, "ProctorAI", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.putText(frame,
                    f"Faces:{num_faces}  Yaw:{yaw:+.1f}  Pitch:{pitch:+.1f}",
                    (160, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)
        cv2.putText(frame, time.strftime("%H:%M:%S"),
                    (w - 90, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (74, 106, 138), 1)

        # Bottom status
        with _lock:
            active = _session_active
        status_txt   = "SESSION ACTIVE" if active else "SESSION INACTIVE"
        status_color = (0, 220, 80) if active else (74, 106, 138)
        cv2.putText(frame, status_txt, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1)

        # Push annotated frame for MJPEG stream
        with _frame_lock:
            _latest_frame = frame.copy()

    cap.release()

# ══════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*52)
    print("  ProctorAI — Starting…")
    print("═"*52)

    # Ensure templates folder exists next to this file
    base = os.path.dirname(os.path.abspath(__file__))
    tmpl = os.path.join(base, "templates")
    if not os.path.isdir(tmpl):
        print(f"  ERROR: 'templates/' folder not found at {base}")
        print("  Make sure login.html, dashboard.html, report.html are inside templates/")
        sys.exit(1)

    # Start AI detection in a background daemon thread
    ai_thread = threading.Thread(target=ai_detection_thread, daemon=True)
    ai_thread.start()

    # Open browser after short delay (let Flask bind first)
    def open_browser():
        time.sleep(2.0)
        webbrowser.open("http://localhost:5000")
    threading.Thread(target=open_browser, daemon=True).start()

    # Graceful Ctrl+C
    def shutdown(sig, frame):
        print("\n\n  [SHUTDOWN] Stopping ProctorAI…")
        sys.exit(0)
    signal.signal(signal.SIGINT, shutdown)

    print("  Starting Flask on http://localhost:5000")
    print("  Browser will open automatically…")
    print("  Press Ctrl+C to stop.\n")

    # Run Flask (use_reloader=False so AI thread isn't doubled)
    app.run(host="0.0.0.0", port=5000, debug=False,
            threaded=True, use_reloader=False)
