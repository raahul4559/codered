import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sounddevice as sd
import threading
import sys

# --- 1. AUDIO-BASED SPEAKER DETECTION (VAD) ---
class SpeakerDetector:
    """
    Real-time audio stream processor using sounddevice to compute RMS energy 
    for Voice Activity Detection (VAD).
    """
    def __init__(self, device=None, samplerate=16000, blocksize=1024, energy_threshold=0.03):
        self.device = device
        self.sr = samplerate
        self.bs = blocksize
        self.energy_threshold = energy_threshold
        self._running = False
        self._energy = 0.0
        self._lock = threading.Lock()
        self.stream = None

    def _callback(self, indata, frames, time_info, status):
        # Callback runs in a separate thread, computes RMS energy
        if status:
            pass
        # Take the first channel for mono energy calculation
        audio = indata[:, 0]
        # Calculate Root Mean Square (RMS) energy
        rms = np.sqrt(np.mean(np.square(audio.astype(np.float32))))
        with self._lock:
            self._energy = rms

    def start(self):
        if self._running:
            return
        self._running = True
        # Initialize and start the audio stream
        self.stream = sd.InputStream(device=self.device, channels=1, samplerate=self.sr,
                                     blocksize=self.bs, callback=self._callback)
        self.stream.start()

    def stop(self):
        if not self._running:
            return
        self.stream.stop()
        self.stream.close()
        self._running = False

    def get_latest_energy(self):
        with self._lock:
            return self._energy

    def is_speaking(self):
        # Apply configurable energy threshold to determine speaking status
        return self.get_latest_energy() > self.energy_threshold
# --- END SpeakerDetector Class ---


# ---------- 5. Real-Time User Controls & Feedback (Parameters) ----------
CAM_INDEX = 0             # 0 = built-in camera. Change if 0 fails.
MIN_DETECT_CONF = 0.6
INITIAL_ZOOM = 0.4       # Base zoom (slightly above 1.0 is minimal zoom)
SMOOTHING_ALPHA = 0.85    # Jitter reduction
FRAME_WIDTH = 2160
FRAME_HEIGHT = 1080

# --- 3. Digital Zooming (Dynamic Control Parameters) ---
MAX_ZOOM_LEVEL = 2.5     # Maximum zoom level when speaking
ZOOM_RATE_IN = 0.02      # Speed at which zoom increases (smooth transition)
ZOOM_RATE_OUT = 0.01     # Speed at which zoom decreases (smooth transition)
AUDIO_ENERGY_THRESHOLD = 0.03 # Threshold for VAD (adjustable)
# ------------------------------------------------------------------------

# Initialize MediaPipe components
Mp_face = mp.solutions.face_detection
Mp_draw = mp.solutions.drawing_utils

def clamp(v, a, b):
    """Ensures a value v stays within the range [a, b]."""
    return max(a, min(b, v))

def main():
    parser = argparse.ArgumentParser(description="Real-time Audio-Visual Auto-Framing Camera System.")
    parser.add_argument("--audio", action="store_true",
                        help="Enable audio detection (VAD) to prioritize active speaker.")
    args = parser.parse_args()

    # Camera Setup
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera at index {CAM_INDEX}. Check index or permissions.")
        return

    # Speaker Detector Setup (Component 1)
    speaker = None
    if args.audio:
        try:
            speaker = SpeakerDetector(energy_threshold=AUDIO_ENERGY_THRESHOLD)
            speaker.start()
            print(f"[INFO] Speaker detection started. Threshold: {AUDIO_ENERGY_THRESHOLD}")
        except Exception as e:
            print(f"[WARN] Speaker detection failed to start: {e}. Running without audio override.")
            speaker = None

    # State variables
    zoom = INITIAL_ZOOM                  # Base zoom level
    current_zoom_level = INITIAL_ZOOM    # Dynamic zoom level (starts low)
    
    smoothing_on = True
    smoothing_alpha = SMOOTHING_ALPHA
    smooth_cx = None # Smoothed center X (for Component 2)
    smooth_cy = None # Smoothed center Y
    overlay = True
    autoframe_on = True
    multi_face_mode = False 
    last_frame_time = time.time()
    
    # 2. Computer Vision Face Detection & Tracking
    with Mp_face.FaceDetection(min_detection_confidence=MIN_DETECT_CONF) as face_detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed.")
                break

            h, w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_detector.process(frame_rgb)

            target_box = None
            speaking_detected = speaker and speaker.is_speaking() # Status for Component 1

            # --- Target Face Selection (Component 2) ---
            if results.detections:
                # Always find the largest/most prominent face to track
                max_area = -1
                chosen_detection = None
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    area = bbox.width * bbox.height
                    if area > max_area:
                        max_area = area
                        chosen_detection = det
                
                if chosen_detection:
                    bbox = chosen_detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    cx = x + bw // 2
                    cy = y + bh // 2
                    target_box = (x, y, bw, bh, cx, cy)
            
            # --- 4. Audio-Visual Fusion Logic & 3. Dynamic Zoom Control ---
            
            if target_box is not None and speaking_detected:
                # Fusion Rule 1: Face detected AND Speech detected -> ZOOM IN
                current_zoom_level += ZOOM_RATE_IN
                current_zoom_level = min(current_zoom_level, MAX_ZOOM_LEVEL)
            else:
                # Fusion Rule 2 & 3: No speech OR No face -> ZOOM OUT
                current_zoom_level -= ZOOM_RATE_OUT
                current_zoom_level = max(current_zoom_level, INITIAL_ZOOM)
            
            # Decide if we frame/zoom (Active Zooming only if zoom level is significantly high)
            is_actively_zooming = autoframe_on and target_box is not None and (current_zoom_level > INITIAL_ZOOM + 0.05)
            
            
            # --- Framing and Display ---
            if not is_actively_zooming:
                # Show base frame (slightly zoomed or full frame)
                out_frame = frame.copy()
                
                # Apply base zoom (current_zoom_level) even when idle, centered, for smooth transition
                if current_zoom_level > 1.01 and h > 0 and w > 0:
                    box_size_base = int(min(w, h) / current_zoom_level)
                    crop_base = frame[h//2 - box_size_base//2 : h//2 + box_size_base//2, 
                                      w//2 - box_size_base//2 : w//2 + box_size_base//2]
                    if crop_base.size != 0:
                         out_frame = cv2.resize(crop_base, (w, h))
                
                # Overlay target box in yellow if detected but not zooming
                if target_box is not None and overlay:
                    x, y, bw, bh, cx, cy = target_box
                    cv2.rectangle(out_frame, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
                
                status_text = "IDLE (Not Zooming)"
                color_status = (0, 255, 255) # Yellow/Cyan
                
                cv2.putText(out_frame, status_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_status, 2)

            else:
                # --- ACTIVE Auto-Framing and Zoom (Component 3) ---
                x, y, bw, bh, cx, cy = target_box
                box_size = int(min(w, h) / current_zoom_level) 

                # Implement temporal smooth tracking (Component 2)
                if smooth_cx is None or not smoothing_on:
                    smooth_cx, smooth_cy = cx, cy
                else:
                    smooth_cx = int(smoothing_alpha * smooth_cx + (1.0 - smoothing_alpha) * cx)
                    smooth_cy = int(smoothing_alpha * smooth_cy + (1.0 - smoothing_alpha) * cy)

                # Compute crop coordinates and clamp (Component 3)
                x1 = clamp(int(smooth_cx - box_size // 2), 0, w - 1)
                y1 = clamp(int(smooth_cy - box_size // 2), 0, h - 1)
                x2 = clamp(int(smooth_cx + box_size // 2), x1 + 10, w)
                y2 = clamp(int(smooth_cy + box_size // 2), y1 + 10, h)

                crop = frame[y1:y2, x1:x2]
                
                if crop.size == 0: out_frame = frame.copy()
                else: out_frame = cv2.resize(crop, (w, h))

                if overlay:
                    # Draw scaled green box (Component 5 feedback)
                    scale_x = w / (x2 - x1)
                    scale_y = h / (y2 - y1)
                    Rx = int((x - x1) * scale_x)
                    Ry = int((y - y1) * scale_y)
                    Rbw = int(bw * scale_x)
                    Rbh = int(bh * scale_y)
                    cv2.rectangle(out_frame, (Rx, Ry), (Rx + Rbw, Ry + Rbh), (0, 255, 0), 2)

                cv2.putText(out_frame, "ZOOM: ACTIVE (Speaking)", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


            # --- 5. Real-Time User Controls & Feedback (Display) ---
            now = time.time()
            fps = 1.0 / (now - last_frame_time) if now != last_frame_time else 0.0
            last_frame_time = now
            
            cv2.putText(out_frame, f"FPS: {fps:.1f} Zoom: {current_zoom_level:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Audio-Visual Auto-Framing System", out_frame)

            # --- Key Controls (Component 5) ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('z'): autoframe_on = not autoframe_on
            elif key == ord('s'): 
                smoothing_on = not smoothing_on
                if not smoothing_on: smooth_cx, smooth_cy = None, None
            elif key == ord('o'): overlay = not overlay
            elif key == ord('m'): multi_face_mode = not multi_face_mode
            elif key == ord('+') or key == ord('='): MAX_ZOOM_LEVEL = min(5.0, MAX_ZOOM_LEVEL + 0.2)
            elif key == ord('-') or key == ord('_'): MAX_ZOOM_LEVEL = max(1.5, MAX_ZOOM_LEVEL - 0.2)
            elif key == ord('r'): current_zoom_level = INITIAL_ZOOM
    
    # --- Cleanup ---
    cap.release()
    if speaker: speaker.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()