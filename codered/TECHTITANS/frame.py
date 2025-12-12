import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sounddevice as sd
import threading

# --- SPEAKER DETECTOR CLASS (Integration of your code) ---
class SpeakerDetector:
    def __init__(self, device=None, samplerate=16000, blocksize=1024, energy_threshold=0.01):
        self.device = device
        self.sr = samplerate
        self.bs = blocksize
        self.energy_threshold = energy_threshold
        self._running = False
        self._energy = 0.0
        self._lock = threading.Lock()
        self.stream = None

    def _callback(self, indata, frames, time_info, status):
        # Audio processing callback function (runs in separate thread)
        if status:
            pass
        # mono: take first channel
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
        # Stop and close the audio stream
        self.stream.stop()
        self.stream.close()
        self._running = False

    def get_latest_energy(self):
        with self._lock:
            return self._energy

    def is_speaking(self):
        # Check if audio energy exceeds the threshold
        return self.get_latest_energy() > self.energy_threshold
# --- END SpeakerDetector Class ---


# ---------- User parameters ----------
# ⚠️ ACTION: Change CAM_INDEX if 0 fails.
CAM_INDEX = 0             
MIN_DETECT_CONF = 0.6
INITIAL_ZOOM = 0.5        
SMOOTHING_ALPHA = 0.85    
FRAME_WIDTH = 2160
FRAME_HEIGHT = 1080
# AUDIO PARAMETERS
AUDIO_ENERGY_THRESHOLD = 0.03 # Adjust this value (0.01 to 0.1) based on mic sensitivity
# -------------------------------------

# --- DYNAMIC ZOOM CONTROL PARAMETERS ---
MAX_ZOOM_LEVEL = 2.5     # Maximum zoom level when speaking
ZOOM_RATE_IN = 0.02      # Speed at which zoom increases per frame (0.01 to 0.05)
ZOOM_RATE_OUT = 0.01     # Speed at which zoom decreases per frame
AUDIO_ENERGY_THRESHOLD = 0.03 # Audio threshold for VAD
# -------------------------------------

# Initialize MediaPipe components
Mp_face = mp.solutions.face_detection
Mp_draw = mp.solutions.drawing_utils

def clamp(v, a, b):
    """Clamps a value v between a minimum (a) and maximum (b)."""
    return max(a, min(b, v))

def main():
    parser = argparse.ArgumentParser(description="Real-time Audio-Visual Auto-Framing Camera System.")
    # The --audio flag is now the main switch for audio integration
    parser.add_argument("--audio", action="store_true",
                        help="Enable audio detection to prioritize active speaker.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera at index {CAM_INDEX}. Check index or permissions.")
        return

    # --- Speaker Detector Setup ---
    speaker = None
    if args.audio:
        try:
            # Initialize and start the custom SpeakerDetector
            speaker = SpeakerDetector(energy_threshold=AUDIO_ENERGY_THRESHOLD)
            speaker.start()
            print(f"[INFO] Speaker detection started. Threshold: {AUDIO_ENERGY_THRESHOLD}")
        except Exception as e:
            print(f"[WARN] Speaker detection failed to start: {e}. Running without audio override.")
            speaker = None

    # State variables
    zoom = INITIAL_ZOOM
    smoothing_on = True
    smoothing_alpha = SMOOTHING_ALPHA
    smooth_cx = None
    smooth_cy = None
    overlay = True
    autoframe_on = True
    multi_face_mode = False 
    last_frame_time = time.time()
    
    # Tracking states
    speaking_detected = False
    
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
            
            # Check audio status
            if speaker and speaker.is_speaking():
                speaking_detected = True
            else:
                speaking_detected = False

            # --- Face Selection Logic ---
            if results.detections:
                
                # --- AUDIO OVERRIDE LOGIC ---
                # If audio is detected, we keep the existing policy (e.g., target largest face)
                # and prioritize zooming only on that face. 
                
                # Policy: choose largest face area (most prominent/closest)
                max_area = -1
                chosen_detection = None
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    area = bbox.width * bbox.height
                    if area > max_area:
                        max_area = area
                        chosen_detection = det
                
                # --- VISUAL TRACKING ---
                if chosen_detection:
                    bbox = chosen_detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    cx = x + bw // 2
                    cy = y + bh // 2
                    target_box = (x, y, bw, bh, cx, cy)
            
            # --- Framing and Display Logic ---
            # Auto-framing is only ENABLED if a target is found AND (audio is NOT enabled OR audio detects speech)
            
            perform_autoframe = autoframe_on and target_box is not None and (not args.audio or speaking_detected)
            
            if not perform_autoframe:
                # Show original frame
                out_frame = frame.copy()
                
                if overlay and results.detections:
                    for det in results.detections:
                        Mp_draw.draw_detection(out_frame, det)
                
                # Display status: NO ZOOM
                status_text = "NO ZOOM (Idle)" if target_box is None else "NO ZOOM (Waiting for Speech)"
                color_status = (0, 0, 255) # Red/Blue
                
                # Show FPS
                now = time.time()
                fps = 1.0 / (now - last_frame_time) if now != last_frame_time else 0.0
                last_frame_time = now
                cv2.putText(out_frame, status_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_status, 2)
                cv2.putText(out_frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                cv2.imshow("Auto-Framed Camera", out_frame)

            else:
                # --- Perform Auto-Framing and Zoom ---
                x, y, bw, bh, cx, cy = target_box
                box_size = int(min(w, h) / zoom) 

                # Smoothing center
                if smooth_cx is None or not smoothing_on:
                    smooth_cx = cx
                    smooth_cy = cy
                else:
                    smooth_cx = int(smoothing_alpha * smooth_cx + (1.0 - smoothing_alpha) * cx)
                    smooth_cy = int(smoothing_alpha * smooth_cy + (1.0 - smoothing_alpha) * cy)

                # Compute crop coordinates and clamp
                x1 = clamp(int(smooth_cx - box_size // 2), 0, w - 1)
                y1 = clamp(int(smooth_cy - box_size // 2), 0, h - 1)
                x2 = clamp(int(smooth_cx + box_size // 2), x1 + 10, w)
                y2 = clamp(int(smooth_cy + box_size // 2), y1 + 10, h)

                crop = frame[y1:y2, x1:x2]
                
                if crop.size == 0:
                    out_frame = frame.copy()
                else:
                    out_frame = cv2.resize(crop, (w, h))

                if overlay:
                    # Draw scaled box on the zoomed output
                    scale_x = w / (x2 - x1)
                    scale_y = h / (y2 - y1)
                    Rx = int((x - x1) * scale_x)
                    Ry = int((y - y1) * scale_y)
                    Rbw = int(bw * scale_x)
                    Rbh = int(bh * scale_y)
                    
                    # Green box indicates ACTIVE TRACKING
                    cv2.rectangle(out_frame, (Rx, Ry), (Rx + Rbw, Ry + Rbh), (0, 255, 0), 2)

                # Show FPS and Zoom level
                now = time.time()
                fps = 1.0 / (now - last_frame_time) if now != last_frame_time else 0.0
                last_frame_time = now
                
                cv2.putText(out_frame, f"FPS: {fps:.1f} Zoom: {zoom:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(out_frame, "ZOOM: ACTIVE (Speaking)", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Auto-Framed Camera", out_frame)

            # --- Key Controls ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            # ... (omitted remaining key controls for brevity)
            elif key == ord('z'):
                autoframe_on = not autoframe_on
                print(f"Auto-Framing Toggled: {autoframe_on}")
            elif key == ord('s'):
                smoothing_on = not smoothing_on
                if not smoothing_on:
                    smooth_cx = None
                    smooth_cy = None
                print(f"Smoothing Toggled: {smoothing_on}")
            elif key == ord('o'):
                overlay = not overlay
            elif key == ord('m'):
                multi_face_mode = not multi_face_mode
                print(f"Multi-Face Mode Toggled (Nearest/Largest): {multi_face_mode}")
            elif key == ord('+') or key == ord('='):
                zoom = max(1.0, zoom + 0.1) 
            elif key == ord('-') or key == ord('_'):
                zoom = min(4.0, zoom - 0.1)
            elif key == ord('r'):
                zoom = INITIAL_ZOOM
    
    # --- Cleanup ---
    cap.release()
    if speaker:
        speaker.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()