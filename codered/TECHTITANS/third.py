import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sounddevice as sd
import threading
import sys
import random # Used for simulating DOA output

# --- 1. CONCEPTUAL AUDIO-BASED SPEAKER DETECTOR (Simulating DOA) ---
class SpeakerDetector:
    """
    Simulates a microphone array that performs VAD and provides a conceptual 
    normalized direction of arrival (DOA) when speaking is detected.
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
        
        # --- NEW: Simulated DOA Output ---
        # This simulates the output of a beamforming algorithm (normalized X-coordinate, 0.0 to 1.0)
        self._direction = None 

    def _callback(self, indata, frames, time_info, status):
        if status:
            pass
        audio = indata[:, 0]
        rms = np.sqrt(np.mean(np.square(audio.astype(np.float32))))
        
        # Simple VAD (Voice Activity Detection)
        speaking = rms > self.energy_threshold
        
        with self._lock:
            self._energy = rms
            if speaking:
                # --- SIMULATION: Generate a random direction slightly off center ---
                # A real beamformer would calculate the angle here (e.g., using GCC-PHAT features)
                self._direction = clamp(random.uniform(0.3, 0.7), 0.0, 1.0)
            else:
                self._direction = None # No direction if no speech

    def start(self):
        if self._running:
            return
        self._running = True
        # NOTE: A real beamformer would require 'channels=4' (for a 4-mic array)
        self.stream = sd.InputStream(device=self.device, channels=1, samplerate=self.sr,
                                     blocksize=self.bs, callback=self._callback)
        self.stream.start()

    def stop(self):
        if not self._running: return
        self.stream.stop()
        self.stream.close()
        self._running = False

    def is_speaking(self):
        return self._energy > self.energy_threshold
    
    def get_latest_direction(self):
        """Returns normalized X-coordinate of the sound source (0.0=left, 1.0=right)"""
        with self._lock:
            return self._direction
# --- END SpeakerDetector Class ---


# ---------- User parameters ----------
CAM_INDEX = 0             
MIN_DETECT_CONF = 0.6
INITIAL_ZOOM = 1.05       
SMOOTHING_ALPHA = 0.85    
FRAME_WIDTH = 2160
FRAME_HEIGHT = 1280

# --- DYNAMIC ZOOM CONTROL PARAMETERS ---
MAX_ZOOM_LEVEL = 2.5     
ZOOM_RATE_IN = 0.02      
ZOOM_RATE_OUT = 0.01     
AUDIO_ENERGY_THRESHOLD = 0.03 
DOA_FUSION_TOLERANCE = 0.3 # Max distance between face center and audio source (0.0 to 1.0)
# -------------------------------------

# Initialize MediaPipe components
Mp_face = mp.solutions.face_detection
Mp_draw = mp.solutions.drawing_utils

def clamp(v, a, b):
    return max(a, min(b, v))

def main():
    parser = argparse.ArgumentParser(description="Real-time Audio-Visual Auto-Framing Camera System.")
    parser.add_argument("--audio", action="store_true",
                        help="Enable conceptual Adaptive Beamforming (DOA fusion).")
    args = parser.parse_args()

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera at index {CAM_INDEX}. Check index or permissions.")
        return

    # Speaker Detector Setup 
    speaker = None
    if args.audio:
        try:
            # Initialize SpeakerDetector with the VAD threshold
            speaker = SpeakerDetector(energy_threshold=AUDIO_ENERGY_THRESHOLD)
            speaker.start()
            print(f"[INFO] Conceptual ABF/DOA detection started. VAD Threshold: {AUDIO_ENERGY_THRESHOLD}")
        except Exception as e:
            print(f"[WARN] Audio setup failed: {e}. Running without audio override.")
            speaker = None

    # State variables
    current_zoom_level = INITIAL_ZOOM    
    smoothing_on = True
    smoothing_alpha = SMOOTHING_ALPHA
    smooth_cx = None
    smooth_cy = None
    overlay = True
    autoframe_on = True
    multi_face_mode = False 
    last_frame_time = time.time()
    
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
            
            # Get real-time audio status
            speaking_detected = speaker.is_speaking() if speaker else False
            audio_direction = speaker.get_latest_direction() if speaker else None
            
            # --- DYNAMIC ZOOM CONTROL LOGIC (Based on VAD) ---
            if speaking_detected:
                # Zoom IN smoothly up to the max level
                current_zoom_level += ZOOM_RATE_IN
                current_zoom_level = min(current_zoom_level, MAX_ZOOM_LEVEL)
            else:
                # Zoom OUT smoothly back to the initial level
                current_zoom_level -= ZOOM_RATE_OUT
                current_zoom_level = max(current_zoom_level, INITIAL_ZOOM)
            
            # --- 2. Face Detection & 4. Audio-Visual Fusion ---
            
            if results.detections:
                
                # Default policy: Track the largest face
                max_area = -1
                best_match_detection = None
                
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    center_x_norm = bbox.xmin + (bbox.width / 2) # Face center in normalized coords
                    area = bbox.width * bbox.height
                    
                    is_closest_to_audio = False
                    
                    # Fusion Priority: Check if face is close to the simulated audio source
                    if audio_direction is not None:
                        # Check if the face center is within the tolerance of the audio direction
                        if abs(center_x_norm - audio_direction) < DOA_FUSION_TOLERANCE:
                            is_closest_to_audio = True

                    # Selection Rule: Prioritize the face closest to the audio source,
                    # otherwise, prioritize the largest face.
                    if (is_closest_to_audio) or (not speaker and area > max_area):
                        max_area = area
                        best_match_detection = det
                
                chosen_detection = best_match_detection
                
                if chosen_detection:
                    # Extract bounding box info
                    bbox = chosen_detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    cx = x + bw // 2
                    cy = y + bh // 2
                    target_box = (x, y, bw, bh, cx, cy)
            
            # --- Framing Decision ---
            
            # Active Zooming occurs only if a target is confirmed AND the zoom level is high enough
            is_actively_zooming = autoframe_on and target_box is not None and (current_zoom_level > INITIAL_ZOOM + 0.05)
            
            
            if not is_actively_zooming:
                # Show base frame (centered)
                out_frame = frame.copy()
                
                # Apply base zoom 
                if current_zoom_level > 1.01 and h > 0 and w > 0:
                    box_size_base = int(min(w, h) / current_zoom_level)
                    crop_base = frame[h//2 - box_size_base//2 : h//2 + box_size_base//2, 
                                      w//2 - box_size_base//2 : w//2 + box_size_base//2]
                    if crop_base.size != 0:
                         out_frame = cv2.resize(crop_base, (w, h))
                
                # Draw status/idle boxes
                if target_box is not None and overlay:
                    x, y, bw, bh, cx, cy = target_box
                    # Yellow box for detected face
                    cv2.rectangle(out_frame, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
                
                status_text = "IDLE (Not Zooming)"
                if speaking_detected:
                    status_text = "IDLE (Audio Active, ZOOMING UP)"
                
                color_status = (0, 255, 255) 
                cv2.putText(out_frame, status_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_status, 2)

            else:
                # --- ACTIVE Auto-Framing and Zoom ---
                x, y, bw, bh, cx, cy = target_box
                box_size = int(min(w, h) / current_zoom_level) 

                # 2. Temporal smooth tracking (EMA)
                if smooth_cx is None or not smoothing_on:
                    smooth_cx, smooth_cy = cx, cy
                else:
                    smooth_cx = int(smoothing_alpha * smooth_cx + (1.0 - smoothing_alpha) * cx)
                    smooth_cy = int(smoothing_alpha * smooth_cy + (1.0 - smoothing_alpha) * cy)

                # 3. Compute crop coordinates and clamp
                x1 = clamp(int(smooth_cx - box_size // 2), 0, w - 1)
                y1 = clamp(int(smooth_cy - box_size // 2), 0, h - 1)
                x2 = clamp(int(smooth_cx + box_size // 2), x1 + 10, w)
                y2 = clamp(int(smooth_cy + box_size // 2), y1 + 10, h)

                crop = frame[y1:y2, x1:x2]
                
                if crop.size == 0: out_frame = frame.copy()
                else: out_frame = cv2.resize(crop, (w, h))

                if overlay:
                    # Green box indicates ACTIVE TRACKING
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

            # --- Key Controls ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('z'): autoframe_on = not autoframe_on
            elif key == ord('s'): 
                smoothing_on = not smoothing_on
                if not smoothing_on: smooth_cx, smooth_cy = None, None
            elif key == ord('o'): overlay = not overlay
            elif key == ord('+') or key == ord('='): MAX_ZOOM_LEVEL = min(5.0, MAX_ZOOM_LEVEL + 0.2)
            elif key == ord('-') or key == ord('_'): MAX_ZOOM_LEVEL = max(1.5, MAX_ZOOM_LEVEL - 0.2)
            elif key == ord('r'): current_zoom_level = INITIAL_ZOOM
    
    # --- Cleanup ---
    cap.release()
    if speaker: speaker.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()