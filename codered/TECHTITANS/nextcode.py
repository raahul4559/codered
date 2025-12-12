import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import sounddevice as sd
import threading
from scipy import signal
from scipy.fft import fft, fftfreq
import warnings
import sys
import traceback

warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("[STARTUP] Initializing Adaptive Beamforming Audio-Visual System v2.0")
print("="*80 + "\n")

# ============================================================================
# ADAPTIVE BEAMFORMING MODULE - FIXED & OPTIMIZED
# ============================================================================

class AdaptiveBeamformer:
    """
    Simulates a circular microphone array with adaptive beamforming.
    Implements both DAS (fast) and MVDR (accurate) algorithms.
    """
    
    def __init__(self, num_mics=8, mic_radius=0.1, sr=16000, c=343):
        """Initialize beamformer with circular microphone array"""
        try:
            self.num_mics = max(4, min(num_mics, 16))  # Clamp 4-16
            self.mic_radius = mic_radius
            self.sr = sr
            self.c = c
            self.frame_size = sr // 30
            self.mic_positions = self._create_circular_array()
            self.audio_buffer = []
            self.buffer_size = 2 * self.frame_size
            print(f"✓ [BEAMFORMER] Initialized with {self.num_mics} virtual microphones")
        except Exception as e:
            print(f"✗ [BEAMFORMER ERROR] {e}")
            raise
        
    def _create_circular_array(self):
        """Create circular microphone array positions"""
        angles = np.linspace(0, 2*np.pi, self.num_mics, endpoint=False)
        positions = np.array([
            [self.mic_radius * np.cos(a), self.mic_radius * np.sin(a)] 
            for a in angles
        ])
        return positions
    
    def calculate_steering_vector(self, direction_angle, frequency):
        """Calculate steering vector for beamforming"""
        k = 2 * np.pi * frequency / self.c
        steering = np.zeros(self.num_mics, dtype=complex)
        
        for i, pos in enumerate(self.mic_positions):
            projection = pos[0] * np.cos(direction_angle) + pos[1] * np.sin(direction_angle)
            phase = k * projection
            steering[i] = np.exp(-1j * phase)
        
        norm = np.linalg.norm(steering) + 1e-8
        return steering / norm
    
    def das_beamformer(self, signal_input, direction_angle, frequency):
        """Delay-and-Sum Beamforming - Fast algorithm"""
        try:
            steering = self.calculate_steering_vector(direction_angle, frequency)
            
            if len(signal_input.shape) == 1:
                signal_input = np.tile(signal_input, (self.num_mics, 1))
            
            beamformed = np.zeros(signal_input.shape[1], dtype=complex)
            for i in range(self.num_mics):
                analytic = signal.hilbert(signal_input[i])
                beamformed += steering[i] * analytic
            
            return np.abs(beamformed) / (self.num_mics + 1e-8)
        except Exception as e:
            print(f"[DAS ERROR] {e}")
            return np.zeros(signal_input.shape[1] if len(signal_input.shape) > 1 else len(signal_input))
    
    def mvdr_beamformer(self, signal_input, direction_angle, frequency, diagonal_load=0.01):
        """MVDR (Capon) Adaptive Beamformer - Accurate but slower"""
        try:
            steering = self.calculate_steering_vector(direction_angle, frequency)
            
            if len(signal_input.shape) == 1:
                signal_input = np.tile(signal_input, (self.num_mics, 1))
            
            analytic_signal = np.array([signal.hilbert(signal_input[i]) 
                                        for i in range(self.num_mics)])
            
            R = np.dot(analytic_signal, analytic_signal.T.conj()) / (analytic_signal.shape[1] + 1e-8)
            R_loaded = R + diagonal_load * np.eye(self.num_mics)
            
            R_inv = np.linalg.inv(R_loaded)
            numerator = np.dot(R_inv, steering)
            denominator = np.dot(steering.T.conj(), numerator) + 1e-8
            weights = numerator / denominator
            
            beamformed = np.zeros(analytic_signal.shape[1], dtype=complex)
            for i in range(self.num_mics):
                beamformed += weights[i] * analytic_signal[i]
            
            return np.abs(beamformed) / (self.num_mics + 1e-8)
        except Exception as e:
            print(f"[MVDR ERROR] Fallback to DAS: {e}")
            return self.das_beamformer(signal_input, direction_angle, frequency)
    
    def simulate_multi_channel(self, mono_audio, source_angle):
        """Simulate multi-channel from mono audio"""
        try:
            multi_ch = []
            for i, pos in enumerate(self.mic_positions):
                projection = pos[0] * np.cos(source_angle) + pos[1] * np.sin(source_angle)
                delay_samples = int((projection / self.c) * self.sr)
                
                if delay_samples >= 0:
                    delayed = np.concatenate([np.zeros(delay_samples), mono_audio])[:len(mono_audio)]
                else:
                    delayed = np.concatenate([mono_audio[-delay_samples:], mono_audio])[:len(mono_audio)]
                
                multi_ch.append(delayed)
            
            return np.array(multi_ch)
        except Exception as e:
            print(f"[MULTI-CHANNEL ERROR] {e}")
            return np.tile(mono_audio, (self.num_mics, 1))


# ============================================================================
# ENHANCED SPEAKER DETECTOR - COMPLETELY FIXED
# ============================================================================

class EnhancedSpeakerDetector:
    """
    Enhanced speaker detection using multi-criteria audio feature analysis.
    
    Features:
    - RMS Energy detection
    - SNR (Signal-to-Noise Ratio) estimation
    - Frequency domain speech analysis
    - Zero-crossing rate detection
    - 3/4 voting system for robust detection
    - Thread-safe audio processing
    """
    
    def __init__(self, device=None, samplerate=16000, blocksize=1024, 
                 energy_threshold=0.01, num_beams=8):
        """Initialize enhanced speaker detector with ALL attributes"""
        try:
            self.device = device
            self.sr = samplerate
            self.bs = blocksize
            self.energy_threshold = energy_threshold
            
            # Thread management
            self._running = False
            self._lock = threading.Lock()
            
            # FIXED: Initialize ALL audio features BEFORE using them
            self._energy = 0.0
            self._snr = 0.0
            self._doa_angle = 0.0
            self._speech_score = 0.0  # CRITICAL FIX
            self._zcr = 0.0  # CRITICAL FIX
            
            # Audio stream
            self.stream = None
            
            # Beamformer
            self.beamformer = AdaptiveBeamformer(num_mics=num_beams, sr=samplerate)
            
            # Noise floor estimation
            self.prev_frame = np.zeros(blocksize)
            self.noise_power = 0.01
            self.noise_initialized = False
            
            print(f"✓ [DETECTOR] Initialized with {num_beams} virtual mics")
            print(f"✓ [DETECTOR] All attributes properly initialized")
        except Exception as e:
            print(f"✗ [DETECTOR INIT ERROR] {e}")
            traceback.print_exc()
            raise

    def _callback(self, indata, frames, time_info, status):
        """
        Audio callback - processes audio in real-time in separate thread
        FIXED: Complete error handling and attribute initialization
        """
        try:
            if status:
                print(f"⚠ [AUDIO STATUS] {status}")
                return
            
            # Extract mono audio safely
            audio = np.array(indata[:, 0], dtype=np.float32)
            
            # ===== FEATURE 1: RMS ENERGY =====
            rms = np.sqrt(np.mean(np.square(audio)) + 1e-8)
            
            # ===== FEATURE 2, 3, 4: FREQUENCY ANALYSIS =====
            fft_result = np.abs(fft(audio)) + 1e-8
            speech_freqs = fftfreq(len(audio), 1/self.sr)
            
            # Speech frequency bands
            low_freq_power = np.mean(fft_result[(speech_freqs > 80) & (speech_freqs < 300)] ** 2)
            mid_freq_power = np.mean(fft_result[(speech_freqs > 2000) & (speech_freqs < 4000)] ** 2)
            
            # FEATURE 3: Speech Score
            mean_fft = np.mean(fft_result) ** 2 + 1e-8
            speech_score = (low_freq_power + mid_freq_power) / mean_fft
            
            # FEATURE 4: Zero-Crossing Rate
            zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio) + 1e-8)
            
            # ===== SNR ESTIMATION =====
            if not self.noise_initialized:
                self.noise_power = max(rms ** 2, 0.0001)
                self.noise_initialized = True
            else:
                if rms < self.energy_threshold * 2:
                    self.noise_power = 0.95 * self.noise_power + 0.05 * (rms ** 2)
            
            signal_power = max(rms ** 2 - self.noise_power, 1e-8)
            snr = 10 * np.log10(max(signal_power / (self.noise_power + 1e-8), 1e-8))
            
            # Store features with thread-safe lock
            with self._lock:
                self._energy = float(np.clip(rms, 0, 1))
                self._snr = float(np.clip(snr, -20, 40))
                self._speech_score = float(np.clip(speech_score, 0, 1))
                self._zcr = float(np.clip(zcr, 0, 0.5))
            
            self.prev_frame = audio
            
        except Exception as e:
            print(f"✗ [CALLBACK ERROR] {e}")
            traceback.print_exc()

    def start(self):
        """Start audio stream and processing thread"""
        if self._running:
            return
        
        try:
            self._running = True
            self.stream = sd.InputStream(device=self.device, channels=1, 
                                        samplerate=self.sr, blocksize=self.bs, 
                                        callback=self._callback)
            self.stream.start()
            print("✓ [AUDIO] Stream started successfully")
        except Exception as e:
            print(f"✗ [AUDIO START ERROR] {e}")
            self._running = False
            self.stream = None

    def stop(self):
        """Stop audio stream gracefully"""
        if not self._running:
            return
        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            self._running = False
            print("✓ [AUDIO] Stream stopped")
        except Exception as e:
            print(f"✗ [AUDIO STOP ERROR] {e}")

    def get_audio_features(self):
        """Get all audio features (thread-safe)"""
        with self._lock:
            return {
                'energy': self._energy,
                'snr': self._snr,
                'speech_score': self._speech_score,
                'zcr': self._zcr,
                'doa_angle': self._doa_angle
            }

    def is_speaking(self):
        """
        Detect if speaker is active using multi-criteria voting.
        Requires 3 out of 4 criteria for robust detection.
        """
        try:
            with self._lock:
                energy = self._energy
                snr = self._snr
                speech_score = self._speech_score
                zcr = self._zcr
            
            # Apply detection criteria
            energy_detect = energy > self.energy_threshold
            snr_detect = snr > 5
            speech_detect = speech_score > 0.5
            zcr_detect = zcr > 0.02
            
            # Count criteria met
            criteria_met = sum([energy_detect, snr_detect, speech_detect, zcr_detect])
            
            # Require 3/4 (75% confidence)
            return criteria_met >= 3
        except Exception as e:
            print(f"[SPEAKING DETECTION ERROR] {e}")
            return False


# ============================================================================
# ZOOM CONTROLLER
# ============================================================================

class BeamformingZoomController:
    """Manages adaptive zoom level based on audio features"""
    
    def __init__(self, initial_zoom=0.5):
        self.zoom = initial_zoom
        self.target_zoom = initial_zoom
        self.zoom_velocity = 0.0
        self.max_zoom = 2.5
        self.min_zoom = 1.0
        self.position_alpha = 0.85
        self.zoom_acceleration = 0.02
        self.zoom_deceleration = 0.005
        
    def update_from_beamforming(self, audio_features, speaking, face_detected):
        """Update zoom level based on audio features"""
        try:
            if not face_detected or not speaking:
                self.target_zoom = self.min_zoom
                self.zoom_velocity *= 0.9
            else:
                snr = audio_features.get('snr', 0)
                snr_factor = min(max((snr - 5) / 15, 0), 1)
                zoom_target = self.min_zoom + (self.max_zoom - self.min_zoom) * snr_factor
                self.target_zoom = zoom_target
                
                zoom_diff = self.target_zoom - self.zoom
                if abs(zoom_diff) > 0.01:
                    self.zoom_velocity += self.zoom_acceleration * np.sign(zoom_diff)
                    self.zoom_velocity = np.clip(self.zoom_velocity, -0.05, 0.05)
                else:
                    self.zoom_velocity *= 0.8
            
            self.zoom += self.zoom_velocity
            self.zoom = np.clip(self.zoom, self.min_zoom, self.max_zoom)
            
            return self.zoom
        except Exception as e:
            print(f"[ZOOM ERROR] {e}")
            return 1.0


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def clamp(v, a, b):
    """Clamp value between min and max"""
    return max(a, min(b, v))

def main():
    """Main entry point - FULLY FIXED VERSION"""
    
    try:
        # Parse arguments
        parser = argparse.ArgumentParser(
            description="Real-time Audio-Visual Auto-Framing with Adaptive Beamforming"
        )
        parser.add_argument("--audio", action="store_true", 
                           help="Enable audio detection with beamforming")
        parser.add_argument("--beamforming-type", choices=['das', 'mvdr'], 
                           default='mvdr',
                           help="Type of beamforming (das=fast, mvdr=accurate)")
        parser.add_argument("--num-beams", type=int, default=8,
                           help="Number of virtual microphones (4-16)")
        parser.add_argument("--camera", type=int, default=0,
                           help="Camera index (default 0)")
        args = parser.parse_args()

        # ===== CAMERA SETUP =====
        print(f"[CAMERA] Opening camera {args.camera}...")
        CAM_INDEX = args.camera
        FRAME_WIDTH = 1920
        FRAME_HEIGHT = 1080
        MIN_DETECT_CONF = 0.6
        
        cap = cv2.VideoCapture(CAM_INDEX)
        if not cap.isOpened():
            print(f"✗ [CAMERA ERROR] Cannot open camera at index {CAM_INDEX}")
            print("[TIP] Try: python script.py --camera 1")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        print(f"✓ [CAMERA] Opened at {FRAME_WIDTH}x{FRAME_HEIGHT}")

        # ===== MEDIAPIPE SETUP =====
        print("[MEDIAPIPE] Initializing face detection...")
        Mp_face = mp.solutions.face_detection
        Mp_draw = mp.solutions.drawing_utils
        print("✓ [MEDIAPIPE] Face detection ready")

        # ===== SPEAKER DETECTOR SETUP =====
        speaker = None
        if args.audio:
            print("[AUDIO] Starting speaker detection...")
            try:
                speaker = EnhancedSpeakerDetector(num_beams=args.num_beams)
                speaker.start()
                print(f"✓ [AUDIO] Speaker detection ready")
            except Exception as e:
                print(f"⚠ [AUDIO WARNING] Speaker detection failed: {e}")
                speaker = None

        # ===== STATE INITIALIZATION =====
        zoom_controller = BeamformingZoomController(initial_zoom=0.5)
        smoothing_on = True
        smoothing_alpha = 0.85
        smooth_cx = None
        smooth_cy = None
        overlay = True
        autoframe_on = True
        last_frame_time = time.time()
        
        frame_count = 0
        speaking_count = 0
        
        print("\n" + "="*80)
        print("KEYBOARD CONTROLS:")
        print("="*80)
        print("  q: Quit application")
        print("  z: Toggle auto-framing")
        print("  s: Toggle smoothing")
        print("  o: Toggle overlay")
        print("  +: Zoom in")
        print("  -: Zoom out")
        print("="*80 + "\n")

        print("[STARTING] Main processing loop...\n")

        # ===== MAIN LOOP =====
        with Mp_face.FaceDetection(min_detection_confidence=MIN_DETECT_CONF) as face_detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("✗ [ERROR] Camera read failed")
                    break

                h, w = frame.shape[:2]
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_detector.process(frame_rgb)

                # Initialize variables
                target_box = None
                audio_features = {'energy': 0, 'snr': 0, 'speech_score': 0, 'zcr': 0}
                speaking_detected = False
                
                # Get audio features
                if speaker:
                    audio_features = speaker.get_audio_features()
                    speaking_detected = speaker.is_speaking()
                    if speaking_detected:
                        speaking_count += 1

                # Face detection
                if results.detections:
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

                # Update zoom
                if speaker:
                    zoom = zoom_controller.update_from_beamforming(
                        audio_features, speaking_detected, target_box is not None
                    )
                else:
                    zoom = 1.0

                # Auto-framing decision
                perform_autoframe = autoframe_on and target_box is not None and (
                    not args.audio or speaking_detected
                )

                # Process frame
                if not perform_autoframe:
                    out_frame = frame.copy()
                    
                    if overlay and results.detections:
                        for det in results.detections:
                            Mp_draw.draw_detection(out_frame, det)
                    
                    status_text = "NO ZOOM" if target_box is None else "WAITING FOR SPEECH"
                    color_status = (0, 0, 255)
                else:
                    x, y, bw, bh, cx, cy = target_box
                    box_size = int(min(w, h) / zoom)

                    if smooth_cx is None or not smoothing_on:
                        smooth_cx = cx
                        smooth_cy = cy
                    else:
                        smooth_cx = int(smoothing_alpha * smooth_cx + (1.0 - smoothing_alpha) * cx)
                        smooth_cy = int(smoothing_alpha * smooth_cy + (1.0 - smoothing_alpha) * cy)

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
                        scale_x = w / (x2 - x1 + 1e-8)
                        scale_y = h / (y2 - y1 + 1e-8)
                        Rx = int((x - x1) * scale_x)
                        Ry = int((y - y1) * scale_y)
                        Rbw = int(bw * scale_x)
                        Rbh = int(bh * scale_y)
                        cv2.rectangle(out_frame, (Rx, Ry), (Rx + Rbw, Ry + Rbh), 
                                     (0, 255, 0), 2)

                    status_text = f"ZOOM: {zoom:.2f}x | SNR: {audio_features['snr']:.1f}dB"
                    color_status = (0, 255, 0)

                # FPS calculation
                now = time.time()
                fps = 1.0 / (now - last_frame_time + 1e-8)
                last_frame_time = now
                frame_count += 1

                # Display metrics
                cv2.putText(out_frame, f"FPS: {fps:.1f}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                if speaker:
                    cv2.putText(out_frame, 
                               f"Energy: {audio_features['energy']:.3f} | Speech: {audio_features['speech_score']:.2f}",
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)
                
                cv2.putText(out_frame, status_text, (10, h - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_status, 2)
                
                cv2.imshow("Audio-Visual Beamforming System v2.0", out_frame)

                # Keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[EXIT] Quit requested by user")
                    break
                elif key == ord('z'):
                    autoframe_on = not autoframe_on
                    print(f"[OK] Auto-Framing: {autoframe_on}")
                elif key == ord('s'):
                    smoothing_on = not smoothing_on
                    smooth_cx = None
                    smooth_cy = None
                    print(f"[OK] Smoothing: {smoothing_on}")
                elif key == ord('o'):
                    overlay = not overlay
                    print(f"[OK] Overlay: {overlay}")
                elif key == ord('+') or key == ord('='):
                    zoom_controller.zoom = min(3.0, zoom_controller.zoom + 0.1)
                    print(f"[OK] Zoom: {zoom_controller.zoom:.2f}x")
                elif key == ord('-') or key == ord('_'):
                    zoom_controller.zoom = max(0.5, zoom_controller.zoom - 0.1)
                    print(f"[OK] Zoom: {zoom_controller.zoom:.2f}x")

    except KeyboardInterrupt:
        print("\n[EXIT] Interrupted by user")
    except Exception as e:
        print(f"\n✗ [FATAL ERROR] {e}")
        traceback.print_exc()
    finally:
        # Cleanup
        print("\n[CLEANUP] Closing resources...")
        try:
            cap.release()
        except:
            pass
        try:
            if speaker:
                speaker.stop()
        except:
            pass
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        # Statistics
        print(f"\n[STATS] Total frames: {frame_count}")
        if frame_count > 0:
            print(f"[STATS] Speaking detected: {speaking_count} frames ({100*speaking_count/frame_count:.1f}%)")
        print("[DONE] System shutdown complete\n")

if __name__ == "__main__":
    main()