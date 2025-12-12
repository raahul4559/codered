import cv2
import mediapipe as mp
import numpy as np
import pyaudio
import time
import threading
import sys
# from scipy.signal import find_peaks # Advanced feature for VAD/DSP, kept simple below

# --- CONFIGURATION CONSTANTS ---
CHUNK = 1024 
FORMAT = pyaudio.paInt16 
CHANNELS = 1 
RATE = 44100 

ZOOM_FACTOR = 1.5 
CONFIDENCE_THRESHOLD = 0.7 
VAD_VOLUME_THRESHOLD = 500  # <--- FIXED: Lowered VAD threshold for better audio detection

# Face Mesh specific indices for lips (example indices for visualization)
# These indices are part of the 468 points provided by Face Mesh
LOWER_LIP_CENTER = 17 # Index for the lower center lip landmark
UPPER_LIP_CENTER = 0  # Index for the upper center lip landmark

# --- THREAD-SAFE GLOBAL VARIABLES ---
current_speaker_location = None 
lock = threading.Lock() 

# --- 3. ADVANCED AUDIO PROCESSING (Conceptual Integration) ---

def adaptive_beamforming_stub(audio_data_np):
    """
    Implements a sensitive VAD (Voice Activity Detection) and returns 
    a placeholder location if speech is detected.
    """
    volume_norm = np.linalg.norm(audio_data_np) * 2 / CHUNK
    
    # Check against the lowered threshold
    is_speaking = volume_norm > VAD_VOLUME_THRESHOLD 

    if is_speaking:
        # Placeholder location: Assume speaker is center
        return True, 0.5 
    return False, None

def audio_stream_processor(audio_handler):
    """Handles real-time audio input and source localization."""
    global current_speaker_location

    try:
        stream = audio_handler.open(format=FORMAT,
                                    channels=CHANNELS,
                                    rate=RATE,
                                    input=True,
                                    frames_per_buffer=CHUNK)

        print(f"[AUDIO] Audio stream opened. VAD Threshold: {VAD_VOLUME_THRESHOLD}")

        while True:
            data_raw = stream.read(CHUNK, exception_on_overflow=False)
            audio_data_np = np.frombuffer(data_raw, dtype=np.int16)

            is_speaking, normalized_loc = adaptive_beamforming_stub(audio_data_np)
            
            if is_speaking and normalized_loc is not None:
                 with lock:
                    current_speaker_location = normalized_loc
            
            time.sleep(0.001) 

    except Exception as e:
        print(f"[AUDIO ERROR] {e}")
    finally:
        if 'stream' in locals() and stream.is_active():
            stream.stop_stream()
            stream.close()
        audio_handler.terminate()

# --- 4. VISUAL PROCESSING AND ZOOMING ---

def visual_zooming_system():
    """Handles real-time video processing, face detection, and adaptive zooming."""
    global current_speaker_location
    
    # --- CHANGE: Using Face Mesh for detailed lip tracking ---
    mp_face_mesh = mp.solutions.face_mesh 
    # Max faces set to 1 for simplified focusing, but 2 can be used for multi-speaker detection
    face_processor = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=CONFIDENCE_THRESHOLD) 
    
    mp_drawing = mp.solutions.drawing_utils
    
    # ⚠️ ACTION REQUIRED: Update camera index if needed
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Cannot open camera. Please check index (0, 1, or 2) and permissions.")
        sys.exit(1)

    pTime = 0
    w_orig, h_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        
        h_frame, w_frame, _ = frame.shape
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_processor.process(img_rgb) # Process with Face Mesh
        
        speaker_face_center = None
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                
                # We use the bounding box based on the entire face mesh
                x_coords = [lm.x * w_frame for lm in face_landmarks.landmark]
                y_coords = [lm.y * h_frame for lm in face_landmarks.landmark]
                
                x_min_pix, x_max_pix = int(min(x_coords)), int(max(x_coords))
                y_min_pix, y_max_pix = int(min(y_coords)), int(max(y_coords))
                
                # Normalized center for fusion
                center_x_norm = (x_min_pix + x_max_pix) / (2 * w_frame)
                center_y_norm = (y_min_pix + y_max_pix) / (2 * h_frame)
                
                color = (0, 0, 255) # Default: Red
                
                # --- VISUAL FOCUSING LOGIC (Fusion) ---
                with lock:
                    audio_loc = current_speaker_location
                
                # Check proximity to audio source (allow wider margin, 0.3)
                if audio_loc is not None and abs(center_x_norm - audio_loc) < 0.3: 
                    speaker_face_center = (center_x_norm, center_y_norm)
                    color = (0, 255, 0) # Green for Active Speaker (High priority)
                
                # Draw the bounding box
                cv2.rectangle(frame, (x_min_pix, y_min_pix), (x_max_pix, y_max_pix), color, 2)

                # --- MOUTH TRACKING VISUALIZATION ---
                # Highlight key lip landmarks for visual confirmation
                lower_lip = face_landmarks.landmark[LOWER_LIP_CENTER]
                upper_lip = face_landmarks.landmark[UPPER_LIP_CENTER]

                lm_lower_x = int(lower_lip.x * w_frame)
                lm_lower_y = int(lower_lip.y * h_frame)
                lm_upper_x = int(upper_lip.x * w_frame)
                lm_upper_y = int(upper_lip.y * h_frame)
                
                # Draw circles on lip center points (White circles)
                cv2.circle(frame, (lm_lower_x, lm_lower_y), 3, (255, 255, 255), -1) 
                cv2.circle(frame, (lm_upper_x, lm_upper_y), 3, (255, 255, 255), -1) 

        # --- ADAPTIVE ZOOMING ---
        if speaker_face_center:
            center_x, center_y = speaker_face_center
            
            # Crop region calculation (same as before)
            zoom_w = w_frame / ZOOM_FACTOR
            zoom_h = h_frame / ZOOM_FACTOR
            
            x1 = int(center_x * w_frame - zoom_w / 2)
            y1 = int(center_y * h_frame - zoom_h / 2)
            
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = int(x1 + zoom_w)
            y2 = int(y1 + zoom_h)
            
            x2 = min(w_frame, x2)
            y2 = min(h_frame, y2) 

            frame = frame[y1:y2, x1:x2]

            if w_orig > 0 and h_orig > 0:
                frame = cv2.resize(frame, (w_orig, h_orig))

        # --- DISPLAY ---
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(frame, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
        
        cv2.imshow('Real-Time Audio-Visual Zoom', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# --- 5. MAIN EXECUTION ---

if __name__ == "__main__":
    
    audio_handler = pyaudio.PyAudio()

    # Start the Audio Processing thread
    audio_thread = threading.Thread(target=audio_stream_processor, args=(audio_handler,))
    audio_thread.daemon = True 
    audio_thread.start()

    # Start the Visual Processing (main) loop
    visual_zooming_system()

    print("Program finished.")