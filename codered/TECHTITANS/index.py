import cv2
import mediapipe as mp
import time

# --- 1. INITIAL SETUP ---

# Initialize MediaPipe Hands solution
mp_hands = mp.solutions.hands

# Configure the Hands model
# static_image_mode=False: Treat the input as a video stream (faster tracking after initial detection)
# max_num_hands=2: Detect up to two hands
# min_detection_confidence=0.5: Minimum confidence for a hand to be initially detected
# min_tracking_confidence=0.5: Minimum confidence for the hand to be tracked in subsequent frames
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize MediaPipe Drawing utilities
mp_drawing = mp.solutions.drawing_utils

# Open the default camera (usually index 0)
cap = cv2.VideoCapture(0)

# Variables for FPS calculation (optional, but good practice)
pTime = 0 


# --- 2. VIDEO PROCESSING LOOP ---

while cap.isOpened():
    # Read a frame from the camera
    success, img = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # Convert the BGR image to RGB before processing (MediaPipe prefers RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Process the image and detect hands
    results = hands.process(img_rgb)
    
    # --- 3. DRAWING AND VISUALIZATION ---
    
    # Check if any hand landmarks are found
    if results.multi_hand_landmarks:
        # Loop through each detected hand
        for hand_landmarks in results.multi_hand_landmarks:
            
            # Draw the landmarks (circles) and connections (lines/skeleton) on the image
            mp_drawing.draw_landmarks(
                img, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                # Optional: Customize landmark and connection styles
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2), # Landmarks: Green
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2) # Connections: Blue
            )
            
            # OPTIONAL: Get specific landmark coordinates (e.g., tip of the index finger)
            # You can loop through hand_landmarks.landmark to get all 21 points
            # Example: Get the tip of the Index Finger (landmark index 8)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            
            # Denormalize coordinates (convert from 0.0-1.0 to pixel values)
            h, w, c = img.shape
            cx, cy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            
            # Draw a large circle at the tip of the index finger
            cv2.circle(img, (cx, cy), 10, (0, 0, 255), cv2.FILLED) # Red circle


    # --- 4. DISPLAY FPS (Optional) ---
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    
    # Display the FPS counter on the image
    cv2.putText(img, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)


    # --- 5. SHOW OUTPUT AND EXIT ---
    
    # Display the final image with overlaid detections
    cv2.imshow('MediaPipe Hand Detection', img)

    # Press 'q' to break the loop and exit the program
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()