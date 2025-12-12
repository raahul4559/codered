import cv2
import mediapipe as mp
import time # Used for optional FPS calculation

# --- 1. INITIAL SETUP ---

# Initialize MediaPipe Face Detection solution
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(min_detection_confidence=0.7) # Slightly higher confidence for stability

# Initialize MediaPipe Drawing utilities (Optional, but useful for drawing)
mp_drawing = mp.solutions.drawing_utils

# Open the default camera (usually index 0)
cap = cv2.VideoCapture(0)

# Optional: Variables for FPS calculation
pTime = 0 

# --- 2. VIDEO PROCESSING LOOP ---

while cap.isOpened():
    # Read a frame from the camera
    success, img = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        # If the camera is not working, try cap.release() and break
        continue

    # Get image dimensions (for coordinate denormalization)
    height, width, _ = img.shape
    
    # --- A. Process the Frame ---
    
    # Convert the BGR image to RGB before processing (MediaPipe prefers RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Process the image and detect faces
    results = face_detector.process(img_rgb)
    
    # --- B. DRAWING AND VISUALIZATION ---
    
    # Check if any faces are detected
    if results.detections:
        # Loop through each detected face
        for face in results.detections:
            
            # Use the integrated drawing utility for clean visualization (Optional)
            # mp_drawing.draw_detection(img, face)
            
            # --- Manual Drawing (Based on your original logic) ---
            
            if face.score[0] > 0.8:
                # 1. Bounding Box
                bounding_box = face.location_data.relative_bounding_box
                
                # Denormalize coordinates
                x_min = int(bounding_box.xmin * width)
                y_min = int(bounding_box.ymin * height)
                box_w = int(bounding_box.width * width)
                box_h = int(bounding_box.height * height)
                
                # Draw white rectangle (BGR: 255, 255, 255)
                cv2.rectangle(img, (x_min, y_min), (x_min + box_w, y_min + box_h), (255, 255, 255), 2)


                # 2. Facial Landmarks
                landmarks = face.location_data.relative_keypoints
                
                # Loop through the 6 keypoints
                for landmark in landmarks:
                    
                    # Denormalize coordinates
                    lm_x = int(landmark.x * width)
                    lm_y = int(landmark.y * height)
                    
                    # Draw blue circles (BGR: 255, 0, 0 is blue)
                    cv2.circle(img, (lm_x, lm_y), 5, (255, 0, 0), -1) 
            
    
    # --- 3. DISPLAY FPS (Optional) ---
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    
    # Display the FPS counter on the image
    cv2.putText(img, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)


    # --- 4. SHOW OUTPUT AND EXIT ---
    
    # Display the final image with overlaid detections
    cv2.imshow('MediaPipe Real-Time Face Detection', img)

    # Press 'q' to break the loop and exit the program
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()