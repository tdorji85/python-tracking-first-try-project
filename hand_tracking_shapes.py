import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Initialize MediaPipe Hands model
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Colors definition (BGR format for OpenCV)
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)] # Blue, Green, Red, Yellow
color_index = 0

# Deques to store points for each color
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

# Indices for the color queues
b_index = 0
g_index = 0
r_index = 0
y_index = 0

# Paint window (virtual canvas)
paintWindow = np.zeros((471, 636, 3)) + 255
# Draw UI boxes on the canvas
paintWindow = cv2.rectangle(paintWindow, (40, 1), (140, 65), (0, 0, 0), 2)
paintWindow = cv2.rectangle(paintWindow, (160, 1), (255, 65), (255, 0, 0), -1)
paintWindow = cv2.rectangle(paintWindow, (275, 1), (370, 65), (0, 255, 0), -1)
paintWindow = cv2.rectangle(paintWindow, (390, 1), (485, 65), (0, 0, 255), -1)
paintWindow = cv2.rectangle(paintWindow, (505, 1), (600, 65), (0, 255, 255), -1)

cv2.putText(paintWindow, "CLEAR", (49, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "BLUE", (185, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "GREEN", (298, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "RED", (420, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "YELLOW", (520, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 2, cv2.LINE_AA)
cv2.namedWindow('Paint', cv2.WINDOW_AUTOSIZE)

# Initialize webcam
cap = cv2.VideoCapture(0)

print("Starting video capture... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a selfie-view display
    frame = cv2.flip(frame, 1)
    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame to find hands
    result = hands.process(rgb)

    # Draw the UI on the camera frame
    frame = cv2.rectangle(frame, (40, 1), (140, 65), (0, 0, 0), 2)
    frame = cv2.rectangle(frame, (160, 1), (255, 65), (255, 0, 0), -1)
    frame = cv2.rectangle(frame, (275, 1), (370, 65), (0, 255, 0), -1)
    frame = cv2.rectangle(frame, (390, 1), (485, 65), (0, 0, 255), -1)
    frame = cv2.rectangle(frame, (505, 1), (600, 65), (0, 255, 255), -1)

    cv2.putText(frame, "CLEAR", (49, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "BLUE", (185, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "GREEN", (298, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "RED", (420, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "YELLOW", (520, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 2, cv2.LINE_AA)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Get landmark coordinates for Index Finger Tip (8) and Middle Finger Tip (12)
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            
            h, w, c = frame.shape
            # Convert normalized coordinates to pixel values
            ix, iy = int(index_tip.x * w), int(index_tip.y * h)
            mx, my = int(middle_tip.x * w), int(middle_tip.y * h)

            # Draw the landmarks on the frame
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Calculate distance between index and middle finger to determine gesture
            # If fingers are close, we hover. If apart, we draw.
            dist = ((ix - mx)**2 + (iy - my)**2)**0.5
            
            # Draw a circle on the index finger tip
            cv2.circle(frame, (ix, iy), 10, colors[color_index], -1)

            # If fingers are close together (Hover/Select Mode)
            if dist < 40:
                # Add new deques to break the line
                bpoints.append(deque(maxlen=512))
                b_index += 1
                gpoints.append(deque(maxlen=512))
                g_index += 1
                rpoints.append(deque(maxlen=512))
                r_index += 1
                ypoints.append(deque(maxlen=512))
                y_index += 1
                
                # Check if we are selecting the UI
                if iy <= 65:
                    if 40 <= ix <= 140: # Clear Button
                        bpoints = [deque(maxlen=512)]
                        gpoints = [deque(maxlen=512)]
                        rpoints = [deque(maxlen=512)]
                        ypoints = [deque(maxlen=512)]
                        b_index = 0
                        g_index = 0
                        r_index = 0
                        y_index = 0
                        paintWindow[67:, :, :] = 255
                    elif 160 <= ix <= 255:
                        color_index = 0 # Blue
                    elif 275 <= ix <= 370:
                        color_index = 1 # Green
                    elif 390 <= ix <= 485:
                        color_index = 2 # Red
                    elif 505 <= ix <= 600:
                        color_index = 3 # Yellow
            # If fingers are apart (Drawing Mode)
            else:
                if color_index == 0:
                    bpoints[b_index].appendleft((ix, iy))
                elif color_index == 1:
                    gpoints[g_index].appendleft((ix, iy))
                elif color_index == 2:
                    rpoints[r_index].appendleft((ix, iy))
                elif color_index == 3:
                    ypoints[y_index].appendleft((ix, iy))

    else:
        # If no hand is detected, append new deques to stop drawing lines
        bpoints.append(deque(maxlen=512))
        b_index += 1
        gpoints.append(deque(maxlen=512))
        g_index += 1
        rpoints.append(deque(maxlen=512))
        r_index += 1
        ypoints.append(deque(maxlen=512))
        y_index += 1

    # Draw lines on canvas and frame
    points = [bpoints, gpoints, rpoints, ypoints]
    for i in range(len(points)):
        for j in range(len(points[i])):
            for k in range(1, len(points[i][j])):
                if points[i][j][k - 1] is None or points[i][j][k] is None:
                    continue
                # Draw on frame
                cv2.line(frame, points[i][j][k - 1], points[i][j][k], colors[i], 2)
                # Draw on paint window
                cv2.line(paintWindow, points[i][j][k - 1], points[i][j][k], colors[i], 2)

    # Show the frames
    cv2.imshow("Tracking", frame)
    cv2.imshow("Paint", paintWindow)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
