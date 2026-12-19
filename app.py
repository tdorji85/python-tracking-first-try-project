import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import time
from flask import Flask, render_template, Response

app = Flask(__name__)

# Colors definition (BGR format for OpenCV)
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)] # Blue, Green, Red, Yellow

# Set up MediaPipe Hand Landmarker options
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

# Global state
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

b_index = 0
g_index = 0
r_index = 0
y_index = 0

color_index = 0

def clear_canvas():
    global bpoints, gpoints, rpoints, ypoints, b_index, g_index, r_index, y_index
    bpoints = [deque(maxlen=1024)]
    gpoints = [deque(maxlen=1024)]
    rpoints = [deque(maxlen=1024)]
    ypoints = [deque(maxlen=1024)]
    b_index = 0
    g_index = 0
    r_index = 0
    y_index = 0

# Function to generate frames
def generate_frames():
    global bpoints, gpoints, rpoints, ypoints, b_index, g_index, r_index, y_index, color_index
    # Initialize the landmarker
    landmarker = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Flip the frame horizontally for a selfie-view display
        frame = cv2.flip(frame, 1)
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Calculate timestamp in milliseconds
        timestamp_ms = int(time.time() * 1000)
        
        # Process the frame to find hands
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result and result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                # hand_landmarks is a list of NormalizedLandmark objects
                index_tip = hand_landmarks[8]
                middle_tip = hand_landmarks[12]
                wrist = hand_landmarks[0]
                
                h, w, c = frame.shape
                # Convert normalized coordinates to pixel values
                ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                mx, my = int(middle_tip.x * w), int(middle_tip.y * h)

                # Draw simple hand dots
                for lm in hand_landmarks:
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

                # Calculate distance between index and middle finger to determine gesture
                dist = ((ix - mx)**2 + (iy - my)**2)**0.5
                
                # Check for closed fist gesture
                fingertips = [8, 12, 16, 20]
                mcps = [5, 9, 13, 17]
                
                is_fist = True
                for tip_idx, mcp_idx in zip(fingertips, mcps):
                    tip = hand_landmarks[tip_idx]
                    mcp = hand_landmarks[mcp_idx]
                    
                    dist_tip_wrist = ((tip.x - wrist.x)**2 + (tip.y - wrist.y)**2)**0.5
                    dist_mcp_wrist = ((mcp.x - wrist.x)**2 + (mcp.y - wrist.y)**2)**0.5
                    
                    if dist_tip_wrist > dist_mcp_wrist:
                        is_fist = False
                        break
                
                if is_fist:
                    clear_canvas()
                    cv2.putText(frame, "CLEARED!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    # When clearing, skip drawing logic
                    bpoints.append(deque(maxlen=512))
                    b_index += 1
                    gpoints.append(deque(maxlen=512))
                    g_index += 1
                    rpoints.append(deque(maxlen=512))
                    r_index += 1
                    ypoints.append(deque(maxlen=512))
                    y_index += 1
                    continue

                # Draw a circle on the index finger tip
                cv2.circle(frame, (ix, iy), 10, colors[color_index], -1)

                # If fingers are close together (Pause/Select Mode)
                if dist < 40:
                    bpoints.append(deque(maxlen=512))
                    b_index += 1
                    gpoints.append(deque(maxlen=512))
                    g_index += 1
                    rpoints.append(deque(maxlen=512))
                    r_index += 1
                    ypoints.append(deque(maxlen=512))
                    y_index += 1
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

        # Draw lines on frame
        points = [bpoints, gpoints, rpoints, ypoints]
        for i in range(len(points)):
            for j in range(len(points[i])):
                for k in range(1, len(points[i][j])):
                    if points[i][j][k - 1] is None or points[i][j][k] is None:
                        continue
                    # Draw on frame
                    cv2.line(frame, points[i][j][k - 1], points[i][j][k], colors[i], 2)

        # Encode the frame in JPEG format
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        # Yield the frame in the byte format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    # Video streaming home page
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    # Video streaming route
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/clear_canvas', methods=['POST'])
def api_clear_canvas():
    clear_canvas()
    return {'status': 'success'}

@app.route('/set_color/<int:c_index>', methods=['POST'])
def api_set_color(c_index):
    global color_index
    if 0 <= c_index <= 3:
        color_index = c_index
    return {'status': 'success'}

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')
