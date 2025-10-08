import os
import cv2
from flask import Flask, render_template, Response, request, redirect, url_for
from ultralytics import YOLO

app = Flask(__name__)

# --- NEW: Global variable to control the video feed ---
video_feed_active = False

# Load your YOLOv8 model
model = YOLO('yolov8_victim_detection_best.pt')


# --- UNCHANGED: Your original YOLO processing function ---
def get_victim_sides(results, img_width):
    sides = []
    for box, cls in zip(results[0].boxes.xyxy, results[0].boxes.cls):
        if int(cls) == 1:  # 1 is 'victim'
            x_min, _, x_max, _ = box
            center_x = (x_min + x_max) / 2
            sides.append('left' if center_x < img_width/2 else 'right')
    return sides


# --- NEW: Function to draw indicators as a post-processing step ---
def draw_indicators(frame, sides):
    """Draws a dividing line and detection status text on the frame."""
    height, width, _ = frame.shape
    mid_x = width // 2
    
    # Draw a central dividing line and section labels
    cv2.line(frame, (mid_x, 0), (mid_x, height), (255, 255, 0), 2)
    cv2.putText(frame, "LEFT", (mid_x - 120, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "RIGHT", (mid_x + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Display "VICTIM" text in the corresponding section
    # Note: Using 'set' here to avoid drawing the text multiple times if multiple victims are on one side
    unique_sides = set(sides)
    if 'left' in unique_sides:
        cv2.putText(frame, "VICTIM", (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    if 'right' in unique_sides:
        cv2.putText(frame, "VICTIM", (mid_x + 10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    return frame


# --- MODIFIED: Frame generator wrapped with start/stop control ---
def gen_frames():
    """Generates frames from the webcam and adds indicators post-detection."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    while video_feed_active:  # Loop is now controlled by the global flag
        ret, frame = cap.read()
        if not ret:
            break
        
        # --- Your original detection logic (UNCHANGED) ---
        results = model(frame)
        annotated_frame = results[0].plot()
        sides = get_victim_sides(results, frame.shape[1])
        # --- End of original logic ---

        # --- NEW: Apply indicators after detection is complete ---
        final_frame = draw_indicators(annotated_frame, sides)
        
        # Encode and stream the final frame
        _, buffer = cv2.imencode('.jpg', final_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()


@app.route('/')
def index():
    """Renders the main page."""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """Streams video only if the feed is active."""
    if video_feed_active:
        return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    return "Feed is stopped.", 204


# --- NEW: Routes for starting and stopping the video feed ---
@app.route('/start_feed', methods=['POST'])
def start_feed():
    """Sets the flag to start the video feed."""
    global video_feed_active
    video_feed_active = True
    return "OK"

@app.route('/stop_feed', methods=['POST'])
def stop_feed():
    """Sets the flag to stop the video feed."""
    global video_feed_active
    video_feed_active = False
    return "OK"


# --- MODIFIED: Upload route with post-processing indicators ---
@app.route('/upload', methods=['POST'])
def upload():
    """Handles file upload and adds indicators post-detection."""
    if 'file' not in request.files or request.files['file'].filename == '':
        return redirect(url_for('index'))
    
    file = request.files['file']
    static_dir = os.path.join(app.root_path, 'static')
    os.makedirs(static_dir, exist_ok=True)
    
    filepath = os.path.join(static_dir, file.filename)
    file.save(filepath)
    
    img = cv2.imread(filepath)

    # --- Your original detection logic (UNCHANGED) ---
    results = model(img)
    annotated_img = results[0].plot()
    sides = get_victim_sides(results, img.shape[1])
    # --- End of original logic ---

    # --- NEW: Apply indicators after detection is complete ---
    final_img = draw_indicators(annotated_img, sides)
    
    annotated_filepath = os.path.join(static_dir, 'pred_' + file.filename)
    cv2.imwrite(annotated_filepath, final_img)
    
    side_text = ', '.join(set(sides)) if sides else 'No victim detected'
    return render_template('index.html', uploaded=True, img_url='static/pred_' + file.filename, side_result=side_text)


if __name__ == '__main__':
    app.run(debug=True)