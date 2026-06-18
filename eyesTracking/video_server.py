import cv2
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import threading
import time
from eye_tracker_logic import EyeTracker
import os

app = FastAPI()

# Setup for templates and static files
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize EyeTracker and Camera
tracker = EyeTracker()
camera = cv2.VideoCapture(0)
latest_state = {"state": "NORMAL", "screen_pos": [0, 0]}

def gen_frames():
    global latest_state
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Process frame using the EyeTracker logic
        processed_frame, state, screen_pos = tracker.process_frame(frame)
        
        # Update shared state
        latest_state["state"] = state
        latest_state["screen_pos"] = list(screen_pos)
        
        # Encode and yield frame
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/video")
def video_feed():
    return StreamingResponse(gen_frames(),
        media_type='multipart/x-mixed-replace; boundary=frame')

@app.get("/state")
def get_state():
    return JSONResponse(latest_state)

@app.get("/set_mode")
def set_mode(strict: bool):
    tracker.set_strict_mode(strict)
    return {"status": "success", "strict": strict}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
