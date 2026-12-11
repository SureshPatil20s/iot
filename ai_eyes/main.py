"""AI Eyes - ESP32 triggered face verification server."""
import os, time, sqlite3, threading, asyncio
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# ---- Config (override with env vars) ----
CAM_INDEX = int(os.getenv("CAM_INDEX", "0"))  # built-in laptop webcam
NUM_PHOTOS = int(os.getenv("NUM_PHOTOS", "5"))
PHOTO_INTERVAL = float(os.getenv("PHOTO_INTERVAL", "0.4"))  # seconds between frames
THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.4"))      # cosine similarity
DB_PATH = os.path.join(os.path.dirname(__file__), "faces.db")

app = FastAPI(title="AI Eyes")
db_lock = threading.Lock()
db = sqlite3.connect(DB_PATH, check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS faces(id INTEGER PRIMARY KEY, name TEXT, embedding BLOB)")
db.commit()

fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))


class Trigger(BaseModel):
    object_detected: bool
    time_stamp: str | int | float | None = None


def load_db():
    with db_lock:
        rows = db.execute("SELECT id, name, embedding FROM faces").fetchall()
    if not rows:
        return [], np.zeros((0, 512), np.float32)
    return [(r[0], r[1]) for r in rows], np.stack([np.frombuffer(r[2], np.float32) for r in rows])


class Camera:
    """Single webcam shared by the live stream and the /detect capture."""
    def __init__(self):
        self.cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
        self.frame = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
            else:
                time.sleep(0.1)

cam = Camera()


def grab_frames():
    frames = []
    for _ in range(NUM_PHOTOS):
        if cam.frame is not None:
            frames.append(cam.frame.copy())
        time.sleep(PHOTO_INTERVAL)
    return frames


@app.post("/detect")
def detect(t: Trigger):
    ts = t.time_stamp
    if not t.object_detected:
        return {"safe": True, "object": False, "time_stamp": ts}
    frames = grab_frames()
    if not frames:
        raise HTTPException(502, "Could not read frames from IP camera")
    embs = []
    for f in frames:
        embs += [face.normed_embedding for face in fa.get(f)]
    if not embs:  # no human face
        return {"safe": True, "object": True, "time_stamp": ts}
    meta, known = load_db()
    if len(known):
        sims = np.stack(embs) @ known.T  # both L2-normalised => cosine similarity
        if sims.max() >= THRESHOLD:
            i = int(np.unravel_index(sims.argmax(), sims.shape)[1])
            print(f"Matched {meta[i][1]} ({sims.max():.2f})")
            return {"safe": True, "object": False, "time_stamp": ts}
    return {"safe": False, "object": False, "time_stamp": ts}


# ---- Dashboard API ----
@app.post("/api/faces")
async def add_face(name: str = Form(...), file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image")
    faces = fa.get(img)
    if not faces:
        raise HTTPException(422, "No face found in image")
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    with db_lock:
        db.execute("INSERT INTO faces(name, embedding) VALUES(?,?)",
                   (name, face.normed_embedding.astype(np.float32).tobytes()))
        db.commit()
    return {"ok": True, "name": name}


@app.post("/api/faces/selfie")
def add_selfie(name: str = Form(...)):
    """Register a face from the current webcam frame."""
    if cam.frame is None:
        raise HTTPException(503, "Webcam not ready")
    faces = fa.get(cam.frame.copy())
    if not faces:
        raise HTTPException(422, "No face found - face the camera and try again")
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    with db_lock:
        db.execute("INSERT INTO faces(name, embedding) VALUES(?,?)",
                   (name, face.normed_embedding.astype(np.float32).tobytes()))
        db.commit()
    return {"ok": True, "name": name}


@app.get("/api/faces")
def list_faces():
    with db_lock:
        return [{"id": r[0], "name": r[1]} for r in db.execute("SELECT id, name FROM faces")]


@app.delete("/api/faces/{fid}")
def del_face(fid: int):
    with db_lock:
        db.execute("DELETE FROM faces WHERE id=?", (fid,))
        db.commit()
    return {"ok": True}


@app.get("/api/stream")
async def stream():
    """MJPEG stream of the laptop webcam."""
    async def gen():
        while True:
            f = cam.frame
            if f is not None:
                ok, jpg = cv2.imencode(".jpg", f)
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            await asyncio.sleep(0.05)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))

app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")
