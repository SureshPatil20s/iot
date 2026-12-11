# AI Eyes

```
pip install -r requirements.txt
$env:CAM_URL="http://<phone-ip>:8080/video"
uvicorn main:app --host 0.0.0.0 --port 8000
```
Dashboard: http://<laptop-ip>:8000  (Live Feed + Face Registration)

ESP32 -> `POST http://<laptop-ip>:8000/detect` with
`{"object_detected": true, "time_stamp": "..."}`

Responses: known face `{safe:true, object:false}`, no face `{safe:true, object:true}`, unknown face `{safe:false, object:false}`.
Tune `MATCH_THRESHOLD` (default 0.4), `NUM_PHOTOS`, `PHOTO_INTERVAL` via env vars. Allow port 8000 in Windows Firewall.
