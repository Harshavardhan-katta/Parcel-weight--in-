# Parcel Weigh-In — local dev setup

Two parts: a FastAPI + OpenCV backend, and a static HTML/CSS/JS frontend.

## 1. Backend

```
cd backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Check it's up: open http://localhost:8000/health — should return `{"status":"ok"}`.

## 2. Frontend

Just open `frontend/index.html` directly in a browser (double-click it, or
`python3 -m http.server` from the `frontend/` folder and visit the shown URL).
It's already pointed at `http://localhost:8000/analyze`.

## Using it from a phone

1. Keep `index.html` in the same folder as `app.py` (the backend serves it).
2. Run `uvicorn app:app --host 0.0.0.0 --port 8000`.
3. With the phone on the same Wi-Fi, open `http://<computer-ip>:8000`.

Over plain `http`, the capture button opens the phone's camera app. The live
in-page preview needs HTTPS (or `localhost`).

Capture order is Front, Right, Left, Back. Each photo is checked (blur, exact
repeat, A4 sheet and parcel found) before the next step. The app cannot tell
which face of the parcel it is looking at, so the user confirms that.

## How it works right now

- **Validation** (blank/out-of-focus photos, duplicate sides, mismatched object)
  runs on the backend using real image analysis — perceptual hashing, grayscale
  variance, and color-centroid comparison. The frontend also runs a fast local
  pre-check for instant feedback before hitting the network.
- **Reference-object detection**: looks for the largest bright, A4-ratio
  rectangle in each photo to establish a pixels-per-cm scale.
- **Parcel detection**: combines grayscale + saturation-channel edge detection
  (plain grayscale alone misses objects that differ from the background in
  color but not brightness) to find the parcel's outline and its rotated
  bounding box.
- **Material classification**: a rule-based HSV + texture-roughness heuristic
  — no trained model yet. The thresholds in `classify_material()` in
  `backend/app.py` are a starting guess and will need tuning against real
  sample photos of your actual cardboard/wood/plastic/steel parcels.
- **Weight**: volume × category density, clamped to a realistic min/max per
  category so it can never report something absurd (e.g. 1000 kg for a
  cardboard box).

## Known limitations to expect

- Reference detection assumes the sheet is the brightest rectangular object in
  frame — a very bright background or glare can confuse it.
- The material classifier is a quick heuristic, not trained on your actual
  parcels yet — expect to retune the thresholds once you have real photos.
- The duplicate-detection threshold was tuned on synthetic test images, not
  real photos — if it's too strict or too loose once you test with real
  pictures, adjust the threshold noted in `backend/app.py` (`hamming(...) <= 5`).

## Sample inputs

Run `python make_sample_inputs.py` to generate four synthetic PNGs in
`sample_inputs/`. Upload `front.png`, `left.png`, `right.png`, and `back.png`
to their matching slots. Each image includes a parcel face and a white A4
reference sheet on a contrasting surface so you can smoke-test the measurement
flow. These are test graphics, not real photographs or accuracy examples.
