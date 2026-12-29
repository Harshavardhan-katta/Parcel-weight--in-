"""
Parcel Dimension & Weight Estimation — backend API.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000

POST /check-photo
    multipart/form-data: photo (one image). Returns { ok, message? }.

POST /analyze
    multipart/form-data:
        front, left, right, back : image files
        category : one of cardboard | wood | plastic | steel | other
        ref_width_cm, ref_height_cm : float (reference object real-world size, default A4)

Returns JSON:
    { ok: true, length_cm, width_cm, height_cm, weight_kg, weight_low_kg, weight_high_kg,
      material, warnings: [...] }
    or
    { ok: false, errors: [{side, message}] }
"""

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
import cv2

app = FastAPI(title="Parcel Weigh-In API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    return FileResponse("index.html")


@app.get("/index.html")
def serve_frontend_html():
    return FileResponse("index.html")


SIDES = ["front", "left", "right", "back"]

CATEGORIES = CATEGORIES = {
    "cardboard":    {"density": 220,  "w_min": 0.3, "w_max": 5, "label": "Cardboard"},
    "wood":         {"density": 600,  "w_min": 2,   "w_max": 80, "label": "Wood"},
    "plastic":      {"density": 950,  "w_min": 0.3, "w_max": 40, "label": "Plastic"},
    "cotton":       {"density": 150,  "w_min": 0.1, "w_max": 25, "label": "Cotton"},
    "iron":         {"density": 7870, "w_min": 1,   "w_max": 60, "label": "Iron"},
    "steel":        {"density": 7850, "w_min": 1,   "w_max": 150,"label": "Steel"},
    "heavy_object": {"density": 7800, "w_min": 25,  "w_max": 60, "label": "Heavy object"},
    "light_object": {"density": 500,  "w_min": 0.5, "w_max": 15, "label": "Light object"},
    "empty_object": {"density": 80,   "w_min": 0.1, "w_max": 1.5,  "label": "Empty object"},
    "other":        {"density": 500,  "w_min": 0.5, "w_max": 20, "label": "Other"},
}



def resolve_material_category(category: str | None):
    """Return the exact category config chosen by the user, with a safe fallback."""
    key = (category or "").strip().lower()
    if key in CATEGORIES:
        return CATEGORIES[key]
    return CATEGORIES["other"]


# ---------- image utilities ----------

def read_image(upload_bytes: bytes):
    arr = np.frombuffer(upload_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def phash(img, size=16):
    """Average-hash for duplicate detection. 16x16 (256-bit) gives enough resolution to
    tell genuinely different parcel faces apart while still catching true repeats."""
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = gray.mean()
    return (gray > mean).flatten()


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def gray_variance(img, size=64):
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def mean_color(img, size=32):
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return small.reshape(-1, 3).mean(axis=0)  # BGR


# ---------- reference object + parcel detection ----------

def find_reference_contour(img):
    """Find the largest bright, roughly-rectangular contour (the reference sheet).
    Returns the minAreaRect, or None if the reference sheet is not found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    img_area = img.shape[0] * img.shape[1]

    def score_candidates(contours):
        best = None
        best_score = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < img_area * 0.003 or area > img_area * 0.5:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) < 4:
                continue
            rect = cv2.minAreaRect(c)
            (w, h) = rect[1]
            if w <= 0 or h <= 0:
                continue
            ratio = max(w, h) / min(w, h)
            if 1.2 <= ratio <= 1.75 and area > best_score:
                best = rect
                best_score = area
        return best

    for threshold in (150, 170, 190, 210):
        _, bright = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = score_candidates(contours)
        if best is not None:
            return best

    return None


def find_parcel_contour(img, exclude_rect=None):
    """Find the largest non-background contour, excluding the reference object's region.
    Combines grayscale edges with saturation-channel edges, since objects that differ from
    the background mainly in color (not brightness) produce weak edges in grayscale alone."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    gray_edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 120)
    sat_edges = cv2.Canny(cv2.GaussianBlur(sat, (5, 5), 0), 20, 100)
    edges = cv2.bitwise_or(gray_edges, sat_edges)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    img_area = img.shape[0] * img.shape[1]
    ref_box = cv2.boxPoints(exclude_rect) if exclude_rect is not None else None

    best, best_area = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < img_area * 0.01 or area > img_area * 0.95:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) < 4:
            continue
        rect = cv2.minAreaRect(c)
        w, h = rect[1]
        if w <= 0 or h <= 0:
            continue
        ratio = max(w, h) / min(w, h)
        if ratio > 20:
            continue

        # Skip the reference sheet by position, not by shape: a parcel face can look like A4.
        if ref_box is not None:
            center = (float(rect[0][0]), float(rect[0][1]))
            if cv2.pointPolygonTest(ref_box, center, False) >= 0:
                continue

        if area > best_area:
            best, best_area = rect, area

    return best


def measure_face(img, ref_w_cm=21.0, ref_h_cm=29.7):
    """Returns (edge1_cm, edge2_cm) for the parcel face, or None if detection failed."""
    ref_rect = find_reference_contour(img)
    if ref_rect is None:
        return None, "reference object not found — make sure it's fully visible and well lit"

    (rw_px, rh_px) = ref_rect[1]
    long_px, short_px = max(rw_px, rh_px), min(rw_px, rh_px)
    long_cm, short_cm = max(ref_w_cm, ref_h_cm), min(ref_w_cm, ref_h_cm)
    scale = long_px / long_cm  # px per cm, using the sheet's long edge

    parcel_rect = find_parcel_contour(img, exclude_rect=ref_rect)
    if parcel_rect is None:
        return None, "parcel outline not found — use a plain background with good contrast"

    (pw_px, ph_px) = parcel_rect[1]
    edge1_cm = pw_px / scale
    edge2_cm = ph_px / scale
    return (round(edge1_cm, 1), round(edge2_cm, 1)), None


def classify_material(images):
    """Rule-based classifier over HSV tone + texture roughness, averaged across all 4 faces."""
    hues, sats, roughness = [], [], []
    for img in images:
        small = cv2.resize(img, (64, 64))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hues.append(hsv[:, :, 0].mean())
        sats.append(hsv[:, :, 1].mean())
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        roughness.append(lap.var())

    hue, sat, rough = np.mean(hues), np.mean(sats), np.mean(roughness)

    # empirically chosen thresholds — tune against real sample photos
    if 10 < hue < 35 and sat > 60 and rough > 80:
        return "cardboard"
    if 10 < hue < 30 and sat > 40 and rough <= 80:
        return "wood"
    if sat < 20 and rough < 30:
        return "iron"
    if sat < 40 and rough < 60:
        return "steel"
    if sat < 70 and rough < 120:
        return "plastic"
    if sat > 60 and rough > 120:
        return "cotton"
    return "other"


def determine_weight_class(weight_kg: float):
    """Fallback weight-type classification when material cannot be confidently identified."""
    if weight_kg <= 5:
        return "empty_object"
    if weight_kg <= 25:
        return "light_object"
    return "heavy_object"


# ---------- API ----------

@app.post("/check-photo")
async def check_photo(
    photo: UploadFile = File(...),
    ref_width_cm: float = Form(21.0),
    ref_height_cm: float = Form(29.7),
):
    """Check one photo right after capture, so problems are fixed before the next side."""
    img = read_image(await photo.read())
    if img is None:
        return {"ok": False, "message": "Could not read this image. Please retake it."}
    if gray_variance(img) < 12:
        return {"ok": False, "message": "This photo looks blank or out of focus. Please retake it."}
    result, problem = measure_face(img, ref_width_cm, ref_height_cm)
    if result is None:
        return {"ok": False, "message": f"Please retake: {problem}."}
    return {"ok": True}


@app.post("/analyze")
async def analyze(
    front: UploadFile = File(...),
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    back: UploadFile = File(...),
    category: str = Form(...),
    ref_width_cm: float = Form(21.0),
    ref_height_cm: float = Form(29.7),
):
    files = {"front": front, "left": left, "right": right, "back": back}
    images = {}
    for side, f in files.items():
        images[side] = read_image(await f.read())
        if images[side] is None:
            return JSONResponse({"ok": False, "errors": [{"side": side, "message": "could not read image"}]}, status_code=422)

    errors = []

    # blank / low-detail check
    for side, img in images.items():
        if gray_variance(img) < 12:
            errors.append({"side": side, "message": f"the {side} photo looks blank or out of focus — retake it"})

    # duplicate check
    hashes = {side: phash(img) for side, img in images.items()}
    for i, s1 in enumerate(SIDES):
        for s2 in SIDES[i + 1:]:
            # Threshold tuned conservatively (out of 256 bits) to catch true repeats/duplicates
            # without flagging two genuinely different but visually similar sides (e.g. a plain
            # box's front and back). Retune against real sample photos once you have some.
            if hamming(hashes[s1], hashes[s2]) <= 5:
                errors.append({"side": s1, "message": f"the {s1} and {s2} photos look identical — upload a different side for each"})

    # outlier-object check
    colors = {side: mean_color(img) for side, img in images.items()}
    centroid = np.mean(list(colors.values()), axis=0)
    dists = {side: np.linalg.norm(c - centroid) for side, c in colors.items()}
    avg_dist = np.mean(list(dists.values()))
    for side, d in dists.items():
        if d > avg_dist * 2.2 and d > 45:
            errors.append({"side": side, "message": f"the {side} photo looks like a different object — confirm it's the same parcel"})

    if errors:
        return JSONResponse({"ok": False, "errors": errors}, status_code=422)

    selected_cfg = resolve_material_category(category)

    warnings = []
    measurements = {}
    for side, img in images.items():
        result, warn = measure_face(img, ref_width_cm, ref_height_cm)
        if result is None:
            warnings.append(f"{side}: {warn}")
        else:
            measurements[side] = result

    if len(measurements) != len(SIDES):
        failed_sides = [side for side in SIDES if side not in measurements]
        return JSONResponse({
            "ok": False,
            "errors": [
                {
                    "side": side,
                    "message": "could not verify this parcel view — show the complete parcel and a white A4 reference sheet with clear edges",
                }
                for side in failed_sides
            ],
        }, status_code=422)

    # front/back -> width & height ; left/right -> depth & height
    widths, depths, heights = [], [], []
    for side in ("front", "back"):
        if side in measurements:
            e1, e2 = measurements[side]
            widths.append(max(e1, e2)); heights.append(min(e1, e2))
    for side in ("left", "right"):
        if side in measurements:
            e1, e2 = measurements[side]
            depths.append(max(e1, e2)); heights.append(min(e1, e2))

    length = round(np.mean(widths), 1) if widths else round(np.mean(depths), 1)
    width = round(np.mean(depths), 1) if depths else length
    height = round(np.mean(heights), 1) if heights else length

    material = selected_cfg["label"]
    mat_cfg = selected_cfg

    vol_m3 = (length * width * height) / 1e6
    raw_weight = vol_m3 * mat_cfg["density"]
    weight = min(mat_cfg["w_max"], max(mat_cfg["w_min"], raw_weight))
    low = max(mat_cfg["w_min"], weight * 0.82)
    high = min(mat_cfg["w_max"], weight * 1.18)

    if category in {"heavy_object", "light_object", "empty_object"}:
        weight_class_key = category
    else:
        weight_class_key = determine_weight_class(weight)
    weight_class = CATEGORIES[weight_class_key]

    return {
        "ok": True,
        "length_cm": length, "width_cm": width, "height_cm": height,
        "material": mat_cfg["label"],
        "weight_class": weight_class["label"],
        "weight_range_kg": {"min": round(weight_class["w_min"], 1), "max": round(weight_class["w_max"], 1)},
        "weight_kg": round(weight, 1),
        "weight_low_kg": round(low, 1),
        "weight_high_kg": round(high, 1),
        "warnings": warnings,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)


@app.get("/health")
def health():
    return {"status": "ok"}
