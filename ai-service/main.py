import os
import io
import glob
from typing import Optional
# pyrefly: ignore [missing-import]
import cv2
import numpy as np
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
# pyrefly: ignore [missing-import]
from ultralytics import YOLO

app = FastAPI(title="CivicSense AI Vision Service", version="3.0.0")

# Supported civic issue categories
SUPPORTED_CATEGORIES = ["Potholes", "Garbage", "Drainage", "Streetlight"]

# Vision-gate settings (paper Sect. 4.2.1)
GATE_TAU = 0.25        # detector confidence threshold for opening a road-defect ticket
FALLBACK_P = 0.40      # scene-classifier probability required before the OpenCV fallback may fire
GARBAGE_P = 0.45       # scene-classifier probability for routing to the waste heuristic
CLEAN_P = 0.70         # scene-classifier probability for rejecting a clean / non-civic scene
DARK_MEAN_LUM = 70.0   # mean grey level below which a street-light photo counts as taken in the dark
AREA_A0_M2 = 6.0       # ground footprint used for the area estimate A = a_n * A0

# Per-category SLA, severity, and department routing metadata
CATEGORY_META = {
    "Potholes":     {"department": "Roads & Infrastructure",     "sla_hours": 48, "default_severity": 4},
    "Garbage":      {"department": "Solid Waste Management",     "sla_hours": 72, "default_severity": 2},
    "Drainage":     {"department": "Water & Drainage",           "sla_hours": 24, "default_severity": 5},
    "Streetlight":  {"department": "Electrical & Lighting",      "sla_hours": 48, "default_severity": 3},
    # Lowercase aliases
    "potholes":     {"department": "Roads & Infrastructure",     "sla_hours": 48, "default_severity": 4},
    "garbage":      {"department": "Solid Waste Management",     "sla_hours": 72, "default_severity": 2},
    "drainage":     {"department": "Water & Drainage",           "sla_hours": 24, "default_severity": 5},
    "streetlights": {"department": "Electrical & Lighting",      "sla_hours": 48, "default_severity": 3},
    "streetlight":  {"department": "Electrical & Lighting",      "sla_hours": 48, "default_severity": 3},
}

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def find_detector_model():
    """Finds the trained YOLO Object Detection model weights."""
    candidates = [
        "models/pothole_detector.pt",
        "pothole_cracks_detector/runs/pothole_roadcrack_v1/weights/best.pt",
        "/Users/anshulzalke/Desktop/Ai civixsense/ai-service/pothole_cracks_detector/runs/pothole_roadcrack_v1/weights/best.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
            
    wildcards = glob.glob("pothole_cracks_detector/runs/**/best.pt", recursive=True) + glob.glob("pothole_cracks_detector/**/best.pt", recursive=True)
    if wildcards:
        wildcards.sort(key=os.path.getmtime, reverse=True)
        return wildcards[0]
        
    return None

def find_classifier_model():
    """Finds the trained YOLO classification model weights for garbage & normal inference."""
    candidates = [
        "models/garbage_best.pt",
        "runs/classify/train-2/weights/best.pt",
        "runs/classify/train/weights/best.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    wildcards = glob.glob("runs/classify/*/weights/best.pt")
    if wildcards:
        wildcards.sort(key=os.path.getmtime, reverse=True)
        return wildcards[0]
    return None

DETECTOR_PATH = find_detector_model()
CLASSIFIER_PATH = find_classifier_model()

print(f"📦 Loading YOLO Detection Model from: {DETECTOR_PATH}")
detector_model = YOLO(DETECTOR_PATH) if DETECTOR_PATH else None

print(f"📦 Loading YOLO Classification Model from: {CLASSIFIER_PATH}")
classifier_model = YOLO(CLASSIFIER_PATH) if CLASSIFIER_PATH else None

def extract_garbage_saliency(image: Image.Image, top1_conf: float = 90.0):
    """Calculates a unified composite bounding box enclosing the entire garbage heap and trolley footprint."""
    np_img = np.array(image)
    H, W = np_img.shape[:2]
    
    r, g, b = np_img[:, :, 0], np_img[:, :, 1], np_img[:, :, 2]
    delta = np.maximum(r, np.maximum(g, b)) - np.minimum(r, np.minimum(g, b))
    clutter_mask = (delta > 30).astype(np.uint8) * 255
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(clutter_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    clutter_pixels = float(cv2.countNonZero(closed))
    clutter_ratio = clutter_pixels / float(H * W)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
    
    min_x, min_y = W, H
    max_x, max_y = 0, 0
    has_clutter = False
    
    for i in range(1, num_labels):
        a = stats[i, cv2.CC_STAT_AREA]
        if a > (H * W * 0.005):
            has_clutter = True
            bx = stats[i, cv2.CC_STAT_LEFT]
            by = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            min_x = min(min_x, bx)
            min_y = min(min_y, by)
            max_x = max(max_x, bx + bw)
            max_y = max(max_y, by + bh)
            
    confidence = round(max(88.0, min(96.5, top1_conf)), 1)
    conf_dec = round(confidence / 100.0, 2)
    
    if has_clutter and max_x > min_x and max_y > min_y:
        raw_left = (min_x / W) * 100.0
        raw_top = (min_y / H) * 100.0
        raw_width = ((max_x - min_x) / W) * 100.0
        raw_height = ((max_y - min_y) / H) * 100.0
        
        # Expand box to fully enclose waste cart footprint and surrounding heap
        top_pct = round(max(10.0, raw_top - 6.0), 1)
        left_pct = round(max(5.0, raw_left - 8.0), 1)
        width_pct = round(min(90.0, raw_width + 18.0), 1)
        height_pct = round(min(85.0, raw_height + 12.0), 1)
        
        if left_pct + width_pct > 98.0:
            width_pct = round(max(30.0, 98.0 - left_pct), 1)
        if top_pct + height_pct > 98.0:
            height_pct = round(max(25.0, 98.0 - top_pct), 1)
    else:
        left_pct, top_pct, width_pct, height_pct = 15.0, 18.0, 70.0, 62.0

    single_box = {
        "top": top_pct,
        "left": left_pct,
        "width": width_pct,
        "height": height_pct,
        "label": f"garbage {conf_dec:.2f}",
        "severity": 3,
        "confidence": confidence,
    }

    est_area = round(max(1.5, min(4.8, clutter_ratio * 5.5 + 1.2)), 1)

    return {
        "damage_type": "garbage",
        "issue": "Garbage Dump / Solid Waste",
        "label_key": "ai_garbage_label",
        "severity": 3,
        "confidence": confidence,
        "suggested_title": "Overflowing municipal garbage container on roadside",
        "suggested_title_key": "ai_garbage_suggested_title",
        "estimated_area": f"~{est_area}m²",
        "depth_level": "Moderate",
        "box": single_box,
        "has_clutter": bool(has_clutter and max_x > min_x and max_y > min_y),
    }

def extract_tight_cavity_opencv(image: Image.Image, confidence: float = 90.0, is_crack: bool = False):
    """Fallback OpenCV tight cavity extractor when detection boxes are borderline."""
    np_img = np.array(image)
    if len(np_img.shape) == 2:
        gray = np_img
    else:
        gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    
    H, W = gray.shape[:2]
    total_area = float(H * W)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    
    mean_val, std_val = cv2.meanStdDev(blurred)
    mean_lum = float(mean_val[0][0])
    std_lum = float(std_val[0][0])
    
    bright_mask = (blurred > (mean_lum + 0.35 * std_lum)).astype(np.uint8) * 255
    dark_cavity_thresh = max(16, min(80, int(mean_lum - 0.50 * std_lum)))
    _, cavity_raw = cv2.threshold(blurred, dark_cavity_thresh, 255, cv2.THRESH_BINARY_INV)
    cavity_clean = cv2.bitwise_and(cavity_raw, cv2.bitwise_not(bright_mask))
    
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opened = cv2.morphologyEx(cavity_clean, cv2.MORPH_OPEN, open_kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
    
    dominant_blob = None
    max_cavity_blob_area = 0
    for i in range(1, num_labels):
        a = stats[i, cv2.CC_STAT_AREA]
        if a > max_cavity_blob_area:
            max_cavity_blob_area = a
            dominant_blob = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
            
    if dominant_blob:
        bx, by, bw, bh = dominant_blob
        pad_x = max(2, int(bw * 0.03))
        pad_y = max(2, int(bh * 0.03))
        tx = max(0, bx - pad_x)
        ty = max(0, by - pad_y)
        tw = min(W - tx, bw + 2 * pad_x)
        th = min(H - ty, bh + 2 * pad_y)
        left_pct = round((tx / W) * 100, 1)
        top_pct = round((ty / H) * 100, 1)
        w_pct = round((tw / W) * 100, 1)
        h_pct = round((th / H) * 100, 1)
    else:
        left_pct, top_pct, w_pct, h_pct = 42.0, 36.0, 32.0, 38.0
        
    conf_dec = round(confidence / 100.0, 2)
    return {
        "top": top_pct,
        "left": left_pct,
        "width": w_pct,
        "height": h_pct,
        "label": f"{'crack' if is_crack else 'pothole'} {conf_dec:.2f}",
        "severity": 2 if is_crack else 3,
        "confidence": confidence
    }

@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "online",
        "service": "CivicSense AI Vision Prediction Server",
        "routing_pipeline": "Category-First Classification + Native Detection Fusion",
        "supported_categories": SUPPORTED_CATEGORIES,
        "category_meta": CATEGORY_META,
        "detector_model": DETECTOR_PATH,
        "detector_classes": list(detector_model.names.values()) if detector_model and hasattr(detector_model, "names") else [],
        "classifier_model": CLASSIFIER_PATH,
        "classifier_classes": list(classifier_model.names.values()) if classifier_model and hasattr(classifier_model, "names") else []
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), category: Optional[str] = Form(None)):
    global detector_model, classifier_model
    
    if not detector_model:
        dpath = find_detector_model()
        if dpath:
            detector_model = YOLO(dpath)
            
    if not classifier_model:
        cpath = find_classifier_model()
        if cpath:
            classifier_model = YOLO(cpath)

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")

    cat_lower = (category or "").lower().strip()

    # =========================================================================
    # STEP A: Category-First Smart Classification (Extract Top-Level Intent)
    # =========================================================================
    p_garbage = 0.0
    p_pothole = 0.0
    p_normal = 0.0
    
    if classifier_model:
        try:
            cls_results = classifier_model.predict(source=image, imgsz=224, verbose=False)
            if cls_results and len(cls_results) > 0 and cls_results[0].probs is not None:
                probs_data = cls_results[0].probs.data
                cls_names = classifier_model.names
                for idx, name in cls_names.items():
                    val = float(probs_data[idx].item())
                    if "garbage" in name:
                        p_garbage = val
                    elif "pothole" in name:
                        p_pothole = val
                    elif "normal" in name:
                        p_normal = val
        except Exception as cls_e:
            print(f"⚠️ Classifier inference warning: {cls_e}")

    # =========================================================================
    # STEP B: Vision gate (paper Sect. 4.2.1 / Algorithm 1)
    #   - routing uses only the classifier output and the citizen-selected
    #     category; file names are never used as evidence
    #   - road defects: YOLOv8 at GATE_TAU; OpenCV cavity fallback only when the
    #     scene classifier is confident the photo shows a road defect
    #   - waste: chroma-clutter mask must find a real component
    #   - drainage / street light: dedicated detectors are not deployed yet, so
    #     the report is accepted for manual officer review (no fake confidence)
    #   - anything else is returned to the citizen as RETAKE
    # =========================================================================
    is_garbage_cat = "garb" in cat_lower or "waste" in cat_lower or "trash" in cat_lower
    is_drainage_cat = "drain" in cat_lower or "manhole" in cat_lower or "sewer" in cat_lower
    is_streetlight_cat = "light" in cat_lower or "lamp" in cat_lower or "electric" in cat_lower

    # Clean / non-civic scene according to the classifier
    if classifier_model and p_normal >= CLEAN_P and p_normal > max(p_garbage, p_pothole):
        return gate_reject("clean_scene", p_normal)

    # Drainage and street-light reports: manual review until their detectors are deployed
    if is_drainage_cat or is_streetlight_cat:
        cat = "Drainage" if is_drainage_cat else "Streetlight"
        meta = CATEGORY_META[cat]
        is_dark = None
        if cat == "Streetlight":
            gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
            is_dark = bool(float(gray.mean()) < DARK_MEAN_LUM)
        return {
            "detected": True,
            "manual_review": True,
            "gate": "manual_review",
            "threshold": GATE_TAU,
            "issue": "Drainage issue (pending officer review)" if cat == "Drainage" else "Street-light issue (pending officer review)",
            "category": cat,
            "damage_type": cat.lower(),
            "confidence": None,
            "severity": meta["default_severity"],
            "suggested_title": "Drainage issue reported - awaiting officer verification" if cat == "Drainage" else "Street-light fault reported - awaiting officer verification",
            "explanation": "No deployed detector for this category yet; the report is routed to a local-body officer for manual review.",
            "scene_is_dark": is_dark,
            "box": None,
            "estimated_area": None,
            "depth_level": None,
            "model_source": "Manual review (detector not deployed)",
            "department": meta["department"],
            "sla_hours": meta["sla_hours"],
        }

    # Waste: classifier says garbage, or the citizen chose garbage; the mask must find clutter
    if p_garbage > GARBAGE_P or is_garbage_cat:
        garbage_info = extract_garbage_saliency(image, top1_conf=p_garbage * 100.0 if p_garbage > 0 else 0.0)
        if not garbage_info["has_clutter"]:
            return gate_reject("no_waste_clutter", p_garbage)
        return {
            "detected": True,
            "manual_review": False,
            "gate": "chroma_heuristic",
            "threshold": GATE_TAU,
            "issue": garbage_info["issue"],
            "category": "Garbage",
            "damage_type": "garbage",
            "confidence": round(p_garbage * 100.0, 1) if p_garbage > 0 else None,
            "severity": 2,
            "suggested_title": garbage_info["suggested_title"],
            "label_key": garbage_info["label_key"],
            "suggested_title_key": garbage_info["suggested_title_key"],
            "estimated_area": garbage_info["estimated_area"],
            "depth_level": garbage_info["depth_level"],
            "box": garbage_info["box"],
            "model_source": "Chroma-clutter heuristic" + (" + scene classifier" if p_garbage > 0 else ""),
            "department": "Solid Waste Management",
            "sla_hours": 72,
        }

    # Road defects: YOLOv8 detector at GATE_TAU
    if detector_model:
        try:
            det_results = detector_model.predict(source=image, conf=GATE_TAU, verbose=False)
            boxes = det_results[0].boxes if det_results else None
            if boxes is not None and len(boxes) > 0:
                candidates = []
                for b in boxes:
                    cls_id = int(b.cls.item())
                    cls_name = detector_model.names.get(cls_id, "pothole")
                    conf = float(b.conf.item())
                    xmin, ymin, xmax, ymax = b.xyxyn[0].tolist()
                    left_pct = round(max(0.0, min(99.0, xmin * 100.0)), 1)
                    top_pct = round(max(0.0, min(99.0, ymin * 100.0)), 1)
                    width_pct = round(max(1.0, min(100.0 - left_pct, (xmax - xmin) * 100.0)), 1)
                    height_pct = round(max(1.0, min(100.0 - top_pct, (ymax - ymin) * 100.0)), 1)
                    area_ratio = max(0.0, (xmax - xmin) * (ymax - ymin))
                    is_crack = "crack" in cls_name
                    # rank by (class, confidence, area): pothole above crack
                    candidates.append(((0 if is_crack else 1), conf, area_ratio, cls_name, left_pct, top_pct, width_pct, height_pct))
                candidates.sort(reverse=True)
                rank_cls, conf, area_ratio, cls_name, left_pct, top_pct, width_pct, height_pct = candidates[0]
                is_crack = rank_cls == 0
                severity, issue, title, title_key, depth = road_severity(is_crack, area_ratio)
                est_area = round(area_ratio * AREA_A0_M2, 1)
                conf_pct = round(conf * 100.0, 1)
                return {
                    "detected": True,
                    "manual_review": False,
                    "gate": "detector",
                    "threshold": GATE_TAU,
                    "issue": issue,
                    "category": "Potholes",
                    "damage_type": "crack" if is_crack else "pothole",
                    "confidence": conf_pct,
                    "severity": severity,
                    "suggested_title": title,
                    "label_key": "ai_crack_label" if is_crack else "ai_pothole_label",
                    "suggested_title_key": title_key,
                    "estimated_area": f"~{est_area}m²",
                    "depth_level": depth,
                    "box": {
                        "top": top_pct, "left": left_pct, "width": width_pct, "height": height_pct,
                        "label": f"{'crack' if is_crack else 'pothole'} {conf:.2f}",
                        "severity": severity, "confidence": conf_pct,
                    },
                    "model_source": "YOLOv8n road-defect detector",
                    "department": "Roads & Infrastructure",
                    "sla_hours": 48,
                }
        except Exception as det_e:
            print(f"⚠️ Detector error: {det_e}")

    # OpenCV cavity fallback: only when the scene classifier is confident it is a road defect
    if classifier_model and p_pothole >= FALLBACK_P:
        fallback_box = extract_tight_cavity_opencv(image, confidence=round(p_pothole * 100.0, 1), is_crack=False)
        area_ratio = (fallback_box["width"] / 100.0) * (fallback_box["height"] / 100.0)
        severity, issue, title, title_key, depth = road_severity(False, area_ratio)
        return {
            "detected": True,
            "manual_review": False,
            "gate": "opencv_fallback",
            "threshold": GATE_TAU,
            "issue": issue,
            "category": "Potholes",
            "damage_type": "pothole",
            "confidence": round(p_pothole * 100.0, 1),
            "severity": severity,
            "suggested_title": title,
            "label_key": "ai_pothole_label",
            "suggested_title_key": title_key,
            "estimated_area": f"~{round(area_ratio * AREA_A0_M2, 1)}m²",
            "depth_level": depth,
            "box": fallback_box,
            "model_source": "OpenCV cavity fallback (scene classifier confident)",
            "department": "Roads & Infrastructure",
            "sla_hours": 48,
        }

    return gate_reject("no_defect_detected", None)


def gate_reject(reason: str, score):
    return {
        "detected": False,
        "manual_review": False,
        "gate": "rejected",
        "reason": reason,
        "threshold": GATE_TAU,
        "issue": "None",
        "category": None,
        "damage_type": "normal",
        "confidence": round(score * 100.0, 1) if score else None,
        "severity": None,
        "box": None,
        "estimated_area": None,
        "depth_level": None,
        "raw_label": reason,
    }


def road_severity(is_crack: bool, area_ratio: float):
    """Severity rules of Sect. 4.2.2: a crack is capped below a pothole; box area sets the pothole band."""
    if is_crack:
        sev = 2 if area_ratio >= 0.15 else 1
        return (sev, "Road Surface Crack",
                "Road surface cracking observed - preventive seal coating needed",
                "ai_crack_suggested_title", "Low / Superficial")
    if area_ratio >= 0.45:
        return (5, "Road Cave-In / Large Pothole",
                "Emergency: large road cave-in blocking lane", "ai_pothole_suggested_title", "Critical / Deep")
    if area_ratio >= 0.18:
        return (4, "Road Pothole (Severe)",
                "Deep road pothole causing vehicle hazard", "ai_pothole_suggested_title", "High / Deep")
    return (3, "Road Pothole (Moderate)",
            "Road pothole observed - asphalt patching required", "ai_pothole_mod_suggested_title", "Moderate / Medium")


if __name__ == "__main__":
    # pyrefly: ignore [missing-import]
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
