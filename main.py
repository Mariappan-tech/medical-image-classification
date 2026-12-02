"""
main.py — FastAPI Backend for Medical Image Classification
Endpoints:
  AUTH
    POST /auth/register       — register new user
    POST /auth/login          — login + get JWT tokens
    POST /auth/logout         — revoke current session
    POST /auth/logout-all     — revoke all sessions
    GET  /auth/me             — current user profile

  PREDICTION (requires auth)
    POST /predict             — single image prediction
    POST /predict/uncertainty — MC-Dropout uncertainty prediction
    GET  /predictions         — list user's prediction history

  SYSTEM
    GET  /health              — health check
    GET  /model/info          — model metadata
    POST /evaluate            — run full test-set evaluation (admin/radiologist)
    GET  /evaluate/results    — get last evaluation results

  AUDIT (admin only)
    GET  /audit/logs          — paginated audit trail
    GET  /audit/stats         — audit statistics
    GET  /audit/my-activity   — current user's own activity
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import uuid
import base64
from pathlib import Path
from typing import Optional, List

import numpy as np
from PIL import Image, ImageOps
import cv2

# ── FastAPI ───────────────────────────────────────────────────────────────────
from fastapi import (
    FastAPI, File, UploadFile, HTTPException, Form,
    BackgroundTasks, Depends, Request,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Local modules ─────────────────────────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _BASE_DIR)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_BASE_DIR, ".keras", "mpl"))
os.environ.setdefault("KERAS_HOME", os.path.join(_BASE_DIR, ".keras"))
import config

# Backend layer
from backend.database import (
    init_db, save_prediction, list_predictions, get_prediction_by_id,
    save_doctor_feedback, get_doctor_feedback_for_prediction, insert_audit_log,
)
from backend.auth import (
    RegisterRequest, LoginRequest, ResetPasswordRequest, TokenResponse, UserPublic,
    register_user, login_user, reset_user_password, logout_user, logout_all_devices,
    get_current_user, get_current_active_user, require_role,
    oauth2_scheme, seed_default_users,
)
from backend.audit import AuditMiddleware, router as audit_router

# Model layer
from model.prediction import load_model as _load_model
from model.prediction import (
    predict_single,
    predict_with_uncertainty,
    preprocess_single,
    visualise_prediction,
)
from model.evaluation import evaluate as run_evaluation


# ── App Initialisation ────────────────────────────────────────────────────────
app = FastAPI(
    title="Medical Image Classification AI",
    description=(
        "PneumoniaMNIST binary classifier — Normal vs Pneumonia.\n"
        "Powered by EfficientNetB3.\n"
        "Secured with JWT Authentication & full Audit Logging."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ─────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(AuditMiddleware)   # <── Auto-audit all requests

# ── Static Mounts & Web Routes ────────────────────────────────────────────────
for _dir in [config.LOG_DIR, getattr(config, "GRADCAM_DIR", os.path.join(config.BASE_DIR, "gradcam_outputs"))]:
    os.makedirs(_dir, exist_ok=True)

app.mount("/static/logs", StaticFiles(directory=config.LOG_DIR), name="logs")
gradcam_dir = getattr(config, "GRADCAM_DIR", os.path.join(config.BASE_DIR, "gradcam_outputs"))
app.mount("/static/gradcam", StaticFiles(directory=gradcam_dir), name="gradcam")

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

@app.get("/", tags=["Frontend"])
def serve_index():
    login_path = os.path.join(FRONTEND_DIR, "login.html")
    if os.path.exists(login_path):
        return FileResponse(login_path)
    return {"message": "PneumoScan AI API is running", "docs": "/docs"}

@app.get("/login.html", tags=["Frontend"])
def serve_login():
    return FileResponse(os.path.join(FRONTEND_DIR, "login.html"))

@app.get("/upload.html", tags=["Frontend"])
def serve_upload():
    return FileResponse(os.path.join(FRONTEND_DIR, "upload.html"))

@app.get("/result.html", tags=["Frontend"])
def serve_result():
    return FileResponse(os.path.join(FRONTEND_DIR, "result.html"))

@app.get("/style.css", tags=["Frontend"])
def serve_style():
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"), media_type="text/css")

@app.get("/app.js", tags=["Frontend"])
def serve_app_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"), media_type="application/javascript")

# ── Include routers ───────────────────────────────────────────────────────────
app.include_router(audit_router)


# ── Startup: init DB, seed accounts & pre-load model ──────────────────────────
@app.on_event("startup")
async def on_startup():
    init_db()
    seed_default_users()
    get_model()   # warm-up


# ── Singleton Model Loading ───────────────────────────────────────────────────
_model      = None
_model_meta: dict = {}


def get_model():
    global _model, _model_meta
    if _model is None:
        _model = _load_model()
        meta_path = os.path.join(config.MODEL_DIR, "model_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                _model_meta = json.load(f)
        print("[INFO] Model loaded and cached.")
    return _model


# ── Pydantic Schemas ──────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    prediction_id:     str
    predicted_class:   str
    confidence:        float
    probability:       float
    label_index:       int
    inference_time_ms: float
    saved_to_db:       bool = True
    gradcam_available: bool = False
    gradcam_image:     Optional[str] = None
    gradcam_url:       Optional[str] = None
    gradcam_heatmap:   Optional[str] = None
    gradcam_heatmap_url: Optional[str] = None
    gradcam_highlight_image: Optional[str] = None
    gradcam_highlight_url:   Optional[str] = None
    regions:                 list = []
    progression:             dict = {}
    narrative_explanation:   Optional[str] = None


class UncertaintyResponse(BaseModel):
    prediction_id:     str
    predicted_class:   str
    confidence:        float
    mean_prob:         float
    uncertainty_std:   float
    label_index:       int
    n_passes:          int
    inference_time_ms: float
    saved_to_db:       bool = True
    gradcam_available: bool = False
    gradcam_image:     Optional[str] = None
    gradcam_url:       Optional[str] = None
    gradcam_heatmap:   Optional[str] = None
    gradcam_heatmap_url: Optional[str] = None
    gradcam_highlight_image: Optional[str] = None
    gradcam_highlight_url:   Optional[str] = None
    regions:                 list = []
    progression:             dict = {}
    narrative_explanation:   Optional[str] = None


class DoctorFeedbackRequest(BaseModel):
    agreement:           str
    actual_diagnosis:    str
    severity_assessment: Optional[str] = "None"
    notes:               Optional[str] = ""
    doctor_name:         Optional[str] = None


class EvaluationResponse(BaseModel):
    status:    str
    roc_auc:   Optional[float] = None
    avg_prec:  Optional[float] = None
    f1:        Optional[float] = None
    mcc:       Optional[float] = None
    kappa:     Optional[float] = None
    threshold: Optional[float] = None


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    model_name:   str
    timestamp:    float
    version:      str = "2.0.0"


# ── Helpers ───────────────────────────────────────────────────────────────────
def _read_upload(file: UploadFile) -> tuple[np.ndarray, int]:
    """
    Read uploaded file and normalize into a clean RGB uint8 array.
    Supports JPEG, PNG, BMP, TIFF, WebP, grayscale, RGBA, and high-res phone photos.
    Returns: (numpy RGB uint8 array, file_size_bytes)
    Raises HTTPException if file is unreadable/corrupted or too small.
    """
    try:
        contents = file.file.read()
        img_size = len(contents)
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Invalid image: The uploaded file is empty."
            )

        img = Image.open(io.BytesIO(contents))
        # Respect camera EXIF orientation (important for mobile photos of X-rays)
        img = ImageOps.exif_transpose(img)

        # Composite transparent PNGs onto a dark background so borders stay dark
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            img_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            img_rgb = img.convert("RGB")

        # Resize oversized camera/DICOM exports instead of rejecting them
        W, H = img_rgb.size
        if H < 28 or W < 28:
            raise HTTPException(
                status_code=400,
                detail=f"Image too small ({W}x{H}px). Minimum 28x28 pixels required."
            )
        if max(W, H) > 2048:
            img_rgb.thumbnail((2048, 2048), Image.Resampling.LANCZOS)

        img_array = np.array(img_rgb, dtype=np.uint8)
        return img_array, img_size

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file. Could not read as JPEG/PNG. Error: {str(e)}"
        )


def _validate_xray_image(img_array: np.ndarray):
    """
    Anti-hallucination validator for chest radiographs (X-rays).
    - Accepts standard grayscale chest X-rays (including JPEG-compressed dark borders,
      cropped lung views, mobile camera photos of X-rays, and blue/cyan-tinted X-ray films).
    - Rejects blank/flat images, white text documents, and multi-color non-medical photos
      (selfies, nature, animals, cartoons, colorful charts) with 'Invalid Image Format'.
    """
    if img_array is None or img_array.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid Image Format: The uploaded file is empty or corrupted."
        )

    H, W = img_array.shape[:2]
    aspect_ratio = float(W) / float(H)
    if aspect_ratio < 0.30 or aspect_ratio > 3.0:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid Image Format: Abnormal aspect ratio ({aspect_ratio:.2f}). Please upload a standard chest X-ray image."
        )

    # 1. Chroma & Hue Diversity Check (avoids HSV dark-pixel amplification bug)
    if img_array.ndim == 3 and img_array.shape[-1] >= 3:
        rgb = img_array[:, :, :3].astype(np.float32)
        c_max = np.max(rgb, axis=2)
        c_min = np.min(rgb, axis=2)
        chroma = (c_max - c_min) / 255.0
        gray_f = np.mean(rgb, axis=2)

        mean_chroma = float(np.mean(chroma))
        p90_chroma = float(np.percentile(chroma, 90))

        # Reject ultra-vivid saturated graphics/photos outright
        if mean_chroma > 0.45:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid Image Format: Uploaded file appears to be a vivid color photo or non-medical image "
                    f"(colorfulness: {mean_chroma:.1%}). PneumoScan AI only analyzes chest X-ray radiographs."
                )
            )

        # Check whether any color tint is a single monochromatic X-ray film hue (blue/cyan)
        # versus a multi-color real-world photo (e.g. skin + sky + grass + clothes)
        if mean_chroma > 0.06 or p90_chroma > 0.14:
            hsv = cv2.cvtColor(img_array[:, :, :3], cv2.COLOR_RGB2HSV)
            colored_mask = (chroma > 0.08) & (gray_f > 25.0)
            colored_ratio = float(np.mean(colored_mask))
            if colored_ratio > 0.12:
                hues = hsv[:, :, 0][colored_mask].astype(np.float32)
                angles = hues * (2.0 * np.pi / 180.0)
                R_vec = float(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))))
                # Blue/cyan radiological film tint sits cleanly in OpenCV Hue [82..135]
                non_xray_hue_mask = colored_mask & ((hsv[:, :, 0] < 82) | (hsv[:, :, 0] > 135))
                non_xray_ratio = float(np.mean(non_xray_hue_mask))

                if R_vec < 0.78 or non_xray_ratio > 0.12:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Invalid Image Format: Multi-color or non-radiographic photo detected. "
                            "Please upload a Chest X-Ray image (JPEG/PNG) to prevent hallucination."
                        )
                    )

    # 2. Contrast & Intensity Check
    if img_array.ndim == 3 and img_array.shape[-1] >= 3:
        gray = cv2.cvtColor(img_array[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array if img_array.ndim == 2 else img_array[:, :, 0]

    std_dev = float(np.std(gray))
    min_val = float(np.min(gray))
    max_val = float(np.max(gray))

    if std_dev < 8.0 or (max_val - min_val) < 25.0:
        raise HTTPException(
            status_code=400,
            detail="Invalid Image Format: Image appears to be blank, flat, or single-color. Please upload a clear chest X-ray."
        )

    # Reject white-background documents / plain text pages
    white_ratio = float(np.mean(gray > 240))
    dark_ratio = float(np.mean(gray < 90))
    if white_ratio > 0.78 and dark_ratio < 0.05:
        raise HTTPException(
            status_code=400,
            detail="Invalid Image Format: Document or blank white page detected instead of a chest X-ray."
        )

    if min_val > 175.0 or max_val < 75.0:
        raise HTTPException(
            status_code=400,
            detail="Invalid Image Format: Extreme under/over-exposed image that does not match a chest radiograph."
        )



# ── System Endpoints ──────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=(_model is not None),
        model_name=config.MODEL_NAME,
        timestamp=time.time(),
    )


@app.get("/model/info", tags=["System"])
def model_info():
    return {
        "model_name":  config.MODEL_NAME,
        "img_size":    config.IMG_SIZE,
        "class_names": config.CLASS_NAMES,
        "meta":        _model_meta,
    }


# ── Auth Endpoints ────────────────────────────────────────────────────────────
@app.post("/auth/register", response_model=UserPublic, tags=["Auth"], status_code=201)
async def register(data: RegisterRequest, request: Request):
    """Register a new user account."""
    ip = request.client.host if request.client else None
    ua = request.headers.get("user-agent")
    return register_user(data, ip=ip, ua=ua)


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
async def login(data: LoginRequest, request: Request):
    """Login and receive JWT access + refresh tokens."""
    ip = request.client.host if request.client else None
    ua = request.headers.get("user-agent")
    return login_user(data, ip=ip, ua=ua)


@app.post("/auth/reset-password", tags=["Auth"])
async def reset_password(data: ResetPasswordRequest, request: Request):
    """Reset password for an existing account (by username or email)."""
    ip = request.client.host if request.client else None
    ua = request.headers.get("user-agent")
    return reset_user_password(data, ip=ip, ua=ua)


@app.post("/auth/logout", tags=["Auth"])
async def logout(
    request: Request,
    token:   str  = Depends(oauth2_scheme),
    current_user: dict = Depends(get_current_user),
):
    """Logout current session (revoke token)."""
    ip = request.client.host if request.client else None
    return logout_user(
        token=token,
        user_id=current_user.get("user_id"),
        username=current_user.get("username"),
        ip=ip,
    )


@app.post("/auth/logout-all", tags=["Auth"])
async def logout_all(
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    """Logout from all devices (revoke all sessions)."""
    ip = request.client.host if request.client else None
    return logout_all_devices(
        user_id=current_user.get("user_id"),
        username=current_user.get("username"),
        ip=ip,
    )


@app.get("/auth/me", response_model=UserPublic, tags=["Auth"])
async def me(current_user: dict = Depends(get_current_active_user)):
    """Get current user's profile."""
    return UserPublic(
        id=current_user.get("user_id", ""),
        username=current_user["username"],
        email=current_user["email"],
        role=current_user["role"],
        is_active=current_user["is_active"],
        created_at=current_user.get("created_at", ""),
        last_login=current_user.get("last_login"),
    )


def _generate_gradcam(model, img_array: np.ndarray, pid: str) -> dict:
    """
    Safely computes Grad-CAM overlay and raw heatmap.
    Returns dictionary with base64 and static file paths.
    Gracefully returns fallback dictionary on any failure without interrupting prediction.
    """
    try:
        from model.gradcam import (
            compute_gradcam,
            overlay_heatmap,
            analyze_suspicious_regions,
            draw_annotated_suspicious_map,
        )
        tensor = preprocess_single(img_array)
        heatmap = compute_gradcam(model, tensor)

        # 1. High quality overlay blended with original image
        overlay = overlay_heatmap(heatmap, img_array, alpha=0.45)

        # 2. Pure heatmap image with JET colormap
        H, W = img_array.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (W, H))
        heatmap_uint8   = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # 3. Suspicious region detection and progression analysis
        analysis = analyze_suspicious_regions(heatmap, img_array)
        regions = analysis["regions"]
        progression = analysis["progression"]
        narrative = analysis["narrative_explanation"]

        # 4. Annotated radiograph with hotspot bounding boxes and progression vectors
        annotated = draw_annotated_suspicious_map(img_array, heatmap, regions, progression)

        save_dir = getattr(config, "GRADCAM_DIR", os.path.join(config.BASE_DIR, "gradcam_outputs"))
        os.makedirs(save_dir, exist_ok=True)
        overlay_filename   = f"{pid}_overlay.jpg"
        heatmap_filename   = f"{pid}_heatmap.jpg"
        highlight_filename = f"{pid}_highlight.jpg"

        overlay_path   = os.path.join(save_dir, overlay_filename)
        heatmap_path   = os.path.join(save_dir, heatmap_filename)
        highlight_path = os.path.join(save_dir, highlight_filename)

        pil_ov = Image.fromarray(overlay)
        pil_ov.save(overlay_path, format="JPEG", quality=88)

        pil_hm = Image.fromarray(heatmap_colored)
        pil_hm.save(heatmap_path, format="JPEG", quality=88)

        pil_hl = Image.fromarray(annotated)
        pil_hl.save(highlight_path, format="JPEG", quality=88)

        def _to_b64(pil_image):
            thumb = pil_image.copy()
            thumb.thumbnail((512, 512))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=85)
            return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

        return {
            "gradcam_available": True,
            "gradcam_image": _to_b64(pil_ov),
            "gradcam_url": f"/static/gradcam/{overlay_filename}",
            "gradcam_heatmap": _to_b64(pil_hm),
            "gradcam_heatmap_url": f"/static/gradcam/{heatmap_filename}",
            "gradcam_highlight_image": _to_b64(pil_hl),
            "gradcam_highlight_url": f"/static/gradcam/{highlight_filename}",
            "regions": regions,
            "progression": progression,
            "narrative_explanation": narrative,
        }
    except Exception as exc:
        print(f"[WARN] Grad-CAM computation skipped/failed: {exc}")
        return {
            "gradcam_available": False,
            "gradcam_image": None,
            "gradcam_url": None,
            "gradcam_heatmap": None,
            "gradcam_heatmap_url": None,
            "gradcam_highlight_image": None,
            "gradcam_highlight_url": None,
            "regions": [],
            "progression": {},
            "narrative_explanation": None,
        }


# ── Prediction Endpoints (Auth Required) ──────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(
    file:         UploadFile = File(...),
    threshold:    float      = Form(default=0.5),
    current_user: dict       = Depends(get_current_active_user),
):
    """
    Upload a chest X-ray image (JPEG/PNG) and get a binary prediction.
    Requires authentication. Result is saved to prediction history.
    """
    model = get_model()
    img_array, img_size = _read_upload(file)
    _validate_xray_image(img_array)  # Reject non-X-ray images

    t0 = time.perf_counter()
    result = predict_single(model, img_array, threshold=threshold)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    pid = str(uuid.uuid4())
    save_prediction(
        prediction_id=pid,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        probability=result["probability"],
        label_index=result["label_index"],
        threshold=threshold,
        inference_time_ms=round(elapsed_ms, 2),
        model_name=config.MODEL_NAME,
        image_filename=file.filename,
        image_size_bytes=img_size,
        endpoint="predict",
        user_id=current_user.get("user_id"),
    )

    cam_data = _generate_gradcam(model, img_array, pid)

    return PredictionResponse(
        prediction_id=pid,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        probability=result["probability"],
        label_index=result["label_index"],
        inference_time_ms=round(elapsed_ms, 2),
        gradcam_available=cam_data["gradcam_available"],
        gradcam_image=cam_data["gradcam_image"],
        gradcam_url=cam_data["gradcam_url"],
        gradcam_heatmap=cam_data["gradcam_heatmap"],
        gradcam_heatmap_url=cam_data["gradcam_heatmap_url"],
        gradcam_highlight_image=cam_data.get("gradcam_highlight_image"),
        gradcam_highlight_url=cam_data.get("gradcam_highlight_url"),
        regions=cam_data.get("regions", []),
        progression=cam_data.get("progression", {}),
        narrative_explanation=cam_data.get("narrative_explanation"),
    )


@app.post("/predict/uncertainty", response_model=UncertaintyResponse, tags=["Prediction"])
async def predict_uncertainty(
    file:         UploadFile = File(...),
    threshold:    float      = Form(default=0.5),
    n_passes:     int        = Form(default=30),
    current_user: dict       = Depends(get_current_active_user),
):
    """MC-Dropout uncertainty estimation. Requires authentication."""
    model = get_model()
    img_array, img_size = _read_upload(file)
    _validate_xray_image(img_array)  # Reject non-X-ray images

    t0 = time.perf_counter()
    result = predict_with_uncertainty(model, img_array, n_passes=n_passes, threshold=threshold)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    pid = str(uuid.uuid4())
    save_prediction(
        prediction_id=pid,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        probability=result["mean_prob"],
        label_index=result["label_index"],
        threshold=threshold,
        inference_time_ms=round(elapsed_ms, 2),
        model_name=config.MODEL_NAME,
        image_filename=file.filename,
        image_size_bytes=img_size,
        endpoint="uncertainty",
        n_passes=n_passes,
        uncertainty_std=result["uncertainty_std"],
        user_id=current_user.get("user_id"),
    )

    cam_data = _generate_gradcam(model, img_array, pid)

    return UncertaintyResponse(
        prediction_id=pid,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        mean_prob=result["mean_prob"],
        uncertainty_std=result["uncertainty_std"],
        label_index=result["label_index"],
        n_passes=n_passes,
        inference_time_ms=round(elapsed_ms, 2),
        gradcam_available=cam_data["gradcam_available"],
        gradcam_image=cam_data["gradcam_image"],
        gradcam_url=cam_data["gradcam_url"],
        gradcam_heatmap=cam_data["gradcam_heatmap"],
        gradcam_heatmap_url=cam_data["gradcam_heatmap_url"],
        gradcam_highlight_image=cam_data.get("gradcam_highlight_image"),
        gradcam_highlight_url=cam_data.get("gradcam_highlight_url"),
        regions=cam_data.get("regions", []),
        progression=cam_data.get("progression", {}),
        narrative_explanation=cam_data.get("narrative_explanation"),
    )


@app.get("/predictions", tags=["Prediction"])
async def get_predictions(
    limit:        int  = 50,
    offset:       int  = 0,
    current_user: dict = Depends(get_current_active_user),
):
    """Return the current user's prediction history."""
    is_admin = current_user.get("role") == "admin"
    uid      = None if is_admin else current_user.get("user_id")
    rows     = list_predictions(user_id=uid, limit=limit, offset=offset)
    return {"count": len(rows), "predictions": rows}


# ── Doctor Feedback & Clinical Report Endpoints ───────────────────────────────
@app.post("/predictions/{prediction_id}/feedback", tags=["Doctor Feedback"])
async def submit_feedback(
    prediction_id: str,
    feedback: DoctorFeedbackRequest,
    current_user: dict = Depends(get_current_active_user),
):
    """Save doctor/radiologist clinical feedback and verification on an AI prediction."""
    pred = get_prediction_by_id(prediction_id)

    doctor_name = feedback.doctor_name or current_user.get("username", "Radiologist")
    res = save_doctor_feedback(
        prediction_id=prediction_id,
        agreement=feedback.agreement,
        actual_diagnosis=feedback.actual_diagnosis,
        doctor_id=current_user.get("user_id"),
        doctor_name=doctor_name,
        severity_assessment=feedback.severity_assessment,
        notes=feedback.notes,
    )
    insert_audit_log(
        action="DOCTOR_FEEDBACK",
        status="SUCCESS",
        user_id=current_user.get("user_id"),
        username=current_user.get("username"),
        resource=f"/predictions/{prediction_id}/feedback",
        detail={
            "prediction_id": prediction_id,
            "agreement": feedback.agreement,
            "actual_diagnosis": feedback.actual_diagnosis,
        }
    )
    return {"status": "ok", "message": "Doctor review saved successfully.", "feedback": res}


@app.get("/predictions/{prediction_id}/feedback", tags=["Doctor Feedback"])
async def get_feedback(
    prediction_id: str,
    current_user: dict = Depends(get_current_active_user),
):
    """Retrieve all doctor/radiologist reviews associated with a prediction."""
    reviews = get_doctor_feedback_for_prediction(prediction_id)
    return {"prediction_id": prediction_id, "reviews": reviews}


@app.get("/predictions/{prediction_id}/report", tags=["Clinical Report"])
async def get_clinical_report(
    prediction_id: str,
    current_user: dict = Depends(get_current_active_user),
):
    """Generate structured clinical radiology diagnostic report for a prediction."""
    pred = get_prediction_by_id(prediction_id)
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction not found.")

    reviews = get_doctor_feedback_for_prediction(prediction_id)
    return {
        "report_id": f"PNEUMO-REP-{prediction_id[:8].upper()}",
        "facility": "PneumoScan AI Thoracic Imaging & Diagnostic Center",
        "study_metadata": pred,
        "physician_reviews": reviews,
        "report_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }



# ── Evaluation Endpoints (Radiologist / Admin only) ───────────────────────────
@app.post("/evaluate", response_model=EvaluationResponse, tags=["Evaluation"])
async def evaluate_model(
    background_tasks: BackgroundTasks,
    _user: dict = Depends(require_role("admin", "radiologist")),
):
    """Trigger full test-set evaluation. Admin/radiologist only."""
    def _run():
        try:
            run_evaluation()
        except Exception as e:
            print(f"[ERROR] Evaluation failed: {e}")

    background_tasks.add_task(_run)
    return EvaluationResponse(status="started — check logs/evaluation_results.json")


@app.get("/evaluate/results", tags=["Evaluation"])
def get_evaluation_results(
    _user: dict = Depends(require_role("admin", "radiologist")),
):
    res_path = os.path.join(config.LOG_DIR, "evaluation_results.json")
    if not os.path.exists(res_path):
        raise HTTPException(status_code=404, detail="No results found. Run POST /evaluate first.")
    with open(res_path) as f:
        return json.load(f)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
