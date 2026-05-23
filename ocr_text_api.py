import os
import time
import logging
import uuid
import shutil
import re
import cv2
import numpy as np
import uvicorn
from typing import List, Optional, Any
from fastapi import FastAPI, Request, UploadFile, File, Form, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("OCR-API")

# =============================================================================
# ENVIRONMENT VARIABLES & CONFIGURATION
# =============================================================================
UPLOAD_DIR = os.getenv("OCR_UPLOAD_DIR", "uploads")
MAX_FILE_SIZE = int(os.getenv("OCR_MAX_FILE_SIZE", 15 * 1024 * 1024))  # Default 15 MB
API_KEY_HEADER = "x-api-key"
OCR_API_KEY = os.getenv("OCR_API_KEY", "sk_ocr_secure_api_2026").strip()

# Parse CORS allowed origins from environment
def _parse_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw:
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]

ALLOWED_ORIGINS = _parse_allowed_origins()

# Allowed image MIME types and extensions
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# =============================================================================
# GLOBAL OCR ENGINE INITIALIZATION
# =============================================================================
# EasyOCR Reader is stored globally to prevent reloading models on every request.
# The reader is initialized during the startup event.
ocr_reader: Optional[Any] = None

# =============================================================================
# FASTAPI APPLICATION SETUP
# =============================================================================
app = FastAPI(
    title="Multilingual OCR Text Extraction API",
    description=(
        "Production-grade microservice to perform high-accuracy OCR on images "
        "supporting English, Hindi, Marathi, and Tamil. Fully optimized for Flutter clients."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware config
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom HTTP Middleware for API Key verification
@app.middleware("http")
async def verify_api_key(request: Request, call_next):
    """
    Enforces API Key check for all requests routes starting with '/api/v1'.
    Allows OPTIONS preflight requests to bypass without authorization.
    """
    # Secure API endpoints gate
    if request.url.path.startswith("/api/v1") and request.method != "OPTIONS":
        provided_key = request.headers.get(API_KEY_HEADER, "").strip()
        if not provided_key or provided_key != OCR_API_KEY:
            # request.client may be None in some ASGI servers; guard access
            client_host = getattr(request.client, "host", "unknown") if request.client else "unknown"
            logger.warning(f"Unauthorized access attempt block from IP: {client_host}")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "success": False,
                    "detail": "Invalid API Key"
                }
            )
    return await call_next(request)

# Startup lifecycle event
@app.on_event("startup")
def startup_event():
    global ocr_reader
    logger.info("Initializing Multilingual OCR API...")
    
    # Ensure temporary upload directory exists
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    logger.info(f"Upload directory verified at: {UPLOAD_DIR}")
    
    # Import easyocr lazily to speed up simple operations or CLI imports
    try:
        import easyocr
        import torch
        
        use_gpu = torch.cuda.is_available()
        device_name = "GPU (CUDA)" if use_gpu else "CPU"
        logger.info(f"EasyOCR reader loading with {device_name} support...")
        
        # Load language weights for English, Hindi, Marathi, and Tamil
        ocr_reader = easyocr.Reader(["en", "hi", "mr", "ta"], gpu=use_gpu)
        logger.info("EasyOCR multilingual engine successfully loaded.")
    except Exception as e:
        logger.error(f"Critical failure during EasyOCR initialization: {e}", exc_info=True)
        raise RuntimeError("Failed to start EasyOCR engine") from e

# Shutdown lifecycle event
@app.on_event("shutdown")
def shutdown_event():
    logger.info("Shutting down OCR API...")
    # Optional: cleanup remaining uploads on clean shutdown
    if os.path.exists(UPLOAD_DIR):
        try:
            shutil.rmtree(UPLOAD_DIR)
            logger.info("Temporary upload files cleaned up successfully.")
        except Exception as e:
            logger.warning(f"Failed to clear uploads directory on shutdown: {e}")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def preprocess_image(image_path: str, output_path: str) -> None:
    """
    OpenCV processing pipeline optimized for camera images and noisy/blurry text.
    Includes:
      1. Auto resizing based on aspect ratio
      2. Bilateral filtering to reduce background noise while preserving edge sharp lines
      3. Grayscale conversion
      4. Adaptive contrast enhancement (CLAHE)
      5. Unsharp masking for crisp text lines
    """
    logger.info(f"Running OpenCV image preprocessing on: {image_path}")
    
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("OpenCV failed to read the image file")

    h, w = img.shape[:2]
    
    # 1. Resize Optimization: Upscale small images, downscale massive images
    # Optimal height for EasyOCR is roughly 1200-1800px for document pages
    max_dim = max(h, w)
    min_dim = min(h, w)
    
    if max_dim > 2500:
        scale = 1800.0 / max_dim
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        logger.info(f"Image resized down from {w}x{h} to {img.shape[1]}x{img.shape[0]}")
    elif min_dim < 600:
        scale = 1200.0 / min_dim
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        logger.info(f"Image resized up from {w}x{h} to {img.shape[1]}x{img.shape[0]}")

    # 2. Grayscale Conversion
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Noise Reduction: Bilateral Filter keeps the text boundaries sharp
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    # 4. Contrast Enhancement: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # This mitigates low-light, shadows, and uneven smartphone camera lighting.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_img = clahe.apply(denoised)

    # 5. Image Sharpening: Unsharp Mask
    # Adds high-frequency detail back into the text boundaries.
    blurred = cv2.GaussianBlur(contrast_img, (0, 0), 3)
    sharpened = cv2.addWeighted(contrast_img, 1.5, blurred, -0.5, 0)

    # Save to the output path
    cv2.imwrite(output_path, sharpened)
    logger.info(f"Preprocessed image written to: {output_path}")

def detect_languages_from_text(text: str) -> List[str]:
    """
    Unicode-based script detection to flag active languages in the text.
    - English (Latin alphabet): [a-zA-Z]
    - Hindi / Marathi (Devanagari script): \u0900-\u097F
    - Tamil (Tamil script): \u0B80-\u0BFF
    """
    detected = []
    if not text:
        return detected

    # Compile regex patterns
    latin_pattern = re.compile(r"[a-zA-Z]")
    devanagari_pattern = re.compile(r"[\u0900-\u097F]")
    tamil_pattern = re.compile(r"[\u0B80-\u0BFF]")

    # Check matches (require at least a small threshold of letters to filter out edge cases/noise)
    has_latin = bool(latin_pattern.search(text))
    has_devanagari = bool(devanagari_pattern.search(text))
    has_tamil = bool(tamil_pattern.search(text))

    if has_latin:
        detected.append("English")
    if has_devanagari:
        # Hindi and Marathi share the Devanagari script.
        # Since they are both supported, we map Devanagari to both Hindi and Marathi.
        detected.append("Hindi")
        detected.append("Marathi")
    if has_tamil:
        detected.append("Tamil")

    return detected

# =============================================================================
# PYDANTIC SCHEMAS
# =============================================================================
class HealthzResponse(BaseModel):
    status: str = "ok"


class RootResponse(BaseModel):
    message: str = "Multilingual OCR API Running"

class OCRTextResponse(BaseModel):
    success: bool = Field(..., description="Flags successful API extraction execution")
    filename: str = Field(..., description="Uploaded image file name")
    language_detected: List[str] = Field(..., description="List of detected languages in the processed text")
    extracted_text: str = Field(..., description="Raw formatted text returned by the OCR engine")
    confidence_score: float = Field(..., description="Average confidence score of extracted text (0.0 to 1.0)")
    processing_time: str = Field(..., description="Total time taken to preprocess and perform OCR")

# =============================================================================
# ENDPOINTS
# =============================================================================

# Root status route
@app.get("/", response_model=RootResponse)
async def get_root():
    """
    Root status endpoint. Returns basic running status message.
    """
    return RootResponse(message="Multilingual OCR API Running")

# Healthz route
@app.get("/healthz", response_model=HealthzResponse)
async def get_healthz():
    """
    Health check endpoint for container environments (AWS, Railway, Kubernetes, etc.)
    """
    if ocr_reader is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OCR model has not finished initializing"
        )
    return HealthzResponse(status="ok")

# OCR Text Extraction Endpoint
@app.post(
    "/api/v1/extract-text",
    response_model=OCRTextResponse,
    responses={
        400: {"description": "Invalid file type, invalid image, or request structure error"},
        401: {"description": "API Key is unauthorized, invalid, or missing"},
        413: {"description": "Uploaded file size exceeds the allowed limit"},
        500: {"description": "Internal server error during OCR processing"}
    }
)
async def extract_text(
    file: UploadFile = File(..., description="Multipart file upload (JPG, JPEG, PNG, WEBP)"),
    preprocess: bool = Query(
        default=True,
        description="Whether to run the OpenCV image cleaning pipeline to boost accuracy"
    )
):
    """
    Extract multilingual text from an uploaded image (JPEG, PNG, WEBP).
    Highly optimized for handheld camera captures and book covers.
    
    API Key protection must be supplied via the 'x-api-key' header.
    """
    if ocr_reader is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OCR service is currently warming up. Please try again in a few moments."
        )

    # 1. Secure Upload & Extension Validations
    # Ensure filename is a non-empty string; fall back to a generated name when missing
    filename = str(file.filename) if file.filename else f"uploaded_{uuid.uuid4().hex[:8]}.png"
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file extension '.{ext}'. Supported extensions: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid content type '{file.content_type}'. Supported MIME types: {', '.join(ALLOWED_MIME_TYPES)}"
        )

    start_time = time.perf_counter()
    unique_id = uuid.uuid4().hex
    temp_original_path = os.path.join(UPLOAD_DIR, f"orig_{unique_id}_{filename}")
    temp_processed_path = os.path.join(UPLOAD_DIR, f"proc_{unique_id}.png")

    try:
        # 2. File size validation (Read in chunks to avoid blowing up memory)
        content_size = 0
        with open(temp_original_path, "wb") as buffer:
            while True:
                chunk = await file.read(8192)
                if not chunk:
                    break
                content_size += len(chunk)
                if content_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File too large. Maximum size allowed is {MAX_FILE_SIZE // (1024*1024)}MB."
                    )
                buffer.write(chunk)

        # Check for empty file
        if content_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file uploaded."
            )

        # Determine path to feed to EasyOCR
        target_ocr_path = temp_original_path
        if preprocess:
            try:
                preprocess_image(temp_original_path, temp_processed_path)
                target_ocr_path = temp_processed_path
            except Exception as e:
                logger.error(f"Image preprocessing failed, falling back to raw image: {e}")
                # Fallback to original image if preprocessing encounters an issue (e.g. CV2 decode error)
                target_ocr_path = temp_original_path

        # 3. Perform OCR Text Extraction using global EasyOCR reader
        logger.info(f"Running EasyOCR inference on: {target_ocr_path}")
        
        # detail=1 -> returns List[Tuple[List[List[int]], str, float]] = (bbox, text, confidence)
        ocr_results = ocr_reader.readtext(target_ocr_path, detail=1)
        
        # 4. Process Results
        extracted_text_blocks = []
        confidence_accum = 0.0
        text_length_accum = 0

        for bbox, text, conf in ocr_results:
            clean_text = text.strip()
            if clean_text:
                extracted_text_blocks.append(clean_text)
                # Weighted confidence based on text length to prevent punctuation/short artifacts from skewing average
                weight = len(clean_text)
                confidence_accum += conf * weight
                text_length_accum += weight

        # Combine text blocks with newlines
        full_text = "\n".join(extracted_text_blocks)
        
        # Calculate weighted average confidence
        avg_confidence = 0.0
        if text_length_accum > 0:
            avg_confidence = round(confidence_accum / text_length_accum, 4)
        elif ocr_results:
            # Fallback simple average if text length-weighted math somehow results in zero length
            avg_confidence = round(sum(conf for _, _, conf in ocr_results) / len(ocr_results), 4)

        # Script-based Language detection
        languages = detect_languages_from_text(full_text)

        # Stop timer
        elapsed_time = time.perf_counter() - start_time
        processing_time_str = f"{elapsed_time:.2f}s"

        logger.info(f"Successful OCR execution: {filename} in {processing_time_str}. Confidence: {avg_confidence}")

        return OCRTextResponse(
            success=True,
            filename=filename,
            language_detected=languages,
            extracted_text=full_text,
            confidence_score=avg_confidence,
            processing_time=processing_time_str
        )

    except HTTPException:
        # Re-raise user validation/size HTTP exceptions directly
        raise
    except Exception as e:
        logger.error(f"Internal server error during OCR API request: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the image. Please verify file integrity."
        )
    finally:
        # 5. Local Temp Files Clean-up
        for path in (temp_original_path, temp_processed_path):
            if os.path.exists(path):
                try:
                    os.remove(path)
                    logger.info(f"Cleaned up temp path: {path}")
                except Exception as clean_err:
                    logger.warning(f"Error cleaning up temp file {path}: {clean_err}")

# =============================================================================
# MAIN SERVER RUNNER
# =============================================================================
if __name__ == "__main__":
    logger.info("Starting Uvicorn live server...")
    uvicorn.run(
        "ocr_text_api:app",
        host="0.0.0.0",
        port=9000,
        reload=False  # Disabled reload in production for model memory leak protection
    )
