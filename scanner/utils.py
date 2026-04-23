"""
AI Book Scanner — utils.py
==========================
Complete OCR pipeline with:
  • OpenCV preprocessing (grayscale, blur, adaptive threshold, bilateral filter, dilation)
  • Multi-pass EasyOCR (original + preprocessed variants + 4 rotations)
  • Pytesseract fallback (graceful no-op if Tesseract not installed)
  • OCR confidence status reporting
  • Author NLP extraction
  • Color/pattern recognition (unchanged)
  • Google Books API integration (unchanged)

ML Algorithms used:
  1. Text Detection  → CRAFT  (Character Region Awareness for Text Detection)
  2. Text Recognition→ CRNN   (Conv + BiLSTM + CTC decoder)
  3. Color Recognition→ K-Means Clustering (via ColorThief / Median Cut)
  4. Pattern Detection→ Pixel variance heuristics
  5. Translation     → Google Translate API (deep-translator)
"""

import os
import re
import io
import tempfile
import logging
from functools import lru_cache

import numpy as np
import cv2
import easyocr
import requests
from PIL import Image, ImageEnhance, ImageFilter
from colorthief import ColorThief
from deep_translator import GoogleTranslator

# ─── Logger ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ─── OCR Status Constants ─────────────────────────────────────────────────────
OCR_STATUS_OK               = "OK"
OCR_STATUS_LOW_CONFIDENCE   = "LOW_CONFIDENCE"
OCR_STATUS_TESSERACT_FB     = "TESSERACT_FALLBACK"
OCR_STATUS_NO_TEXT          = "NO_TEXT_DETECTED"

# Thresholds — kept low so real text is never discarded
MIN_CONFIDENCE              = 0.25   # drop results below this (was 0.40 — too strict)
LOW_CONFIDENCE_THRESHOLD    = 0.45   # below this = warn user  (was 0.55 — too strict)
MIN_TEXT_LENGTH             = 4      # shorter = suspicious     (was 8 — rejected short titles)

# ─── EasyOCR Reader (singleton) ──────────────────────────────────────────────
# We try to initialize with as many requested languages as possible.
# Some languages like Tamil ('ta') have restricted compatibility in EasyOCR.

_REQUESTED_LANGS = ['en', 'hi', 'mr', 'ta', 'te']
_STABLE_LANGS = ['en', 'hi', 'mr']

reader = None
try:
    logger.info("Attempting to load EasyOCR with: %s", _REQUESTED_LANGS)
    reader = easyocr.Reader(_REQUESTED_LANGS, gpu=False, verbose=False)
    logger.info("EasyOCR loaded successfully with full language set.")
except Exception as e:
    logger.warning("EasyOCR full set failed: %s. Trying stable set: %s", e, _STABLE_LANGS)
    try:
        reader = easyocr.Reader(_STABLE_LANGS, gpu=False, verbose=False)
        logger.info("EasyOCR loaded with stable language set.")
    except Exception as e2:
        logger.error("EasyOCR table set failed: %s. Falling back to English.", e2)
        try:
            reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            logger.info("EasyOCR loaded with English ONLY.")
        except Exception as e3:
            logger.error("EasyOCR failed completely: %s", e3)
            reader = None

# ─── Pytesseract (optional) ───────────────────────────────────────────────────
try:
    import pytesseract
    _TESSERACT_AVAILABLE = True
    logger.info("Pytesseract is available.")
except ImportError:
    _TESSERACT_AVAILABLE = False
    logger.info("Pytesseract not installed — Tesseract fallback disabled.")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: IMAGE I/O HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _load_image(image_input):
    """
    Normalise any image input (bytes, BytesIO, file-like, path string) into:
      - A PIL Image (RGB)
      - An OpenCV ndarray (BGR)
    Returns (pil_image, cv_image)
    """
    if isinstance(image_input, str) and os.path.exists(image_input):
        pil_image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, (bytes, bytearray)):
        pil_image = Image.open(io.BytesIO(image_input)).convert("RGB")
    else:
        raw = image_input.read()
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")

    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return pil_image, cv_image


def _pil_to_temp_path(pil_image, suffix=".jpg"):
    """Save a PIL image to a temp file and return its path."""
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    pil_image.save(tmp.name, "JPEG", quality=95)
    tmp.close()
    return tmp.name


def _cv_to_pil(cv_img):
    """Convert OpenCV BGR image to PIL RGB image."""
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: OPENCV PREPROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_for_ocr(pil_image):
    """
    Apply a multi-stage OpenCV preprocessing pipeline to improve OCR accuracy.

    WHY EACH STEP:
    ─────────────────────────────────────────────────────
    1. Grayscale     → Removes colour noise; OCR only needs luminance
    2. Resize        → Scale up small images so characters are larger
    3. Gaussian blur → Reduces high-frequency sensor noise before thresholding
    4. Adaptive threshold → Handles uneven lighting (book covers lit from one side)
                        Creates pure black/white image that CRAFT loves
    5. Bilateral filter  → Smooths within regions but keeps sharp edges
    6. Morphological dilation → Thickens thin strokes (fancy/thin fonts become fat)
    7. Sharpened variant → Boosts PIL contrast + unsharp mask for a 3rd variant
    ─────────────────────────────────────────────────────
    Returns dict of PIL images: {
        'grayscale':   PIL grayscale image,
        'threshold':   adaptive-thresholded image,
        'sharpened':   contrast-boosted + unsharp-masked PIL image,
    }
    """
    # Convert PIL → OpenCV BGR
    cv_img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    # ── Step 1: Grayscale ──────────────────────────────────────────────────────
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # ── Step 2: Resize up if image is small ───────────────────────────────────
    h, w = gray.shape
    if max(h, w) < 800:
        scale = 800 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # ── Step 3: Gaussian Blur (denoise) ───────────────────────────────────────
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # ── Step 4: Adaptive Thresholding ─────────────────────────────────────────
    # blockSize=15 adapts to local 15×15 pixel region — handles shadows
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=8
    )

    # ── Step 5: Bilateral Filter ───────────────────────────────────────────────
    # d=9 diameter, sigmaColor/sigmaSpace control smoothing strength
    bilateral = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # ── Step 6: Morphological Dilation (thicken thin strokes) ─────────────────
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated_thresh = cv2.dilate(thresh, kernel, iterations=1)

    # ── Step 7: Sharpened variant via PIL ─────────────────────────────────────
    pil_enhanced = ImageEnhance.Contrast(pil_image).enhance(2.0)
    pil_enhanced = ImageEnhance.Sharpness(pil_enhanced).enhance(2.5)
    pil_enhanced = pil_enhanced.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

    return {
        'grayscale':  Image.fromarray(gray),
        'threshold':  Image.fromarray(dilated_thresh),
        'bilateral':  Image.fromarray(bilateral),
        'sharpened':  pil_enhanced,
    }


def _rotate_pil(pil_image, angle):
    """Rotate PIL image by angle degrees (90, 180, 270 without clipping)."""
    return pil_image.rotate(angle, expand=True, resample=Image.BICUBIC)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: SINGLE-PASS EASYOCR
# ═══════════════════════════════════════════════════════════════════════════════

def _run_easyocr_on_pil(pil_image, min_conf=MIN_CONFIDENCE):
    """
    Run a single EasyOCR pass on a PIL image.
    Returns (text: str, avg_confidence: float, raw_results: list)
    raw_results is the list of (bbox, text, prob) tuples above min_conf, sorted top-to-bottom.
    """
    if not reader:
        return "", 0.0, []

    tmp_path = _pil_to_temp_path(pil_image)
    try:
        results = reader.readtext(
            tmp_path,
            detail=1,
            paragraph=False,
            width_ths=0.7,
            contrast_ths=0.05,   # lower = detect lighter/faded text
            min_size=10,         # skip tiny noise blobs
        )
    except Exception as e:
        logger.warning("[OCR] EasyOCR pass failed: %s", e)
        return "", 0.0, []
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not results:
        return "", 0.0, []

    # Keep ALL results above min_conf (lowered to 0.25)
    confident = [r for r in results if r[2] >= min_conf]
    if not confident:
        # If nothing passes threshold, return the single best result anyway
        best = max(results, key=lambda r: r[2])
        confident = [best]

    # Sort top-to-bottom by Y coordinate (natural reading order)
    confident.sort(key=lambda r: r[0][0][1])

    words = [text.strip() for _, text, _ in confident if len(text.strip()) >= 1]
    joined = " ".join(words)
    avg_conf = float(np.mean([prob for _, _, prob in confident]))

    return joined, avg_conf, confident


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: MULTI-PASS OCR  (the core improvement)
# ═══════════════════════════════════════════════════════════════════════════════

def multi_pass_ocr(pil_image):
    """
    Run OCR on multiple image variants and rotations, then pick the best result.

    Variants tried (in order):
      1. Original image
      2. Grayscale (OpenCV)
      3. Adaptive-thresholded (OpenCV)
      4. Bilateral-filtered (OpenCV)
      5. Contrast-sharpened (PIL)
      6. Best variant rotated 90°
      7. Best variant rotated 180°
      8. Best variant rotated 270°

    Scoring function:
      score = avg_confidence × sqrt(len(text))
    This rewards both confidence and richness of extracted text.

    Returns:
      (best_text: str, best_score: float, avg_confidence: float, best_raw_results: list)
    best_raw_results holds the (bbox, text, prob) list from the winning pass
    so the pipeline can reuse them for title extraction without a second OCR call.
    """
    if not reader:
        return "", 0.0, 0.0, []

    logger.info("[OCR] Starting multi-pass OCR…")

    # ── Build variant list ────────────────────────────────────────────────────
    preprocessed = preprocess_for_ocr(pil_image)
    variants = [
        ("original",    pil_image),
        ("grayscale",   preprocessed['grayscale'].convert("RGB")),
        ("threshold",   preprocessed['threshold'].convert("RGB")),
        ("bilateral",   preprocessed['bilateral'].convert("RGB")),
        ("sharpened",   preprocessed['sharpened']),
    ]

    best_text      = ""
    best_score     = -1.0
    best_conf      = 0.0
    best_variant   = None
    best_raw       = []

    # ── Pass 1–5: static variants ─────────────────────────────────────────────
    for name, img in variants:
        text, conf, raw = _run_easyocr_on_pil(img)
        score = conf * (len(text) ** 0.5)   # quality score
        logger.info("[OCR] Variant='%s' conf=%.2f chars=%d score=%.2f text='%s'",
                    name, conf, len(text), score, text[:40])
        if score > best_score:
            best_score   = score
            best_text    = text
            best_conf    = conf
            best_variant = img
            best_raw     = raw

    # ── Pass 6–8: rotations on best candidate so far ─────────────────────────
    if best_variant is not None:
        for angle in (90, 180, 270):
            rotated = _rotate_pil(best_variant, angle)
            text, conf, raw = _run_easyocr_on_pil(rotated)
            score = conf * (len(text) ** 0.5)
            logger.info("[OCR] Rotation=%d° conf=%.2f chars=%d score=%.2f", angle, conf, len(text), score)
            if score > best_score:
                best_score = score
                best_text  = text
                best_conf  = conf
                best_raw   = raw

    logger.info("[OCR] Best result — score=%.2f conf=%.2f text='%s'",
                best_score, best_conf, best_text[:80])
    return best_text, best_score, best_conf, best_raw


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: PYTESSERACT FALLBACK
# ═══════════════════════════════════════════════════════════════════════════════

def _pytesseract_fallback(pil_image):
    """
    Run Pytesseract OCR as a backup engine.
    Uses --oem 3 (LSTM) and --psm 3 (automatic page segmentation).
    Multilang: eng+hin+mar+tam+tel (Tesseract language packs required).

    Returns (text: str, available: bool)
    If pytesseract is not installed → returns ("", False).
    If Tesseract binary is missing → returns ("", False) gracefully.
    """
    if not _TESSERACT_AVAILABLE:
        return "", False

    try:
        # Try multilingual; fall back to eng only if langs not installed
        try:
            lang_str = "eng+hin+mar+tam+tel"
            text = pytesseract.image_to_string(
                pil_image,
                lang=lang_str,
                config="--oem 3 --psm 3"
            )
        except pytesseract.TesseractError:
            # Language packs may not be installed — try English only
            text = pytesseract.image_to_string(
                pil_image,
                lang="eng",
                config="--oem 3 --psm 3"
            )

        text = text.strip()
        logger.info("[OCR] Pytesseract result: %d chars", len(text))
        return text, True

    except Exception as e:
        logger.warning("[OCR] Pytesseract failed: %s", e)
        return "", False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: MASTER FALLBACK CHAIN
# ═══════════════════════════════════════════════════════════════════════════════

def extract_text_with_fallback(pil_image):
    """
    Master OCR extraction with multi-level fallback.
    Accepts a PIL Image directly (caller is responsible for _load_image).

    Level 1 → EasyOCR multi-pass (5 variants + 3 rotations)
    Level 2 → Pytesseract (if installed)
    Level 3 → Returns NO_TEXT_DETECTED status

    Returns dict:
    {
        "text":       str,    — best extracted text
        "status":     str,    — OCR_STATUS_* constant
        "confidence": float,  — 0.0–1.0
        "message":    str,    — human-readable explanation
        "best_raw":   list,   — raw (bbox, text, prob) list for title extraction
    }
    IMPORTANT: best_raw is always included so the caller never needs a
    second multi_pass_ocr call for title extraction.
    """
    # ── Level 1: EasyOCR multi-pass ───────────────────────────────────────────
    text, score, conf, best_raw = multi_pass_ocr(pil_image)

    if text and len(text) >= MIN_TEXT_LENGTH:
        if conf >= LOW_CONFIDENCE_THRESHOLD:
            return {
                "text":       text,
                "status":     OCR_STATUS_OK,
                "confidence": conf,
                "message":    "Text extracted successfully.",
                "best_raw":   best_raw,
            }
        else:
            return {
                "text":       text,
                "status":     OCR_STATUS_LOW_CONFIDENCE,
                "confidence": conf,
                "message":    (
                    "Image quality is low — OCR results may be inaccurate. "
                    "Please verify the extracted details carefully."
                ),
                "best_raw":   best_raw,
            }

    # ── Level 2: Pytesseract fallback ────────────────────────────────────────
    logger.info("[OCR] EasyOCR weak (len=%d conf=%.2f) — trying Pytesseract…",
                len(text), conf)
    tess_text, tess_ok = _pytesseract_fallback(pil_image)

    if tess_ok and tess_text and len(tess_text) >= MIN_TEXT_LENGTH:
        return {
            "text":       tess_text,
            "status":     OCR_STATUS_TESSERACT_FB,
            "confidence": 0.5,
            "message":    (
                "EasyOCR had low confidence. Backup OCR (Tesseract) was used — "
                "please verify the extracted details."
            ),
            "best_raw":   best_raw,   # keep EasyOCR bboxes for title heuristic
        }

    # ── Level 3: No text detected ─────────────────────────────────────────────
    logger.warning("[OCR] All OCR methods failed — no usable text found.")
    return {
        "text":       text or "",
        "status":     OCR_STATUS_NO_TEXT,
        "confidence": 0.0,
        "message":    (
            "Could not extract text from this image. "
            "Try: better lighting, steady camera, avoid glare, or scan the barcode."
        ),
        "best_raw":   best_raw,
    }


# Skip Keywords: filter out decorative or technical book text
SKIP_KEYWORDS = [
    "REVISED", "EXPANDED", "BESTSELLER", "EDITION", "NEW YORK TIMES", 
    "COPIES SOLD", "AUTHOR OF", "FOREWORD", "INTRODUCTION", "SERIES",
    "VOL", "PART", "PRINTER", "PUBLISHED", "ONLINE"
]

def _cluster_results_into_lines(raw_results, y_tolerance=15):
    """
    Cluster fragmented OCR fragments into coherent horizontal lines.
    Handles 'fancy' fonts where characters may be split across multiple bboxes.
    """
    if not raw_results:
        return []

    # Sort fragments by top Y coordinate
    fragments = sorted(raw_results, key=lambda r: r[0][0][1])
    
    lines = []
    if not fragments:
        return []
        
    current_line = [fragments[0]]
    
    for i in range(1, len(fragments)):
        prev_y = current_line[-1][0][0][1]
        curr_y = fragments[i][0][0][1]
        
        # If fragments are vertically close, they belong to the same line
        if abs(curr_y - prev_y) <= y_tolerance:
            current_line.append(fragments[i])
        else:
            lines.append(current_line)
            current_line = [fragments[i]]
    lines.append(current_line)
    
    # Within each line, sort fragments by X coordinate and join text
    processed_lines = []
    for line in lines:
        line.sort(key=lambda r: r[0][0][0])
        joined_text = " ".join([r[1] for r in line])
        # Calculate bounding box for the entire line
        all_x = [p[0] for r in line for p in r[0]]
        all_y = [p[1] for r in line for p in r[0]]
        line_bbox = [[min(all_x), min(all_y)], [max(all_x), min(all_y)], [max(all_x), max(all_y)], [min(all_x), max(all_y)]]
        
        # Average confidence
        avg_conf = sum([r[2] for r in line]) / len(line)
        processed_lines.append((line_bbox, joined_text, avg_conf))
        
    return processed_lines


def _clean_fancy_text(text):
    """
    Clean OCR artifacts and reconstruct spaced-out words (e.g., 'P U R P O S E').
    """
    if not text:
        return ""
    
    # 1. Normalize whitespace and characters
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 2. De-spacing logic: find single characters separated by spaces
    # Example: 'P U R P O S E' -> 'PURPOSE'
    # We look for 2+ single letters in a row.
    def _despace(match):
        return match.group(0).replace(" ", "")

    # This pattern finds sequences of single letters separated by a space
    # (e.g. "P U R P O S E" but not "IN MIDLIFE")
    text = re.sub(rf'\b(?:[A-Z]\s)+[A-Z]\b', _despace, text)
    
    # 3. Final cleaning (remove lone symbols often produced by low-conf OCR)
    text = re.sub(r'[^A-Za-z0-9\s₹$]', '', text)
    text = " ".join([w for w in text.split() if len(w) > 1 or w in "AI₹$"])
    
    return text.strip()


def _identify_and_group_title(clustered_lines, img_height):
    """
    Classify lines and merge them into a coherent title block.
    Excludes lines that look like authors, prices, or technical metadata.
    """
    if not clustered_lines:
        return ""

    # Sort lines by top Y position
    lines = sorted(clustered_lines, key=lambda r: r[0][0][1])
    
    title_parts = []
    author_guess_line = -1
    
    # 1. Identify Author Candidates (lines with "BY" or "by")
    for i, (bbox, text, conf) in enumerate(lines):
        text_upper = text.upper()
        if re.search(r'\bBY\s+', text_upper):
            author_guess_line = i
            break
            
    # 2. Collect Title Candidates
    for i, (bbox, text, conf) in enumerate(lines):
        if i == author_guess_line:
            continue
            
        text_upper = text.upper()
        
        # Skip technical info / edition markers
        if any(sk in text_upper for sk in SKIP_KEYWORDS):
            continue
            
        # Skip prices and ISBNs
        if identify_price(text) or re.search(r'\d{10,13}', text):
            continue
            
        # Heuristic: Title is usually in top 75% of the image
        if bbox[0][1] > img_height * 0.75:
            continue
            
        # Group adjacent lines if they appear close to each other
        if not title_parts:
            title_parts.append((bbox, text))
        else:
            prev_bbox = title_parts[-1][0]
            # If vertically within 8% of image height, merge! 
            if abs(bbox[0][1] - prev_bbox[2][1]) <= img_height * 0.08:
                title_parts.append((bbox, text))
            else:
                # If the new line is much larger than previous, it might be the start of THE title
                prev_h = abs(prev_bbox[2][1] - prev_bbox[0][1])
                curr_h = abs(bbox[2][1] - bbox[0][1])
                if curr_h > prev_h * 1.5:
                    title_parts = [(bbox, text)]
                else:
                    pass

    if not title_parts:
        return ""
        
    return " ".join([p[1] for p in title_parts])


def extract_title_from_results(raw_results, img_width, img_height):
    """
    Extract the book title from clustered OCR lines.
    Reuses cached results from the multi-pass step.
    """
    if not raw_results:
        return ""

    try:
        # 1. Cluster fragmented OCR into lines
        clustered = _cluster_results_into_lines(raw_results)
        if not clustered:
            return ""

        # 2. Clean stylized/fancy text for all candidates
        cleaned_lines = []
        for bbox, text, conf in clustered:
            cleaned = _clean_fancy_text(text)
            if len(cleaned) >= 2:
                cleaned_lines.append((bbox, cleaned, conf))
        
        # 3. Identify and Group the main title block
        title_block = _identify_and_group_title(cleaned_lines, img_height)
        
        if title_block:
            return title_block

        # Fallback to the largest area in top 50%
        top_lines = [r for r in cleaned_lines if r[0][0][1] <= img_height * 0.5]
        if top_lines:
            def _area(r):
                b = r[0]
                return abs(b[1][0] - b[0][0]) * abs(b[2][1] - b[0][1])
            return max(top_lines, key=_area)[1]

        return ""

    except Exception as e:
        logger.warning("Title extraction error: %s", e)
        return ""


def extract_author_from_text(text, exclude_title=""):
    """
    NLP pattern matching to find author names from raw OCR text.
    Handles 'fancy' name placements and avoids picking the title.
    """
    if not text:
        return ""

    # Pre-clean the text to handle stylized fonts
    text = _clean_fancy_text(text)
    exclude_title = _clean_fancy_text(exclude_title).upper()

    # Word character: letter from any script or ASCII alpha+hyphen+dot
    NAME_RE = r'[A-Za-z][A-Za-z\.\-]+(?:\s+[A-Za-z][A-Za-z\.\-]+){0,3}'

    en_patterns = [
        rf'\bwritten\s+by\s+({NAME_RE})',
        rf'\bedited\s+by\s+({NAME_RE})',
        rf'\bauthor[:\s]+({NAME_RE})',
        rf'\bby\s+({NAME_RE})',
    ]
    hi_patterns = [
        r'लेखक[:\s]*([^\n,।]{3,40})',
        r'लेखिका[:\s]*([^\n,।]{3,40})',
    ]

    for pattern in en_patterns + hi_patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            candidate = match.group(1).strip()
            # Don't pick the title as the author!
            if exclude_title and exclude_title in candidate.upper():
                continue
            if len(candidate) >= 3 and not candidate.isdigit() and len(candidate) <= 60:
                return candidate

    # FALLBACK: Take the last line IF IT LOOKS LIKE A NAME
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        last_line = lines[-1]
        # Ignore if it's identical to the title or too similar
        if exclude_title and (last_line.upper() in exclude_title or exclude_title in last_line.upper()):
            if len(lines) > 1:
                last_line = lines[-2]
            else:
                return ""

        words = last_line.split()
        if len(words) >= 2 and not any(c in last_line for c in "₹$0123456789") and len(last_line) < 40:
            return last_line
        
        if len(lines) > 1:
            prev_line = lines[-2]
            words = prev_line.split()
            if len(words) >= 2 and not any(c in prev_line for c in "₹$0123456789") and len(prev_line) < 40:
                return prev_line

    return ""


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: COLOR & PATTERN RECOGNITION  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

COLOR_NAMES = {
    "Red":    ((180, 255), (0, 80),   (0, 80)),
    "Orange": ((200, 255), (100, 180), (0, 60)),
    "Yellow": ((200, 255), (180, 255), (0, 80)),
    "Green":  ((0, 100),  (130, 255), (0, 100)),
    "Blue":   ((0, 100),  (0, 150),  (130, 255)),
    "Purple": ((100, 200), (0, 80),  (130, 255)),
    "Pink":   ((200, 255), (100, 180), (150, 255)),
    "Black":  ((0, 60),   (0, 60),   (0, 60)),
    "White":  ((200, 255), (200, 255), (200, 255)),
    "Gray":   ((80, 180), (80, 180), (80, 180)),
    "Brown":  ((100, 180), (50, 110), (0, 60)),
    "Cyan":   ((0, 80),   (180, 255), (180, 255)),
}


def _match_color_name(r, g, b):
    for name, (rng_r, rng_g, rng_b) in COLOR_NAMES.items():
        if rng_r[0] <= r <= rng_r[1] and rng_g[0] <= g <= rng_g[1] and rng_b[0] <= b <= rng_b[1]:
            return name
    return f"RGB({r},{g},{b})"


def recognize_cover_colors(pil_image, num_colors=5):
    """
    K-Means / Median Cut clustering via ColorThief to find dominant palette.
    Returns list of named colors + hex codes.
    """
    try:
        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG")
        buf.seek(0)
        ct = ColorThief(buf)
        palette = ct.get_palette(color_count=num_colors, quality=1)
        results = []
        for (r, g, b) in palette:
            name = _match_color_name(r, g, b)
            hex_code = f"#{r:02X}{g:02X}{b:02X}"
            results.append({"name": name, "hex": hex_code, "rgb": (r, g, b)})
        return results
    except Exception as e:
        logger.warning("Color recognition error: %s", e)
        return []


def detect_cover_pattern(pil_image):
    """
    Heuristic pattern recognition based on pixel statistics.
    Returns a human-readable pattern description string.
    """
    try:
        img_small = pil_image.resize((100, 100))
        arr = np.array(img_small, dtype=np.float32)

        brightness_var = float(np.std(arr))
        saturation = np.mean(np.max(arr, axis=2) - np.min(arr, axis=2))

        patterns = []

        if brightness_var < 18:
            patterns.append("Minimalist / Solid Color")
        elif brightness_var < 40:
            patterns.append("Clean / Simple Design")
        else:
            patterns.append("Complex / Illustrated Cover")

        if saturation > 120:
            patterns.append("Vibrant & Colorful")
        elif saturation < 30:
            patterns.append("Monochrome / Grayscale")
        else:
            patterns.append("Balanced Color Scheme")

        h_var = float(np.mean(np.std(arr, axis=1)))
        v_var = float(np.mean(np.std(arr, axis=0)))
        if abs(h_var - v_var) > 15:
            patterns.append("Gradient / Directional Design")

        return " | ".join(patterns)

    except Exception as e:
        logger.warning("Pattern detection error: %s", e)
        return "Unknown Pattern"


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9: LANGUAGE DETECTION & TRANSLATION  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def translate_text(text, target_lang="en"):
    """Translate text using Google Translate (deep-translator). Auto-detects source."""
    if not text or not text.strip():
        return text
    try:
        translated = GoogleTranslator(source="auto", target=target_lang).translate(text)
        return translated or text
    except Exception as e:
        logger.warning("Translation error: %s", e)
        return text


def detect_language(text):
    """
    Basic language detection by Unicode script character ranges.
    Returns label: 'Hindi/Marathi (Devanagari)', 'Tamil', 'Telugu', 'English', etc.
    """
    if not text:
        return "Unknown"
    counts = {
        "Hindi/Marathi (Devanagari)": sum(1 for c in text if '\u0900' <= c <= '\u097F'),
        "Tamil":   sum(1 for c in text if '\u0B80' <= c <= '\u0BFF'),
        "Telugu":  sum(1 for c in text if '\u0C00' <= c <= '\u0C7F'),
        "Malayalam": sum(1 for c in text if '\u0D00' <= c <= '\u0D7F'),
        "English": sum(1 for c in text if c.isascii() and c.isalpha()),
    }
    detected = max(counts, key=counts.get)
    return detected if counts[detected] > 0 else "English"


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10: NLP HELPERS  (price, category, domain)
# ═══════════════════════════════════════════════════════════════════════════════

def identify_price(text):
    """Extract price using regex. Supports ₹, Rs., $, USD, INR."""
    price_pattern = (
        r'(?:₹|Rs\.?|\$)\s*(\d+(?:,\d+)*(?:\.\d{2})?)'
        r'|(\d+(?:,\d+)*(?:\.\d{2})?)\s*(?:₹|Rs\.?|Rupees|Dollars|USD|INR)\b'
    )
    for match in re.finditer(price_pattern, text, re.IGNORECASE):
        return match.group(0).strip()
    return ""


def categorize_book(text):
    """Keyword-based book category classifier."""
    text_lower = text.lower()
    categories = {
        'Technology & Programming': [
            'python', 'java', 'programming', 'code', 'algorithm', 'software',
            'computer', 'django', 'javascript', 'data science', 'ai',
            'artificial intelligence', 'machine learning', 'deep learning', 'networking',
        ],
        'Science & Math': [
            'physics', 'chemistry', 'biology', 'mathematics', 'calculus',
            'algebra', 'science', 'quantum',
        ],
        'Business & Economics': [
            'business', 'economy', 'finance', 'trading', 'investment',
            'marketing', 'management', 'startup',
        ],
        'Fiction & Literature': [
            'novel', 'fiction', 'story', 'thriller', 'mystery',
            'fantasy', 'sci-fi', 'poetry',
        ],
        'History & Politics': [
            'history', 'politics', 'government', 'world war', 'ancient',
        ],
        'Self-Help': [
            'motivation', 'habits', 'success', 'mindset', 'self-help', 'productivity',
        ],
    }
    for category, keywords in categories.items():
        if any(keyword in text_lower for keyword in keywords):
            return category
    return "General / Uncategorized"


def identify_domain(category):
    """Map book category to domain label."""
    domains = {
        'Technology & Programming': 'Tech/IT',
        'Science & Math': 'Academics',
        'Business & Economics': 'Business',
        'Fiction & Literature': 'Entertainment',
        'History & Politics': 'Humanities',
        'Self-Help': 'Personal Development',
    }
    return domains.get(category, 'Other')


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11: GOOGLE BOOKS API  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_google_books_by_isbn(isbn):
    """
    Primary API: Query the Google Books API using ISBN.
    Endpoint: https://www.googleapis.com/books/v1/volumes?q=isbn:<isbn>
    """
    if not isbn:
        return {}
    
    base_url = "https://www.googleapis.com/books/v1/volumes"
    try:
        response = requests.get(base_url, params={"q": f"isbn:{isbn}"}, timeout=6)
        if response.status_code == 200:
            data = response.json()
            if "items" in data and len(data["items"]) > 0:
                vol = data["items"][0]["volumeInfo"]
                return {
                    "title":    vol.get("title", ""),
                    "author":   ", ".join(vol.get("authors", [])),
                    "category": ", ".join(vol.get("categories", [])),
                    "source":   "Google Books"
                }
    except Exception as e:
        logger.warning("Google Books API error: %s", e)
    return {}


def fetch_open_library_by_isbn(isbn):
    """
    Secondary API: Query the Open Library API.
    Endpoint: https://openlibrary.org/isbn/<isbn>.json
    """
    if not isbn:
        return {}
    
    url = f"https://openlibrary.org/isbn/{isbn}.json"
    try:
        response = requests.get(url, timeout=6)
        if response.status_code == 200:
            data = response.json()
            # Open Library meta-data extraction
            return {
                "title":    data.get("title", ""),
                "author":   ", ".join(data.get("by_statement", "").split(",")) if "by_statement" in data else "Unknown Author",
                "category": ", ".join(data.get("subjects", [])) if "subjects" in data else "General",
                "source":   "Open Library"
            }
    except Exception as e:
        logger.warning("Open Library API error: %s", e)
    return {}


def validate_isbn(isbn):
    """
    Normalize and validate ISBN (10 or 13 digits).
    Returns cleaned ISBN if valid, else None.
    """
    if not isbn:
        return None
    
    # Remove any non-alphanumeric characters (keep X for ISBN-10)
    cleaned = re.sub(r'[^0-9X]', '', isbn.upper())
    
    if len(cleaned) in [10, 13]:
        return cleaned
    return None


def fetch_google_books_data(query, is_isbn=False):
    """
    Legacy helper for backward compatibility or general search.
    Calls the specific ISBN fetcher if is_isbn=True.
    """
    if is_isbn:
        return fetch_google_books_by_isbn(query)
        
    base_url = "https://www.googleapis.com/books/v1/volumes"
    q_param = f"intitle:{query[:60]}"
    try:
        response = requests.get(base_url, params={"q": q_param}, timeout=6)
        if response.status_code == 200:
            data = response.json()
            if "items" in data and len(data["items"]) > 0:
                vol = data["items"][0]["volumeInfo"]
                return {
                    "title":    vol.get("title", ""),
                    "author":   ", ".join(vol.get("authors", [])),
                    "category": ", ".join(vol.get("categories", [])),
                }
    except Exception as e:
        logger.warning("Google Books API error: %s", e)
    return {}


def process_book_image_pipeline(image_input, isbn=None):
    """
    Complete AI Book Scanner Pipeline:

      Step 1  Decode image (bytes / path / file-like) → PIL Image
      Step 2  Multi-pass OCR with OpenCV preprocessing & rotations
      Step 3  Pytesseract fallback if EasyOCR weak
      Step 4  Smart title extraction (top-35% heuristic on sharpened image)
      Step 5  Author NLP extraction from raw text
      Step 6  Language detection → optional translation to English
      Step 7  Price regex + category keyword classifier
      Step 8  Cover color recognition (K-Means palette)
      Step 9  Cover pattern detection (pixel variance heuristics)
      Step 10 Google Books API (ISBN lookup or title search)
      Step 11 Smart merge: prefer ISBN data > OCR where available

    Returns dict with all extracted fields + ocr_status for UI feedback.
    """

    # ── Step 1–3: Decode image then run OCR (single multi_pass call) ────────
    pil_image, _ = _load_image(image_input)
    img_w, img_h  = pil_image.size

    # extract_text_with_fallback now accepts pil_image directly and returns
    # best_raw so we never need a second multi_pass_ocr call.
    ocr_result = extract_text_with_fallback(pil_image)

    raw_text   = ocr_result["text"]
    ocr_status = ocr_result["status"]
    ocr_conf   = ocr_result["confidence"]
    ocr_msg    = ocr_result["message"]
    best_raw   = ocr_result.get("best_raw", [])

    logger.info("[Pipeline] OCR status=%s conf=%.2f text_len=%d text='%s'",
                ocr_status, ocr_conf, len(raw_text), raw_text[:80])

    # ── Step 4: Title extraction — reuses cached bbox results, zero extra OCR
    potential_title = extract_title_from_results(best_raw, img_w, img_h)

    if not potential_title and raw_text:
        # Last resort: first 5–7 words of raw OCR text (likely the title area)
        words = raw_text.split()
        potential_title = " ".join(words[:7])

    logger.info("[Pipeline] Potential title: '%s'", potential_title)

    # ── Step 5: Author NLP ────────────────────────────────────────────────────
    extracted_author = extract_author_from_text(raw_text, exclude_title=potential_title)
    logger.info("[Pipeline] Extracted author: '%s'", extracted_author)

    # ── Step 6: Language detection + optional translation ─────────────────────
    detected_lang    = detect_language(raw_text)
    english_text     = raw_text
    translated_title = potential_title

    if detected_lang != "English" and raw_text:
        english_text     = translate_text(raw_text, target_lang="en")
        if potential_title:
            translated_title = translate_text(potential_title, target_lang="en")

    # ── Step 7: NLP on English text ───────────────────────────────────────────
    price          = identify_price(english_text)
    local_category = categorize_book(english_text)
    domain         = identify_domain(local_category)

    # ── Step 8: Color palette ─────────────────────────────────────────────────
    colors = recognize_cover_colors(pil_image)
    color_summary = (
        ", ".join(f"{c['name']} ({c['hex']})" for c in colors)
        if colors else "Unknown"
    )

    # ── Step 9: Cover pattern ─────────────────────────────────────────────────
    pattern = detect_cover_pattern(pil_image)

    # ── Step 10: Google Books API ─────────────────────────────────────────────
    # Always try Google Books: with ISBN (exact), or any partial words we found
    api_data = {}
    if isbn:
        api_data = fetch_google_books_data(isbn, is_isbn=True)
    elif translated_title:
        # Send whatever title we have — even partial words improve results
        api_data = fetch_google_books_data(translated_title, is_isbn=False)
    elif raw_text:
        # No title extracted but we have raw words — try with first 5 words
        query_words = " ".join(raw_text.split()[:5])
        if query_words:
            api_data = fetch_google_books_data(query_words, is_isbn=False)

    # ── Step 11: Smart merge ───────────────────────────────────────────────────
    if isbn:
        # ISBN lookup is authoritative
        final_title  = api_data.get("title") or translated_title or ""
        final_author = api_data.get("author") or extracted_author or "Unknown Author"
        final_category = api_data.get("category") or local_category
    else:
        # Image scan: Prefer OCR data as requested by the user
        gb_title  = api_data.get("title", "")
        gb_author = api_data.get("author", "")

        # Always take OCR title as primary if present
        final_title = translated_title or gb_title or ""
        
        # Always take OCR author as primary if present
        final_author = extracted_author or gb_author or "Unknown Author"

        # Use Google Books only for enrichment (category)
        final_category = api_data.get("category") or local_category

    final_domain = (
        identify_domain(categorize_book(final_category))
        if final_category != local_category else domain
    )

    return {
        "title":            final_title,
        "author":           final_author,
        "price":            price,
        "category":         final_category,
        "domain":           final_domain,
        "raw_text":         raw_text,
        "detected_language": detected_lang,
        "color_palette":    color_summary,
        "cover_pattern":    pattern,
        # ── New fields for UI feedback ──────────────────────────────────────
        "ocr_status":       ocr_status,
        "ocr_confidence":   round(ocr_conf * 100),   # 0–100 int for template
        "ocr_message":      ocr_msg,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 13: SMART FALLBACK FLOW
# ═══════════════════════════════════════════════════════════════════════════════

def fallback_to_ocr(image_input):
    """
    OCR Fallback: Extracts title and author from book cover image using EasyOCR.
    Returns structured data similar to API response.
    """
    # Reuse existing pipeline logic but set status accordingly
    result = process_book_image_pipeline(image_input)
    if result.get("ocr_status") == OCR_STATUS_NO_TEXT:
        return {}
    
    return {
        "title":    result.get("title", ""),
        "author":   result.get("author", "Unknown Author"),
        "category": result.get("category", "General"),
        "price":    result.get("price", ""),
        "source":   "OCR Fallback",
        "ocr_status": result.get("ocr_status")
    }


def detect_barcode_in_image(image_input):
    """
    Server-side barcode detection using OpenCV BarcodeDetector.
    Reads barcodes (EAN-13/UPC) directly from the uploaded image.
    """
    if not image_input:
        return None
    
    try:
        # Load image into OpenCV format
        pil_img, _ = _load_image(image_input)
        img_np = np.array(pil_img)
        # Convert RGB to BGR for OpenCV
        if len(img_np.shape) == 3:
            img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        else:
            img_cv = img_np
            
        # Initialize OpenCV Barcode Detector
        detector = cv2.barcode.BarcodeDetector()
        
        # Detect and decode
        ok, decoded_info, decoded_type, corners = detector.detectAndDecode(img_cv)
        
        if ok and decoded_info:
            # Return the first detected valid barcode
            for code in decoded_info:
                if code.strip():
                    logger.info("[Barcode] Server-side detected barcode: %s (%s)", code, decoded_type)
                    return code.strip()
    except Exception as e:
        logger.warning("[Barcode] Server-side detection failed: %s", e)
    return None


@lru_cache(maxsize=128)
def get_book_data(isbn_input, image_input=None):
    """
    Main Orchestrator: Smart Fallback Flow.
    Barcode Scan (ISBN) → Google Books → Open Library → OCR → Manual Input
    """
    final_data = {
        "title": "",
        "author": "",
        "category": "General",
        "price": "",
        "source": "None",
        "message": "Please enter details manually"
    }

    # 1. ISBN VALIDATION & AUTO-DETECTION
    valid_isbn = validate_isbn(isbn_input)
    
    # If no ISBN provided, try to find one in the image (Server-side Barcode Detection)
    if not valid_isbn and image_input:
        logger.info("[FallbackFlow] No ISBN provided. Attempting server-side barcode detection...")
        detected_isbn = detect_barcode_in_image(image_input)
        valid_isbn = validate_isbn(detected_isbn)
        if valid_isbn:
             logger.info("[FallbackFlow] Successfully detected ISBN from image: %s", valid_isbn)

    if valid_isbn:
        # 2. PRIMARY API (Google Books)
        logger.info("[FallbackFlow] Trying Google Books for ISBN: %s", valid_isbn)
        api_data = fetch_google_books_by_isbn(valid_isbn)
        if api_data.get("title"):
            final_data.update(api_data)
            final_data["message"] = "Book found via Google Books API"
            final_data["ocr_status"] = OCR_STATUS_OK
            final_data["ocr_confidence"] = 100
            return final_data

        # 3. SECONDARY API (Open Library)
        logger.info("[FallbackFlow] Google Books failed. Trying Open Library for ISBN: %s", valid_isbn)
        api_data = fetch_open_library_by_isbn(valid_isbn)
        if api_data.get("title"):
            final_data.update(api_data)
            final_data["message"] = "Book found via Open Library API"
            final_data["ocr_status"] = OCR_STATUS_OK
            final_data["ocr_confidence"] = 100
            return final_data

    # 4. OCR FALLBACK
    if image_input:
        logger.info("[FallbackFlow] APIs failed or no ISBN. Trying OCR fallback...")
        ocr_data = fallback_to_ocr(image_input)
        if ocr_data.get("title"):
            final_data.update(ocr_data)
            final_data["message"] = "Book not found via barcode, identified via OCR"
            return final_data

    # 5. FINAL FALLBACK (EMPTY DATA)
    logger.warning("[FallbackFlow] All automated methods failed.")
    return final_data
