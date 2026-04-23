"""
AI Book Scanner — views.py
===========================
Handles:
  • Auth (register, login, logout)
  • Book list
  • Upload page
  • OCR processing with full error handling and status feedback
  • Edit & save book form
"""

import os
import io
import base64
import logging

from PIL import Image
from django.shortcuts import render, redirect
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.core.files.base import ContentFile
from django.conf import settings

from .models import Book
from .utils import (
    process_book_image_pipeline,
    fetch_google_books_data,
    get_book_data,
    OCR_STATUS_OK,
    OCR_STATUS_LOW_CONFIDENCE,
    OCR_STATUS_TESSERACT_FB,
    OCR_STATUS_NO_TEXT,
)

logger = logging.getLogger(__name__)


# ─── User-friendly OCR status messages ───────────────────────────────────────
# Maps OCR status → (icon, css_class, short_title, detail_message, tips)
_OCR_UI_MAP = {
    OCR_STATUS_OK: {
        "icon":    "fa-circle-check",
        "level":   "success",   # green
        "title":   "Text Extracted Successfully",
        "detail":  "OCR completed with high confidence. Please verify the details below.",
        "tips":    [],
    },
    OCR_STATUS_LOW_CONFIDENCE: {
        "icon":    "fa-triangle-exclamation",
        "level":   "warning",   # amber
        "title":   "Low Image Quality Detected",
        "detail":  (
            "OCR completed but with low confidence — the extracted text may have errors. "
            "Please review and correct the fields below."
        ),
        "tips": [
            "Ensure good lighting (avoid shadows or glare)",
            "Hold the camera steady — avoid motion blur",
            "Capture the full book cover, not just part of it",
            "Ensure the cover is in focus before scanning",
        ],
    },
    OCR_STATUS_TESSERACT_FB: {
        "icon":    "fa-circle-info",
        "level":   "info",      # blue
        "title":   "Backup OCR Used (Tesseract)",
        "detail":  (
            "EasyOCR had insufficient confidence. A backup OCR engine (Tesseract) "
            "was used — results may differ slightly. Please verify carefully."
        ),
        "tips": [
            "Try retaking the photo with better lighting",
            "Make sure text is clearly visible and not obscured",
        ],
    },
    OCR_STATUS_NO_TEXT: {
        "icon":    "fa-image-slash",
        "level":   "danger",    # red
        "title":   "No Text Detected",
        "detail":  (
            "The system could not extract any text from this image. "
            "All fields have been left blank — please fill them in manually, "
            "or try scanning the barcode on the back cover."
        ),
        "tips": [
            "Ensure the book cover is well-lit (preferably natural light)",
            "Avoid direct flash — it creates glare over the title",
            "Hold the camera parallel to the book (avoid angles)",
            "Keep the camera focused — tap to focus before capturing",
            "Alternatively, flip the book and scan the barcode (ISBN)",
        ],
    },
}


def _build_ocr_ui_context(ocr_status, confidence_pct):
    """
    Build the OCR status context dict for template rendering.
    Falls back to warning style for any unknown status.
    """
    ui = _OCR_UI_MAP.get(ocr_status, _OCR_UI_MAP[OCR_STATUS_LOW_CONFIDENCE])
    return {
        "ocr_status":     ocr_status,
        "ocr_level":      ui["level"],
        "ocr_icon":       ui["icon"],
        "ocr_title":      ui["title"],
        "ocr_detail":     ui["detail"],
        "ocr_tips":       ui["tips"],
        "ocr_confidence": confidence_pct,
    }


# ─── Auth Views ───────────────────────────────────────────────────────────────

def index(request):
    if request.user.is_authenticated:
        return redirect('book_list')
    return redirect('login')


def register(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Registration successful.")
            return redirect('index')
        else:
            messages.error(request, "Unsuccessful registration. Invalid information.")
    else:
        form = UserCreationForm()
    return render(request, 'register.html', {'form': form})


def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get('username')
            password = form.cleaned_data.get('password')
            user = authenticate(username=username, password=password)
            if user is not None:
                login(request, user)
                messages.info(request, f"Welcome back, {username}!")
                return redirect('index')
            else:
                messages.error(request, "Invalid username or password.")
        else:
            messages.error(request, "Invalid username or password.")
    else:
        form = AuthenticationForm()
    return render(request, 'login.html', {'form': form})


def logout_view(request):
    logout(request)
    messages.info(request, "You have successfully logged out.")
    return redirect('login')


# ─── Book Views ───────────────────────────────────────────────────────────────

@login_required(login_url='login')
def book_list(request):
    books = Book.objects.filter(user=request.user)
    return render(request, 'list.html', {'books': books})


@login_required(login_url='login')
def delete_book(request, book_id):
    """
    POST /delete/<book_id>/
    Deletes the book if it belongs to the logged-in user.
    GET requests are rejected (prevents accidental/prefetch deletion).
    """
    if request.method != 'POST':
        return redirect('book_list')

    book = Book.objects.filter(id=book_id, user=request.user).first()
    if book:
        title = book.title or "Book"
        # Delete the cover image file from disk as well
        if book.image:
            try:
                book.image.delete(save=False)
            except Exception:
                pass
        book.delete()
        messages.success(request, f"🗑️ '{title}' has been deleted.")
    else:
        messages.error(request, "Book not found or you do not have permission to delete it.")

    return redirect('book_list')


@login_required(login_url='login')
def upload_book(request):
    return render(request, 'upload.html')


@login_required(login_url='login')
def process_image(request):
    """
    POST handler for book scanning.

    Accepts:
      - image_file  (multipart upload)
      - camera_data (base64 data URI from camera)
      - isbn        (barcode scan from Quagga.js)

    Flow:
      1. Decode image from whatever source is provided
      2. Run full OCR pipeline (multi-pass + fallback)
      3. Store results + OCR status in session
      4. Redirect to edit/save form
    """
    if request.method != 'POST':
        return redirect('upload_book')

    # ── Parse inputs ──────────────────────────────────────────────────────────
    isbn        = request.POST.get('isbn', '').strip() or None
    image_file  = request.FILES.get('image')
    camera_data = request.POST.get('camera_data', '').strip() or None

    # Clear any stale session data first so old results never bleed through
    request.session.pop('extracted_data', None)
    request.session.pop('temp_image', None)
    request.session.pop('ocr_ui', None)

    image_bytes = None

    # ── Decode image ──────────────────────────────────────────────────────────
    if camera_data:
        try:
            # Format: "data:image/jpeg;base64,<data>"
            _header, imgstr = camera_data.split(';base64,')
            image_bytes = base64.b64decode(imgstr)
            logger.info("[view] Camera image received: %d bytes", len(image_bytes))
        except Exception as e:
            logger.error("[view] Failed to decode camera_data: %s", e)
            messages.error(request, "Camera image could not be processed. Please try again.")
            return redirect('upload_book')

    elif image_file:
        image_bytes = image_file.read()
        logger.info("[view] Uploaded image received: %d bytes", len(image_bytes))

    # ── Run Smart Fallback Pipeline ───────────────────────────────────────────
    ocr_result = {}

    if image_bytes or isbn:
        try:
            # Main Entry Point for Fallback Flow
            ocr_result = get_book_data(isbn, image_bytes if image_bytes else None)
            
            logger.info(
                "[view] Fallback Flow complete — title='%s' via %s",
                ocr_result.get("title", "")[:60],
                ocr_result.get("source", "Unknown")
            )
            
            # If we have an image, we still want to run the full pipeline for 
            # color/pattern recognition and extended metadata unless it was an ISBN hit
            if image_bytes and ocr_result.get("source") != "Google Books" and ocr_result.get("source") != "Open Library":
                 # Enrich with existing pipeline results if needed
                 pipeline_res = process_book_image_pipeline(image_bytes, isbn=isbn)
                 # Merge results: prefer fallback_data for basic info, pipeline for everything else
                 pipeline_res.update({k: v for k, v in ocr_result.items() if v})
                 ocr_result = pipeline_res

        except Exception as e:
            import traceback
            logger.error("[view] Fallback pipeline crashed: %s\n%s", e, traceback.format_exc())
            ocr_result = {
                "title":            "",
                "author":           "",
                "price":            "",
                "category":         "",
                "domain":           "",
                "raw_text":         "",
                "detected_language": "",
                "color_palette":    "",
                "cover_pattern":    "",
                "ocr_status":       OCR_STATUS_NO_TEXT,
                "ocr_confidence":   0,
                "ocr_message":      "An unexpected error occurred. Please fill in details manually.",
            }
            messages.error(request, "Processing encountered an error. You can still fill in the details manually.")

        # Save image preview if available
        if image_bytes:
            try:
                os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
                temp_path = os.path.join(settings.MEDIA_ROOT, 'temp_cover.jpg')
                with open(temp_path, 'wb') as f:
                    f.write(image_bytes)
                request.session['temp_image'] = 'temp_cover.jpg'
            except Exception as e:
                logger.warning("[view] Could not save temp cover image: %s", e)

    else:
        # Nothing provided at all
        messages.warning(request, "Please upload an image or scan a barcode.")
        return redirect('upload_book')

    # ── Build OCR UI context and store in session ─────────────────────────────
    ocr_ui = _build_ocr_ui_context(
        ocr_result.get("ocr_status", OCR_STATUS_NO_TEXT),
        ocr_result.get("ocr_confidence", 0),
    )
    request.session['extracted_data'] = ocr_result
    request.session['ocr_ui']         = ocr_ui

    return redirect('edit_save_book')


@login_required(login_url='login')
def edit_save_book(request):
    """
    GET  → Shows the extracted data for user verification / editing
    POST → Saves the (possibly edited) book to the database
    """
    extracted_data = request.session.get('extracted_data', {})
    ocr_ui         = request.session.get('ocr_ui', {})

    if request.method == 'POST':
        book = Book.objects.create(
            user     = request.user,
            title    = request.POST.get('title', '').strip(),
            author   = request.POST.get('author', '').strip(),
            price    = request.POST.get('price', '').strip(),
            category = request.POST.get('category', '').strip(),
            domain   = request.POST.get('domain', '').strip(),
        )

        # Link the temp cover image to the book record
        temp_image = request.session.get('temp_image')
        if temp_image:
            temp_path = os.path.join(settings.MEDIA_ROOT, temp_image)
            if os.path.exists(temp_path):
                with open(temp_path, 'rb') as f:
                    book.image.save(f"cover_{book.id}.jpg", ContentFile(f.read()), save=True)
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            request.session.pop('temp_image', None)

        request.session.pop('extracted_data', None)
        request.session.pop('ocr_ui', None)

        messages.success(request, f"✅ '{book.title or 'Book'}' saved successfully!")
        return redirect('book_list')

    # GET — render verification form
    context = {
        'data':   extracted_data,
        'ocr_ui': ocr_ui,
    }
    return render(request, 'result.html', context)
    

@login_required(login_url='login')
def edit_book(request, book_id):
    """
    GET  → Shows the edit form for an existing book
    POST → Updates the existing book in the database
    """
    book = Book.objects.filter(id=book_id, user=request.user).first()
    if not book:
        messages.error(request, "Book not found or you do not have permission to edit it.")
        return redirect('book_list')

    if request.method == 'POST':
        book.title    = request.POST.get('title', '').strip()
        book.author   = request.POST.get('author', '').strip()
        book.price    = request.POST.get('price', '').strip()
        book.category = request.POST.get('category', '').strip()
        book.domain   = request.POST.get('domain', '').strip()
        book.save()

        messages.success(request, f"✅ '{book.title or 'Book'}' updated successfully!")
        return redirect('book_list')

    # GET — render the edit form
    # We'll pass a 'book' instance so the template can distinguish between Creating and Editing
    context = {
        'book': book,
        # Re-map book fields to 'data' structure so we can reuse parts of result.html logic
        'data': {
            'title':    book.title,
            'author':   book.author,
            'price':    book.price,
            'category': book.category,
            'domain':   book.domain,
            'source':   "Database", # Since it's an existing book
        },
        'is_edit': True,
    }
    return render(request, 'edit_book.html', context)
