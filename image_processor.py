import os
import json
import time
import tracemalloc
import cv2
import numpy as np

_HAAR_FACE_CASCADE = None


def _get_face_cascade():
    """Lazily load and cache the Haar frontal face cascade classifier."""
    global _HAAR_FACE_CASCADE
    if _HAAR_FACE_CASCADE is None:
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        clf = cv2.CascadeClassifier(cascade_path)
        _HAAR_FACE_CASCADE = clf if not clf.empty() else False
    return _HAAR_FACE_CASCADE if _HAAR_FACE_CASCADE is not False else None


def _current_memory_mb():
    """Return current process memory in MB using psutil if available, else tracemalloc."""
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return float(proc.memory_info().rss / (1024 * 1024))
    except Exception:
        _, peak = tracemalloc.get_traced_memory()
        return float(peak / (1024 * 1024))


def load_image_file(path):
    """
    Safely load an image file and measure load time and memory footprint.
    Returns a dict:
      {
        "ok": bool,
        "image": np.ndarray | None,
        "error": str,
        "elapsed_ms": float,
        "memory_mb": float,
        "peak_delta_mb": float
      }
    """
    start_t = time.perf_counter()
    started_tracing = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracing = True
    tracemalloc.reset_peak()
    mem_before = _current_memory_mb()

    try:
        if not path or not os.path.isfile(path):
            return {
                "ok": False, "image": None, "error": "File does not exist.",
                "elapsed_ms": (time.perf_counter() - start_t) * 1000.0,
                "memory_mb": mem_before, "peak_delta_mb": 0.0
            }

        if path.lower().endswith(".png"):
            with open(path, "rb") as f:
                header = f.read(8)
            if header != b"\x89PNG\r\n\x1a\n":
                return {
                    "ok": False, "image": None,
                    "error": "File is not a valid PNG image.",
                    "elapsed_ms": (time.perf_counter() - start_t) * 1000.0,
                    "memory_mb": _current_memory_mb(), "peak_delta_mb": 0.0
                }

        if path.lower().endswith((".jpg", ".jpeg")) and hasattr(cv2, "IMREAD_IGNORE_ORIENTATION"):
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None and hasattr(cv2, "IMREAD_REDUCED_COLOR_2"):
                image = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
        else:
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
            return {
                "ok": False, "image": None,
                "error": "Failed to decode image or file is corrupted.",
                "elapsed_ms": (time.perf_counter() - start_t) * 1000.0,
                "memory_mb": _current_memory_mb(), "peak_delta_mb": 0.0
            }

        _, peak_bytes = tracemalloc.get_traced_memory()
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        mem_after = _current_memory_mb()
        peak_delta_mb = float(peak_bytes / (1024 * 1024))

        return {
            "ok": True,
            "image": image,
            "error": "",
            "elapsed_ms": elapsed_ms,
            "memory_mb": mem_after,
            "peak_delta_mb": peak_delta_mb
        }
    except Exception as exc:
        return {
            "ok": False,
            "image": None,
            "error": str(exc),
            "elapsed_ms": (time.perf_counter() - start_t) * 1000.0,
            "memory_mb": _current_memory_mb(),
            "peak_delta_mb": 0.0
        }
    finally:
        if started_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()


def load_project_archive(path):
    """
    Safely load a .pixelproj or .drdoproject archive.
    Returns (ok: bool, data_dict_or_none: dict | None, error_msg: str).
    """
    if not path or not os.path.isfile(path):
        return False, None, "Could not load the project: file not found."
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if "current_image" not in keys:
                return False, None, "Could not load the project: archive is missing 'current_image'."
            current_img = np.array(archive["current_image"], copy=True)
            if current_img.size == 0 or current_img.ndim < 2:
                return False, None, "Could not load the project: 'current_image' is empty or invalid."
            if "original_image" in keys:
                orig_img = np.array(archive["original_image"], copy=True)
                if orig_img.size == 0 or orig_img.ndim < 2:
                    orig_img = current_img.copy()
            else:
                orig_img = current_img.copy()
            return True, {"current_image": current_img, "original_image": orig_img}, ""
    except Exception as exc:
        return False, None, f"Could not load the project: {exc}"


def normalize_crop_rect(image, x, y, width, height, min_size=2):
    """
    Clamp a crop rectangle to image bounds and reject rectangles narrower/shorter than min_size.
    Returns (is_valid: bool, clamped_tuple_or_none, reason: str).
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False, None, "No image loaded."
    h_img, w_img = image.shape[:2]
    if w_img < min_size or h_img < min_size:
        return False, None, "Image is too small to crop."

    if width < min_size or height < min_size:
        return False, None, f"Crop rectangle is too small (minimum {min_size}px width and height)."

    x1 = max(0, min(int(round(x)), w_img - 1))
    y1 = max(0, min(int(round(y)), h_img - 1))
    x2 = max(0, min(int(round(x + width)), w_img))
    y2 = max(0, min(int(round(y + height)), h_img))

    clamped_w = x2 - x1
    clamped_h = y2 - y1
    if clamped_w < min_size or clamped_h < min_size:
        return False, None, f"Crop rectangle is too small (minimum {min_size}px width and height)."

    return True, (x1, y1, clamped_w, clamped_h), ""


def flatten_bgra_over_white(image):
    """
    Flatten a 4-channel BGRA image over a solid white (255, 255, 255) background.
    Returns a 3-channel uint8 BGR image, or None if image is None.
    """
    if image is None:
        return None
    if not isinstance(image, np.ndarray) or image.size == 0:
        return image
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        white_bg = np.full_like(bgr, 255.0, dtype=np.float32)
        composited = bgr * alpha + white_bg * (1.0 - alpha)
        return np.clip(np.rint(composited), 0, 255).astype(np.uint8)
    return image[:, :, :3].copy()


def has_alpha_foreground(image):
    """Return True if image is a 4-channel BGRA image with a non-trivial alpha channel."""
    if image is None or not isinstance(image, np.ndarray):
        return False
    if image.ndim != 3 or image.shape[2] != 4:
        return False
    alpha = image[:, :, 3]
    return bool(np.any(alpha < 255))


def remove_background(image, rect=None, iter_count=5, require_rect=True):
    """Remove background using GrabCut inside a user-drawn (x, y, w, h) rect."""
    if image is None:
        return None
    if require_rect and rect is None:
        return None

    bgr = image[:, :, :3].copy() if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    )
    h, w = bgr.shape[:2]
    if h < 4 or w < 4:
        return image.copy()

    if rect is not None:
        rx, ry, rw, rh = [int(v) for v in rect]
        rx = max(0, min(rx, w - 2))
        ry = max(0, min(ry, h - 2))
        rw = max(2, min(rw, w - rx))
        rh = max(2, min(rh, h - ry))
        grab_rect = (rx, ry, rw, rh)
    else:
        margin_x = max(1, int(w * 0.08))
        margin_y = max(1, int(h * 0.08))
        grab_rect = (margin_x, margin_y, max(1, w - 2 * margin_x), max(1, h - 2 * margin_y))

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(bgr, mask, grab_rect, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0)

    return np.dstack((bgr, fg_mask))


def replace_background_with_color(image, bgr_color=(255, 255, 255), require_alpha=True):
    """Composite the subject over a solid BGR color when an alpha foreground exists."""
    if image is None:
        return None
    if require_alpha and not has_alpha_foreground(image):
        return None

    if image.ndim == 3 and image.shape[2] == 4:
        bgra = image
    else:
        bgra = remove_background(image, require_rect=False)

    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return image.copy()

    bgr = bgra[:, :, :3].astype(np.float32)
    alpha = (bgra[:, :, 3:4].astype(np.float32)) / 255.0
    solid_bg = np.full_like(bgr, fill_value=np.array(bgr_color[:3], dtype=np.float32))
    composited = np.clip(bgr * alpha + solid_bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    return composited


def custom_convolution_filter(image, kernel_matrix):
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else image
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    kernel = np.array(kernel_matrix, dtype=np.float32)
    res = cv2.filter2D(bgr, -1, kernel)
    return np.dstack((res, alpha)) if alpha is not None else res


def non_local_means_denoise(image):
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    h, w = bgr.shape[:2]
    if min(h, w) < 21:
        res = cv2.GaussianBlur(bgr, (3, 3), 0)
    else:
        res = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
    return np.dstack((res, alpha)) if alpha is not None else res


def adjust_image(image, brightness=0, contrast=1.0, saturation=1.0, hue=0):
    result = image.copy()
    bgr = result[:, :, :3] if result.ndim == 3 and result.shape[2] == 4 else (
        cv2.cvtColor(result, cv2.COLOR_GRAY2BGR) if result.ndim == 2 else result
    )
    alpha = result[:, :, 3] if result.ndim == 3 and result.shape[2] == 4 else None

    bgr = cv2.convertScaleAbs(bgr, alpha=contrast, beta=brightness)

    if saturation != 1.0 or hue != 0:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        hsv[:, :, 0] = np.mod(hsv[:, :, 0] + hue, 180.0)
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return np.dstack((bgr, alpha)) if alpha is not None else bgr


def color_channel_adjustment(image, r_gain=1.0, g_gain=1.0, b_gain=1.0):
    bgr = image[:, :, :3].astype(np.float32) if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).astype(np.float32) if image.ndim == 2 else image.astype(np.float32)
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None

    bgr[:, :, 0] = np.clip(bgr[:, :, 0] * b_gain, 0, 255)
    bgr[:, :, 1] = np.clip(bgr[:, :, 1] * g_gain, 0, 255)
    bgr[:, :, 2] = np.clip(bgr[:, :, 2] * r_gain, 0, 255)

    res = bgr.astype(np.uint8)
    return np.dstack((res, alpha)) if alpha is not None else res


def gamma_correction(image, gamma=1.3):
    gamma = max(0.1, float(gamma))
    table = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ]).astype(np.uint8)
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else image
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    res = cv2.LUT(bgr, table)
    return np.dstack((res, alpha)) if alpha is not None else res


def clahe_enhancement(image, clip_limit=2.0, tile_grid=(8, 8)):
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l = clahe.apply(l)
    enhanced = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return np.dstack((enhanced, alpha)) if alpha is not None else enhanced


def auto_white_balance(image):
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    result = bgr.astype(np.float32)
    avg_b = max(float(np.mean(result[:, :, 0])), 1e-6)
    avg_g = max(float(np.mean(result[:, :, 1])), 1e-6)
    avg_r = max(float(np.mean(result[:, :, 2])), 1e-6)
    max_avg = max(avg_b, avg_g, avg_r)
    result[:, :, 0] = np.clip(result[:, :, 0] * (max_avg / avg_b), 0, 255)
    result[:, :, 1] = np.clip(result[:, :, 1] * (max_avg / avg_g), 0, 255)
    result[:, :, 2] = np.clip(result[:, :, 2] * (max_avg / avg_r), 0, 255)
    res = result.astype(np.uint8)
    return np.dstack((res, alpha)) if alpha is not None else res


def shadow_highlight_adjustment(image, shadows=1.2, highlights=0.9):
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    l = np.where(l < 128, l * shadows, l * (2.0 - highlights))
    l = np.clip(l, 0, 255)
    merged = cv2.merge((l, a, b)).astype(np.uint8)
    res = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return np.dstack((res, alpha)) if alpha is not None else res


def rotate_custom(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    border_val = (255, 255, 255, 255) if (image.ndim == 3 and image.shape[2] == 4) else (255, 255, 255)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)


def flip_image(image, direction):
    return cv2.flip(image, direction)


def resize_custom(image, width, height, keep_aspect=True):
    h, w = image.shape[:2]
    if keep_aspect:
        scale = min(width / max(w, 1), height / max(h, 1))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    else:
        nw, nh = max(1, width), max(1, height)
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)


def add_canvas_margins(image, top=30, bottom=30, left=30, right=30, color=(255, 255, 255)):
    if image.ndim == 3 and image.shape[2] == 4:
        bgr = cv2.copyMakeBorder(image[:, :, :3], top, bottom, left, right, cv2.BORDER_CONSTANT, value=color[:3])
        alpha = cv2.copyMakeBorder(image[:, :, 3], top, bottom, left, right, cv2.BORDER_CONSTANT, value=255)
        return np.dstack((bgr, alpha))
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def crop_image(image, x, y, width, height):
    ok, clamped, _ = normalize_crop_rect(image, x, y, width, height, min_size=2)
    if not ok or clamped is None:
        return None
    cx, cy, cw, ch = clamped
    return image[cy:cy + ch, cx:cx + cw].copy()


# =====================================================================
# EXPANDED FEATURES: PERSPECTIVE, DOCUMENT SCAN, INPAINTING, FFT,
# WATERMARKING, AUTO-ENHANCEMENT, PRESETS, PIPELINE & BATCH PROCESSING
# =====================================================================

def _order_quad_points(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_perspective_transform(image, points):
    """
    Apply a 4-point perspective warp to straighten documents or skewed planes.
    `points`: sequence of 4 (x, y) coordinates in image space.
    """
    if image is None or len(points) != 4:
        return None
    pts = np.array(points, dtype=np.float32)
    rect = _order_quad_points(pts)
    tl, tr, br, bl = rect

    width_a = np.hypot(br[0] - bl[0], br[1] - bl[1])
    width_b = np.hypot(tr[0] - tl[0], tr[1] - tl[1])
    max_width = max(2, int(round(max(width_a, width_b))))

    height_a = np.hypot(tr[0] - br[0], tr[1] - br[1])
    height_b = np.hypot(tl[0] - bl[0], tl[1] - bl[1])
    max_height = max(2, int(round(max(height_a, height_b))))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height), flags=cv2.INTER_LINEAR)


def enhance_document_scan(image):
    """
    Document scanner enhancement: illumination normalization, adaptive thresholding,
    and morphological cleanup to produce crisp black-on-white scanned pages.
    """
    if image is None:
        return None
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Estimate background illumination via morphological closing + blur
    h, w = gray.shape[:2]
    k_bg = max(15, (min(h, w) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    normalized = cv2.divide(gray, np.maximum(bg, 1), scale=255)

    block = 21 if min(h, w) >= 21 else max(3, min(h, w) | 1)
    scanned = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10
    )
    res = cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR)
    return np.dstack((res, alpha)) if alpha is not None else res


def auto_enhance_image(image):
    """
    Automatic image enhancement based on luminance & color statistics:
    applies gray-world white balance, adaptive gamma if under/over-exposed,
    CLAHE local contrast boost, and subtle unsharp masking.
    """
    if image is None:
        return None
    step1 = auto_white_balance(image)
    bgr = step1[:, :, :3] if step1.ndim == 3 and step1.shape[2] == 4 else step1
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))

    if mean_lum < 105.0:
        step2 = gamma_correction(step1, gamma=1.35)
    elif mean_lum > 165.0:
        step2 = gamma_correction(step1, gamma=0.78)
    else:
        step2 = step1

    step3 = clahe_enhancement(step2, clip_limit=1.8, tile_grid=(8, 8))
    return process_image(step3, "Unsharp Masking")


def inpaint_with_mask(image, mask, method="telea", radius=4):
    """
    Reconstruct masked regions using cv2.inpaint (TELEA or Navier-Stokes).
    """
    if image is None or mask is None:
        return None
    bgr = image[:, :, :3].copy() if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None

    if mask.shape[:2] != bgr.shape[:2]:
        mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    bin_mask = (mask > 0).astype(np.uint8) * 255
    if not np.any(bin_mask):
        return None

    flag = cv2.INPAINT_NS if str(method).lower() == "ns" else cv2.INPAINT_TELEA
    restored = cv2.inpaint(bgr, bin_mask, max(1, int(radius)), flag)
    return np.dstack((restored, alpha)) if alpha is not None else restored


def fft_frequency_filter(image, mode="lowpass", cutoff=35):
    """
    2D Fast Fourier Transform (FFT) Gaussian Low-Pass or High-Pass frequency filter.
    """
    if image is None:
        return None
    bgr = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    h, w = bgr.shape[:2]
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
    sigma = max(2.0, float(cutoff))
    gaussian_mask = np.exp(-dist_sq / (2.0 * (sigma ** 2))).astype(np.float32)

    is_highpass = str(mode).lower().startswith("high")
    filt_mask = (1.0 - gaussian_mask) if is_highpass else gaussian_mask

    out_channels = []
    for ch_idx in range(3):
        ch = bgr[:, :, ch_idx].astype(np.float32)
        fshift = np.fft.fftshift(np.fft.fft2(ch))
        filtered_shift = fshift * filt_mask
        spatial = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered_shift)))
        if is_highpass:
            spatial = cv2.normalize(spatial, None, 0, 255, cv2.NORM_MINMAX)
        else:
            spatial = np.clip(spatial, 0, 255)
        out_channels.append(spatial.astype(np.uint8))

    res = cv2.merge(out_channels)
    return np.dstack((res, alpha)) if alpha is not None else res


def apply_watermark(image, text="PIXEL CRAFT STUDIO", opacity=0.45, position="bottom-right"):
    """
    Render a semi-transparent visible watermark onto an image.
    """
    if image is None or not text:
        return image
    bgr = image[:, :, :3].copy() if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    h, w = bgr.shape[:2]

    overlay = bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(w, h) / 650.0)
    thickness = max(1, int(round(font_scale * 2)))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = max(12, int(round(min(w, h) * 0.025)))

    pos = str(position).lower()
    if pos == "top-left":
        org = (pad, pad + th)
    elif pos == "top-right":
        org = (max(pad, w - tw - pad), pad + th)
    elif pos == "center":
        org = (max(pad, (w - tw) // 2), max(th + pad, (h + th) // 2))
    elif pos == "bottom-left":
        org = (pad, max(th + pad, h - pad))
    else:  # bottom-right
        org = (max(pad, w - tw - pad), max(th + pad, h - pad))

    # Draw subtle dark backdrop pill + white text
    x1 = max(0, org[0] - 8)
    y1 = max(0, org[1] - th - 6)
    x2 = min(w, org[0] + tw + 8)
    y2 = min(h, org[1] + baseline + 4)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 23, 42), -1)
    cv2.putText(overlay, text, org, font, font_scale, (248, 250, 252), thickness, cv2.LINE_AA)

    alpha_blend = max(0.05, min(1.0, float(opacity)))
    blended = cv2.addWeighted(overlay, alpha_blend, bgr, 1.0 - alpha_blend, 0)
    return np.dstack((blended, alpha)) if alpha is not None else blended


PRESET_PIPELINES = {
    "Auto Studio Enhance": [
        {"type": "op", "name": "Auto Image Enhancement"}
    ],
    "Vivid HDR Pop": [
        {"type": "op", "name": "CLAHE"},
        {"type": "tone", "brightness": 6, "contrast": 1.12, "saturation": 1.28, "hue": 0},
        {"type": "op", "name": "Unsharp Masking"}
    ],
    "Clean Document Scan": [
        {"type": "op", "name": "Document Scan Enhancement"}
    ],
    "Denoise & Crisp Detail": [
        {"type": "op", "name": "Bilateral Filtering"},
        {"type": "op", "name": "Sharpening"}
    ],
    "Warm Golden Portrait": [
        {"type": "op", "name": "Bilateral Filtering"},
        {"type": "rgb", "r_gain": 1.10, "g_gain": 1.03, "b_gain": 0.90},
        {"type": "tone", "brightness": 8, "contrast": 1.05, "saturation": 1.12, "hue": 0}
    ],
    "Noir High-Contrast B&W": [
        {"type": "op", "name": "Grayscale"},
        {"type": "op", "name": "CLAHE"},
        {"type": "tone", "brightness": -5, "contrast": 1.32, "saturation": 1.0, "hue": 0}
    ],
}


def execute_pipeline_step(image, step):
    """Execute a single serialized pipeline step dict on `image`."""
    if image is None or not isinstance(step, dict):
        return image
    stype = step.get("type", "op")
    if stype == "op":
        return process_image(image, step.get("name", ""), parameter=int(step.get("parameter", 5)))
    elif stype == "tone":
        return adjust_image(
            image,
            brightness=float(step.get("brightness", 0)),
            contrast=float(step.get("contrast", 1.0)),
            saturation=float(step.get("saturation", 1.0)),
            hue=float(step.get("hue", 0)),
        )
    elif stype == "rgb":
        return color_channel_adjustment(
            image,
            r_gain=float(step.get("r_gain", 1.0)),
            g_gain=float(step.get("g_gain", 1.0)),
            b_gain=float(step.get("b_gain", 1.0)),
        )
    elif stype == "watermark":
        return apply_watermark(
            image,
            text=str(step.get("text", "PIXEL CRAFT STUDIO")),
            opacity=float(step.get("opacity", 0.45)),
            position=str(step.get("position", "bottom-right")),
        )
    return image.copy()


def run_pipeline(image, steps):
    """Sequentially execute a list of pipeline step dicts on `image`."""
    if image is None:
        return None
    current = image.copy()
    for step in steps:
        res = execute_pipeline_step(current, step)
        if res is not None:
            current = res
    return current


def save_processing_profile(path, steps, profile_name="Custom Profile"):
    """Save a reusable processing pipeline profile to JSON."""
    payload = {
        "application": "Pixel Craft Studio",
        "version": "2.0",
        "profile_name": profile_name,
        "steps": list(steps),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_processing_profile(path):
    """Load a processing pipeline profile from JSON. Returns (ok, steps_or_none, error_msg)."""
    if not path or not os.path.isfile(path):
        return False, None, "Profile file not found."
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            return False, None, "Invalid profile format: missing 'steps' list."
        return True, data["steps"], ""
    except Exception as exc:
        return False, None, f"Could not load profile: {exc}"


def batch_process_images(input_paths, output_dir, steps, output_ext=".png", jpeg_quality=92, progress_cb=None):
    """
    Batch-process multiple image files through `steps` and save to `output_dir`.
    Returns summary dict: {"total": int, "succeeded": int, "failed": int, "records": list[dict]}.
    """
    os.makedirs(output_dir, exist_ok=True)
    ext = output_ext.lower() if output_ext.startswith(".") else f".{output_ext.lower()}"
    records = []
    succeeded = 0
    failed = 0
    total = len(input_paths)

    for idx, src_path in enumerate(input_paths):
        t0 = time.perf_counter()
        base_name = os.path.splitext(os.path.basename(src_path))[0]
        dst_path = os.path.join(output_dir, f"{base_name}_processed{ext}")

        loaded = load_image_file(src_path)
        if not loaded["ok"] or loaded["image"] is None:
            failed += 1
            records.append({
                "file": os.path.basename(src_path),
                "ok": False,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "error": loaded["error"] or "Load failed"
            })
        else:
            try:
                processed = run_pipeline(loaded["image"], steps)
                if ext in (".jpg", ".jpeg") and processed.ndim == 3 and processed.shape[2] == 4:
                    processed = flatten_bgra_over_white(processed)
                params = []
                if ext in (".jpg", ".jpeg"):
                    params = [cv2.IMWRITE_JPEG_QUALITY, int(max(10, min(100, jpeg_quality)))]
                wrote = cv2.imwrite(dst_path, processed, params)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if wrote:
                    succeeded += 1
                    records.append({
                        "file": os.path.basename(src_path),
                        "ok": True,
                        "elapsed_ms": elapsed_ms,
                        "output": dst_path
                    })
                else:
                    failed += 1
                    records.append({
                        "file": os.path.basename(src_path),
                        "ok": False,
                        "elapsed_ms": elapsed_ms,
                        "error": "cv2.imwrite returned False"
                    })
            except Exception as exc:
                failed += 1
                records.append({
                    "file": os.path.basename(src_path),
                    "ok": False,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    "error": str(exc)
                })

        if progress_cb is not None:
            progress_cb(idx + 1, total, os.path.basename(src_path))

    return {
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "records": records
    }


def _compute_ssim(orig_f, enh_f, ksize):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(orig_f, (ksize, ksize), 1.5)
    mu2 = cv2.GaussianBlur(enh_f, (ksize, ksize), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(orig_f ** 2, (ksize, ksize), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(enh_f ** 2, (ksize, ksize), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(orig_f * enh_f, (ksize, ksize), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(np.mean(ssim_map))


def calculate_metrics(original, enhanced):
    """Calculate MSE, PSNR, and SSIM between original and enhanced images."""
    if original is None or enhanced is None:
        return 0.0, 0.0, 0.0
    if original.shape != enhanced.shape:
        enhanced = cv2.resize(enhanced, (original.shape[1], original.shape[0]))

    orig_gray = cv2.cvtColor(original[:, :, :3], cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
    enh_gray = cv2.cvtColor(enhanced[:, :, :3], cv2.COLOR_BGR2GRAY) if enhanced.ndim == 3 else enhanced

    orig_f = orig_gray.astype(np.float32)
    enh_f = enh_gray.astype(np.float32)

    mse = float(np.mean((orig_f - enh_f) ** 2))
    psnr = float('inf') if mse == 0 else float(cv2.PSNR(orig_gray, enh_gray))

    h, w = orig_gray.shape[:2]
    ksize = 11 if min(h, w) >= 11 else max(3, min(h, w) | 1)
    ssim = _compute_ssim(orig_f, enh_f, ksize)
    return mse, psnr, ssim


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def process_image(image, operation, parameter=5):
    original = image.copy()
    working = image[:, :, :3] if image.ndim == 3 and image.shape[2] == 4 else (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    )
    alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
    h, w = working.shape[:2]

    if operation == "Grayscale":
        gray = _to_gray(working)
        result = _to_bgr(gray)

    elif operation == "Gaussian Filtering":
        k = max(1, parameter if parameter % 2 == 1 else parameter + 1)
        result = cv2.GaussianBlur(working, (k, k), 0)

    elif operation == "Median Filtering":
        k = max(1, parameter if parameter % 2 == 1 else parameter + 1)
        result = cv2.medianBlur(working, k)

    elif operation == "Bilateral Filtering":
        result = cv2.bilateralFilter(working, 9, 75, 75)

    elif operation == "Non-Local Means Denoising":
        result = non_local_means_denoise(working)

    elif operation == "Sharpening":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        result = cv2.filter2D(working, -1, kernel)

    elif operation == "Unsharp Masking":
        blurred = cv2.GaussianBlur(working, (0, 0), 1.5)
        result = cv2.addWeighted(working, 1.5, blurred, -0.5, 0)

    elif operation == "Mean Filter":
        k = max(1, min(parameter, min(h, w)))
        result = cv2.blur(working, (k, k))

    elif operation == "Sobel":
        gray = _to_gray(working)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        mag = cv2.convertScaleAbs(cv2.magnitude(sx, sy))
        result = _to_bgr(mag)

    elif operation == "Prewitt":
        gray = _to_gray(working)
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        px = cv2.filter2D(gray, -1, kx)
        py = cv2.filter2D(gray, -1, ky)
        combined = cv2.addWeighted(px, 0.5, py, 0.5, 0)
        result = _to_bgr(combined)

    elif operation == "Laplacian":
        gray = _to_gray(working)
        lap = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))
        result = _to_bgr(lap)

    elif operation == "Canny":
        gray = _to_gray(working)
        canny = cv2.Canny(gray, 100, 200)
        result = _to_bgr(canny)

    elif operation == "Harris Corner Detection":
        result = working.copy()
        gray = np.float32(_to_gray(working))
        dst = cv2.cornerHarris(gray, 2, 3, 0.04)
        dst = cv2.dilate(dst, None)
        if dst.max() > 0:
            result[dst > 0.01 * dst.max()] = [0, 0, 255]

    elif operation == "Shi-Tomasi Corners":
        result = working.copy()
        gray = _to_gray(working)
        corners = cv2.goodFeaturesToTrack(gray, 50, 0.01, 5)
        if corners is not None:
            for c in corners:
                x, y = map(int, c.ravel())
                cv2.circle(result, (x, y), 3, (0, 255, 0), -1)

    elif operation == "ORB Feature Detection":
        result = working.copy()
        gray = _to_gray(working)
        orb = cv2.ORB_create()
        kp = orb.detect(gray, None)
        result = cv2.drawKeypoints(working, kp, None, color=(0, 255, 255), flags=0)

    elif operation == "Face Detection (Haar)":
        result = working.copy()
        face_cascade = _get_face_cascade()
        if face_cascade is not None:
            gray = _to_gray(result)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=7, minSize=(40, 40))
            for (x, y, fw, fh) in faces:
                cv2.rectangle(result, (x, y), (x + fw, y + fh), (0, 255, 0), 2)

    elif operation == "Binomial Filter":
        b_kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
        result = cv2.filter2D(working, -1, b_kernel)

    elif operation == "Difference of Gaussians (DoG)":
        gray = _to_gray(working)
        g1 = cv2.GaussianBlur(gray, (0, 0), 1.0)
        g2 = cv2.GaussianBlur(gray, (0, 0), 3.0)
        dog = cv2.normalize(cv2.absdiff(g1, g2), None, 0, 255, cv2.NORM_MINMAX)
        result = _to_bgr(dog)

    elif operation == "Laplacian of Gaussian (LoG)":
        gray = _to_gray(working)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        log = cv2.convertScaleAbs(cv2.Laplacian(blurred, cv2.CV_64F))
        result = _to_bgr(log)

    elif operation == "Low Pass Filter":
        k = 7 if min(h, w) >= 7 else 3
        result = cv2.GaussianBlur(working, (k, k), 0)

    elif operation == "High Pass Filter":
        blurred = cv2.GaussianBlur(working, (0, 0), 2.0)
        res_hp = cv2.subtract(working, blurred)
        result = cv2.add(res_hp, 128)

    elif operation == "FFT Low-Pass Filter":
        result = fft_frequency_filter(working, mode="lowpass", cutoff=35)

    elif operation == "FFT High-Pass Filter":
        result = fft_frequency_filter(working, mode="highpass", cutoff=25)

    elif operation == "Maximum Filter":
        gray = _to_gray(working)
        max_f = cv2.dilate(gray, np.ones((3, 3), np.uint8))
        result = _to_bgr(max_f)

    elif operation == "Minimum Filter":
        gray = _to_gray(working)
        min_f = cv2.erode(gray, np.ones((3, 3), np.uint8))
        result = _to_bgr(min_f)

    elif operation == "Gradient Magnitude":
        gray = _to_gray(working)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
        result = _to_bgr(mag)

    elif operation == "Roberts":
        gray = _to_gray(working).astype(np.float32)
        rx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        ry = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        res_x = cv2.filter2D(gray, -1, rx)
        res_y = cv2.filter2D(gray, -1, ry)
        roberts = cv2.convertScaleAbs(cv2.magnitude(res_x, res_y))
        result = _to_bgr(roberts)

    elif operation == "Kirsch":
        gray = _to_gray(working).astype(np.float32)
        masks = [
            np.array([[5, 5, 5], [-3, 0, -3], [-3, -3, -3]]),
            np.array([[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]]),
            np.array([[-3, -3, 5], [-3, 0, 5], [-3, -3, 5]]),
            np.array([[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]]),
            np.array([[-3, -3, -3], [-3, 0, -3], [5, 5, 5]]),
            np.array([[-3, -3, -3], [5, 0, -3], [5, 5, -3]]),
            np.array([[5, -3, -3], [5, 0, -3], [5, -3, -3]]),
            np.array([[5, 5, -3], [5, 0, -3], [-3, -3, -3]])
        ]
        res_k = np.zeros_like(gray)
        for m in masks:
            filtered = cv2.filter2D(gray, -1, m)
            res_k = np.maximum(res_k, np.abs(filtered))
        kirsch = cv2.convertScaleAbs(res_k)
        result = _to_bgr(kirsch)

    elif operation == "Wiener Deblurring":
        gray = _to_gray(working).astype(np.float32) / 255.0
        k = 5 if min(h, w) >= 5 else 3
        kernel = np.ones((k, k), np.float32) / float(k * k)
        blurred = cv2.filter2D(gray, -1, kernel)
        restored = np.clip(gray + (gray - blurred), 0, 1) * 255
        result = _to_bgr(restored.astype(np.uint8))

    elif operation == "Perona-Malik Diffusion":
        gray = _to_gray(working).astype(np.float32)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        c = 1.0 / (1.0 + (grad_x**2 + grad_y**2) / (30.0**2))
        diffused = gray + 0.25 * c * (cv2.Laplacian(gray, cv2.CV_32F))
        result = _to_bgr(np.clip(diffused, 0, 255).astype(np.uint8))

    elif operation == "Inpainting":
        result = working.copy()
        mask = np.zeros(result.shape[:2], dtype=np.uint8)
        radius = max(1, min(w, h) // 10)
        cv2.circle(mask, (w // 2, h // 2), radius, 255, -1)
        result = cv2.inpaint(result, mask, 3, cv2.INPAINT_TELEA)

    elif operation == "Document Scan Enhancement":
        result = enhance_document_scan(working)

    elif operation == "Auto Image Enhancement":
        result = auto_enhance_image(working)

    elif operation == "Super Resolution":
        return cv2.resize(original, (max(1, w * 2), max(1, h * 2)), interpolation=cv2.INTER_CUBIC)

    elif operation == "Histogram Equalization":
        gray = _to_gray(working)
        eq = cv2.equalizeHist(gray)
        result = _to_bgr(eq)

    elif operation == "CLAHE":
        result = clahe_enhancement(working)

    elif operation == "Gamma Correction":
        result = gamma_correction(working, 1.3)

    elif operation == "Auto White Balance":
        result = auto_white_balance(working)

    elif operation == "Shadow / Highlight Tuning":
        result = shadow_highlight_adjustment(working, 1.2, 0.9)

    elif operation == "Erosion":
        k = max(1, min(parameter, min(h, w)))
        kernel = np.ones((k, k), np.uint8)
        result = cv2.erode(working, kernel)

    elif operation == "Dilation":
        k = max(1, min(parameter, min(h, w)))
        kernel = np.ones((k, k), np.uint8)
        result = cv2.dilate(working, kernel)

    elif operation == "Opening":
        k = max(1, min(parameter, min(h, w)))
        kernel = np.ones((k, k), np.uint8)
        result = cv2.morphologyEx(working, cv2.MORPH_OPEN, kernel)

    elif operation == "Closing":
        k = max(1, min(parameter, min(h, w)))
        kernel = np.ones((k, k), np.uint8)
        result = cv2.morphologyEx(working, cv2.MORPH_CLOSE, kernel)

    elif operation == "Image Restoration":
        result = non_local_means_denoise(working)

    elif operation == "Colour Space: HSV":
        hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    elif operation == "Colour Space: LAB":
        lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    elif operation == "Colour Space: YCrCb":
        ycrcb = cv2.cvtColor(working, cv2.COLOR_BGR2YCrCb)
        result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    elif operation == "Thresholding: Binary":
        gray = _to_gray(working)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        result = _to_bgr(thresh)

    elif operation == "Thresholding: Inverse Binary":
        gray = _to_gray(working)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        result = _to_bgr(thresh)

    elif operation == "Thresholding: Adaptive":
        gray = _to_gray(working)
        block = 11 if min(h, w) >= 11 else max(3, min(h, w) | 1)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 2)
        result = _to_bgr(thresh)

    elif operation == "Thresholding: Otsu":
        gray = _to_gray(working)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        result = _to_bgr(thresh)

    elif operation == "Contour Detection":
        result = working.copy()
        gray = _to_gray(working)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (0, 255, 0), 1)

    elif operation == "Connected Component Analysis":
        gray = _to_gray(working)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        num_labels, labels = cv2.connectedComponents(thresh)
        label_hue = np.uint8(179 * labels / max(np.max(labels), 1))
        blank_ch = 255 * np.ones_like(label_hue)
        labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])
        labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)
        labeled_img[label_hue == 0] = 0
        result = labeled_img

    elif operation == "Watershed Segmentation":
        result = working.copy()
        gray = _to_gray(working)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        sure_bg = cv2.dilate(opening, kernel, iterations=2)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 3)
        max_dist = float(dist_transform.max())
        if max_dist > 0:
            _, sure_fg = cv2.threshold(dist_transform, 0.7 * max_dist, 255, 0)
            sure_fg = np.uint8(sure_fg)
            unknown = cv2.subtract(sure_bg, sure_fg)
            _, markers = cv2.connectedComponents(sure_fg)
            markers = markers + 1
            markers[unknown == 255] = 0
            cv2.watershed(working, markers)
            result[markers == -1] = [0, 0, 255]

    elif operation == "Resize 50%":
        return cv2.resize(original, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)

    elif operation == "Resize 150%":
        return cv2.resize(original, (max(1, int(round(w * 1.5))), max(1, int(round(h * 1.5)))), interpolation=cv2.INTER_CUBIC)

    elif operation == "Rotate 90° CW":
        return cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)

    elif operation == "Rotate 180°":
        return cv2.rotate(original, cv2.ROTATE_180)

    elif operation == "Rotate 90° CCW":
        return cv2.rotate(original, cv2.ROTATE_90_COUNTERCLOCKWISE)

    elif operation == "Flip Horizontal":
        return flip_image(original, 1)

    elif operation == "Flip Vertical":
        return flip_image(original, 0)

    elif operation == "Add Canvas Borders":
        return add_canvas_margins(original, top=40, bottom=40, left=40, right=40, color=(240, 240, 240))

    elif operation == "Brightness +40":
        result = cv2.convertScaleAbs(working, alpha=1, beta=40)

    elif operation == "Brightness -40":
        result = cv2.convertScaleAbs(working, alpha=1, beta=-40)

    elif operation == "Increase Contrast":
        result = cv2.convertScaleAbs(working, alpha=1.3, beta=-127.5 * 0.3 + 127.5)

    elif operation == "Decrease Contrast":
        result = cv2.convertScaleAbs(working, alpha=0.7, beta=-127.5 * -0.3 + 127.5)

    elif operation == "K-Means Segmentation":
        pixels = working.reshape((-1, 3)).astype(np.float32)
        k = min(3, max(1, pixels.shape[0]))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        centers = np.uint8(centers)
        result = centers[labels.flatten()].reshape(working.shape)

    else:
        result = working.copy()

    if alpha is not None:
        if result.ndim == 2:
            result = _to_bgr(result)
        result = np.dstack((result, alpha))

    return result