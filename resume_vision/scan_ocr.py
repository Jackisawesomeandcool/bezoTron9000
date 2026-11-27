#!/usr/bin/env python3
"""Step 1 of the resume pipeline: webcam frame -> flattened page -> text (Tesseract).

Setup:  sudo apt install tesseract-ocr
        pip install opencv-python numpy pytesseract
Use:    python scan_ocr.py --calibrate            # click page corners once
        python scan_ocr.py                        # capture and OCR one page
        python scan_ocr.py --image photo.jpg      # OCR a saved photo instead
Images stay in memory unless --debug is given (resumes hold personal data).
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract

CORNER_FILE = Path("corners.json")


def capture(cam, width, height, warmup=20):
    """
    Grab one frame from a webcam.

    Opens device index `cam` with cv2.VideoCapture and requests MJPG encoding at
    width x height. Reads warmup + 5 frames; the first `warmup` are discarded so exposure
    and focus can settle. Of the successful reads among the last 5, the frame with the
    highest sharpness() value is returned.

    Args:
        cam: integer camera index.
        width, height: requested frame size in pixels.
        warmup: number of initial frames to discard.

    Returns:
        BGR uint8 array of shape (rows, cols, 3).

    Exits with status 1 if the camera cannot be opened or returns no usable frame. Prints a
    warning to stderr if the delivered size differs from the requested size.
    """
    cap = cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {cam}")
    frames = []
    for i in range(warmup + 5):          # let exposure and focus settle
        ok, f = cap.read()
        if ok and i >= warmup:
            frames.append(f)
    cap.release()
    if not frames:
        sys.exit("Camera returned no frames")
    best = max(frames, key=sharpness)    # keep the sharpest of the last few
    h, w = best.shape[:2]
    if (w, h) != (width, height):
        print(f"warning: asked for {width}x{height}, camera gave {w}x{h}", file=sys.stderr)
    return best


def sharpness(img):
    """
    Focus metric: variance of the Laplacian of the grayscale image.

    Args:
        img: BGR image array.

    Returns:
        Float. Higher values mean more high-frequency edge content. Sensor noise also raises
        the value, so it is only meaningful for comparing frames of the same scene.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def calibrate(frame):
    """
    Record the four page corners by mouse clicks and save them to CORNER_FILE.

    The preview is downscaled to at most 1280 px wide; clicks are converted back to
    full-resolution pixel coordinates. Click order is top-left, top-right, bottom-right,
    bottom-left in the page's reading orientation. The order is not validated. The window
    closes after the fourth click. Esc exits with status 1.

    Args:
        frame: BGR image from the fixed camera.

    Writes:
        corners.json in the current working directory:
        {"frame": [width, height], "corners": [[x, y], x4]}
    """
    scale = min(1.0, 1280 / frame.shape[1])
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    pts = []

    def click(event, x, y, *_):
        """
        OpenCV mouse callback for the calibration window.

        On a left-button press, while fewer than 4 points are stored, appends the click
        position (divided by `scale`) to `pts` and draws a red dot of radius 5 on the preview.
        Other events are ignored.

        Args:
            event: OpenCV mouse event code.
            x, y: cursor position in preview pixels.
        """
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x / scale, y / scale])
            cv2.circle(view, (x, y), 5, (0, 0, 255), -1)

    cv2.namedWindow("corners")
    cv2.setMouseCallback("corners", click)
    while len(pts) < 4:
        cv2.imshow("corners", view)
        if cv2.waitKey(20) == 27:        # Esc
            sys.exit("Calibration cancelled")
    cv2.destroyAllWindows()
    CORNER_FILE.write_text(json.dumps({"frame": frame.shape[1::-1], "corners": pts}))
    print(f"Saved {CORNER_FILE}")


def warp(frame, dpi):
    """
    Perspective-correct the page region to an upright 8.5 x 11 inch image.

    Loads the corners from CORNER_FILE, computes a homography from them to the output
    rectangle, and resamples with bicubic interpolation. Areas outside the source frame
    are filled white.

    Args:
        frame: BGR image of the same size as the calibration frame.
        dpi: output resolution; output size is int(8.5 * dpi) x int(11 * dpi) pixels.

    Returns:
        BGR image of the page (2550 x 3300 at 300 dpi).

    Exits with status 1 if the frame size differs from the calibrated size. Raises
    FileNotFoundError if CORNER_FILE does not exist.
    """
    cal = json.loads(CORNER_FILE.read_text())
    if tuple(cal["frame"]) != frame.shape[1::-1]:
        sys.exit("Frame size differs from calibration; run --calibrate again")
    w, h = int(8.5 * dpi), int(11 * dpi)
    src = np.float32(cal["corners"])
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, M, (w, h), flags=cv2.INTER_CUBIC,
                               borderValue=(255, 255, 255))


def flatten(gray):
    """
    Remove uneven illumination and increase contrast.

    1. Dilate with a 9 x 9 kernel to suppress thin dark strokes.
    2. Gaussian blur with sigma k = max(15, image_width // 60), forced odd, giving an
       estimate of paper brightness at every pixel.
    3. Divide the input by that estimate and scale to 0-255.
    4. Linear contrast stretch mapping 40 to 0 and 235 to 255, with clipping.

    Args:
        gray: 2-D uint8 image.

    Returns:
        2-D uint8 image of the same shape.
    """
    k = max(15, gray.shape[1] // 60) | 1
    bg = cv2.dilate(gray, np.ones((9, 9), np.uint8))        # erase the dark text
    bg = cv2.GaussianBlur(bg, (0, 0), k)                    # smooth paper brightness
    norm = np.clip(gray.astype(float) / np.maximum(bg, 1) * 255, 0, 255)
    return np.clip((norm - 40) * 255 / 195, 0, 255).astype(np.uint8)


def deskew(gray, limit=3.0, step=0.25):
    """
    Correct small rotation using horizontal projection variance.

    Each candidate angle from -limit to +limit in increments of `step` (25 angles with the
    defaults) is applied to a half-size copy. The score is the variance of the row sums of
    the inverted image, which peaks when text lines are horizontal. The best angle is then
    applied to the full-size image. Skew beyond `limit` degrees is not corrected.

    Args:
        gray: 2-D uint8 image with dark text on a light background.
        limit: maximum absolute angle in degrees.
        step: angle increment in degrees.

    Returns:
        Rotated 2-D uint8 image of the same shape.
    """
    h, w = gray.shape

    def rotate(img, a):
        """
        Rotate an image about its centre without changing its size.

        Args:
            img: 2-D image.
            a: angle in degrees; positive is counter-clockwise.

        Returns:
            Image resampled with bicubic interpolation; exposed borders are white (255).
        """
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), a, 1)
        return cv2.warpAffine(img, M, img.shape[1::-1], flags=cv2.INTER_CUBIC, borderValue=255)

    small = cv2.resize(gray, (w // 2, h // 2))
    angles = np.arange(-limit, limit + step / 2, step)
    best = max(angles, key=lambda a: np.var((255.0 - rotate(small, a)).sum(axis=1)))
    return rotate(gray, best)


def ocr(gray, dpi):
    """
    Run Tesseract and rebuild the text line by line.

    Calls pytesseract.image_to_data with page segmentation mode 3 (automatic) and the given
    dpi. Entries that are blank or have negative confidence are skipped. Words are grouped
    by (block, paragraph, line) number in the order Tesseract reports them.

    Args:
        gray: preprocessed 2-D page image.
        dpi: resolution passed to Tesseract.

    Returns:
        (text, mean_confidence, word_count). text has one line per detected text line;
        mean_confidence is on a 0-100 scale and is 0.0 when no words are found.
    """
    data = pytesseract.image_to_data(gray, config=f"--psm 3 --dpi {dpi}",
                                     output_type=pytesseract.Output.DICT)
    lines, confs = {}, []
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if word.strip() and conf >= 0:
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word)
            confs.append(conf)
    text = "\n".join(" ".join(v) for v in lines.values())
    return text, (float(np.mean(confs)) if confs else 0.0), len(confs)


def main():
    """
    Command-line entry point.

    Reads a frame from --image or the camera. With --calibrate, runs calibrate() and
    returns. Otherwise applies warp() if corners.json exists (else uses the whole frame and
    warns), converts to grayscale, runs flatten(), deskew() and ocr(), and prints JSON with
    keys ok, mean_confidence, words and text. ok requires mean confidence >= 70 and at
    least 15 words. --debug writes the processed image to debug_page.png.

    Exit status: 0 if ok or after calibration, 2 if the OCR quality check fails, 1 on
    camera, file or calibration errors raised through sys.exit.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--image")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--dpi", type=int, default=300, help="size of the flattened page")
    p.add_argument("--debug", action="store_true", help="save the processed image")
    a = p.parse_args()

    frame = cv2.imread(a.image) if a.image else capture(a.camera, a.width, a.height)
    if frame is None:
        sys.exit(f"Cannot read {a.image}")
    if a.calibrate:
        return calibrate(frame)

    if CORNER_FILE.exists():
        page = warp(frame, a.dpi)
    else:
        print("warning: no corners.json, using the whole frame", file=sys.stderr)
        page = frame
    gray = deskew(flatten(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)))
    if a.debug:
        cv2.imwrite("debug_page.png", gray)
    text, conf, n = ocr(gray, a.dpi)
    # Thresholds are starting guesses: tune them on real scans.
    ok = conf >= 70 and n >= 15
    print(json.dumps({"ok": ok, "mean_confidence": round(conf, 1), "words": n, "text": text}, indent=2))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
