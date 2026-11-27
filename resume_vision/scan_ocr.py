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
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def calibrate(frame):
    """Click TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT as seen when READING the page."""
    scale = min(1.0, 1280 / frame.shape[1])
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    pts = []

    def click(event, x, y, *_):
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
    """Divide out uneven lighting, then stretch contrast."""
    k = max(15, gray.shape[1] // 60) | 1
    bg = cv2.dilate(gray, np.ones((9, 9), np.uint8))        # erase the dark text
    bg = cv2.GaussianBlur(bg, (0, 0), k)                    # smooth paper brightness
    norm = np.clip(gray.astype(float) / np.maximum(bg, 1) * 255, 0, 255)
    return np.clip((norm - 40) * 255 / 195, 0, 255).astype(np.uint8)


def deskew(gray, limit=3.0, step=0.25):
    """Pick the rotation that makes text rows sharpest (small angles only)."""
    h, w = gray.shape

    def rotate(img, a):
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), a, 1)
        return cv2.warpAffine(img, M, img.shape[1::-1], flags=cv2.INTER_CUBIC, borderValue=255)

    small = cv2.resize(gray, (w // 2, h // 2))
    angles = np.arange(-limit, limit + step / 2, step)
    best = max(angles, key=lambda a: np.var((255.0 - rotate(small, a)).sum(axis=1)))
    return rotate(gray, best)


def ocr(gray, dpi):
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
