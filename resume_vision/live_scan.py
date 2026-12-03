#!/usr/bin/env python3
"""Live page sorting from a camera: find the page, read it once it is still, show its bin.

Use:  python resume_vision/live_scan.py --list              # find the camera number
      python resume_vision/live_scan.py --camera 1          # webcam or iPhone on the Mac
      python resume_vision/live_scan.py --camera picam      # Pi camera module (untested)
      python resume_vision/live_scan.py --video clip.mp4 --no-window
Keys: q or Esc quits, r reads the page again.

Needs resume_vision/model.joblib (python resume_vision/judge.py train). No corner
calibration is needed. No images are saved, and page text is printed only with --text.
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import joblib
import numpy as np
import pytesseract

import judge
from scan_ocr import deskew, flatten, ocr, sharpness

DETECT_WIDTH = 800          # frames are shrunk to this width to look for the page
MIN_AREA, MAX_AREA = 0.04, 0.95     # page size as a fraction of the frame
STILL_SECONDS = 0.1         # a page must hold still this long before it is read
LOST_SECONDS = 0.7          # a page missing this long is treated as removed
MOVE_TOL = 0.05             # allowed corner movement between frames, fraction of frame diagonal
MOVE_FRAMES = 5             # moving frames in a row that restart the stillness timer
SAME_PAGE = 0.6             # thumbnail correlation below this means a different page
FLAT_LEVEL = 2.5            # thumbnail detail below this means a surface with nothing on it
CHANGE_FRAMES = 3           # frames in a row that must differ before acting
MIN_CONFIDENCE, MIN_WORDS = 70, 15  # same reading-quality limits as scan_ocr.py
SURE_CONFIDENCE = 75        # at or above this, the upside-down reading is not tried
LONG_SIDE = 3300            # long side of the flattened page: 11 in at 300 dpi
COLORS = {"cs_bin": (40, 40, 230), "non_cs_bin": (230, 140, 30), "non_resume_bin": (60, 180, 60),
          "retake": (150, 150, 150), "settling": (0, 220, 255), "reading": (0, 140, 255)}
LABELS = {"cs_bin": "CS RESUME", "non_cs_bin": "OTHER RESUME", "non_resume_bin": "NOT A RESUME",
          "retake": "RETAKE"}


def order_corners(points):
    """
    Put four corners in clockwise order, starting near the top left.

    The points are sorted by angle around their centre (clockwise on screen, because image
    y grows downward) and rotated so the point with the smallest x + y comes first.

    Args:
        points: array of shape (4, 2).

    Returns:
        float32 array of shape (4, 2).
    """
    p = np.asarray(points, np.float32)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def side_lengths(c):
    """
    Estimate the width and height of an ordered quadrilateral.

    Args:
        c: corners from order_corners().

    Returns:
        (width, height): the longer of the top and bottom edges, and of the left and right.
    """
    d = lambda a, b: float(np.linalg.norm(c[a] - c[b]))
    return max(d(0, 1), d(3, 2)), max(d(0, 3), d(1, 2))


def find_page(frame):
    """
    Find the page in a camera frame.

    The frame is shrunk to DETECT_WIDTH and searched two ways: bright regions (Otsu
    threshold) and outlines (Canny edges). A candidate is kept if its convex hull covers
    MIN_AREA to MAX_AREA of the frame, reduces to 4 corners that fit it closely, is at
    least 85% filled by the contour itself (rejects tangles of table-grain edges) and has
    a long-to-short side ratio of at most 2.2. Candidates that look like paper (85% of the
    middle at brightness 120 or more) are preferred over others; then the largest wins.

    This needs a background that contrasts with the page. A page touching the edge of the
    view, or with a hand over an edge, may be missed.

    Args:
        frame: BGR image.

    Returns:
        Corners in full-frame pixels from order_corners(), or None if no page is found.
    """
    scale = DETECT_WIDTH / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    total = gray.size
    bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    edges = cv2.dilate(cv2.Canny(gray, 30, 100), np.ones((3, 3), np.uint8), iterations=2)
    best, best_key = None, None
    for mask in (bright, edges):
        contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            hull = cv2.convexHull(contour)
            area = cv2.contourArea(hull)
            if not MIN_AREA * total <= area <= MAX_AREA * total:
                continue
            if cv2.contourArea(contour) < 0.85 * area:
                continue
            quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(quad) != 4 or not 0.9 <= area / max(cv2.contourArea(quad), 1) <= 1.1:
                continue
            corners = order_corners(quad.reshape(4, 2))
            w, h = side_lengths(corners)
            if min(w, h) < 1 or max(w, h) / min(w, h) > 2.2:
                continue
            inner = corners.mean(axis=0) + (corners - corners.mean(axis=0)) * 0.8
            inside = np.zeros_like(gray)
            cv2.fillConvexPoly(inside, inner.astype(np.int32), 255)
            key = (np.percentile(gray[inside > 0], 15) >= 120, area)
            if best_key is None or key > best_key:
                best, best_key = corners, key
    return None if best is None else best / scale


def warp_page(frame, corners, out_w, out_h):
    """
    Perspective-correct the region inside four corners to a rectangle.

    Args:
        frame: BGR image.
        corners: ordered corners.
        out_w, out_h: output size in pixels.

    Returns:
        Grayscale image of shape (out_h, out_w).
    """
    dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.warpPerspective(gray, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderValue=255)


def page_image(frame, corners):
    """
    Cut out the page, upright in portrait, ready for reading.

    A page lying sideways is turned to portrait (it may still be upside down; read_page()
    handles that). The corners are pulled in by 0.8% to leave out slivers of table. The
    output long side is LONG_SIDE pixels and the aspect ratio follows the measured edges.

    Args:
        frame: BGR image.
        corners: corners from find_page().

    Returns:
        (gray_page, long_side_in_camera_pixels).
    """
    c = corners
    w, h = side_lengths(c)
    if w > h:
        c = np.roll(c, -1, axis=0)
        w, h = h, w
    c = c.mean(axis=0) + (c - c.mean(axis=0)) * 0.992
    return warp_page(frame, c, max(int(LONG_SIDE * w / h), 1), LONG_SIDE), h


def read_page(frame, corners, model):
    """
    Read one page and decide its bin.

    The flattened page goes through flatten(), deskew() and ocr() from scan_ocr.py. If the
    result is not confidently readable (below SURE_CONFIDENCE or MIN_WORDS), it is also
    read turned 180 degrees and the better reading is kept (enough words first, then higher
    confidence). judge.judge() then picks the action.

    Args:
        frame: BGR image.
        corners: corners from find_page().
        model: dict loaded from judge.MODEL.

    Returns:
        judge() result plus "words", "mean_confidence", "turned" (read upside down),
        "approx_dpi" (camera pixels per inch of page, assuming an 11 inch page),
        "seconds" and "text".
    """
    start = time.monotonic()
    page, long_px = page_image(frame, corners)
    readings = []
    for turned in (False, True):
        img = cv2.rotate(page, cv2.ROTATE_180) if turned else page
        text, conf, words = ocr(deskew(flatten(img)), 300)
        readings.append((words >= MIN_WORDS, conf, words, turned, text))
        if words >= MIN_WORDS and conf >= SURE_CONFIDENCE:
            break
    enough, conf, words, turned, text = max(readings, key=lambda r: r[:2])
    result = judge.judge(text, model, ok=enough and conf >= MIN_CONFIDENCE)
    result.update(words=words, mean_confidence=round(conf, 1), turned=turned,
                  approx_dpi=round(long_px / 11), seconds=round(time.monotonic() - start, 1),
                  text=text)
    return result


def thumbnail(frame, corners):
    """
    Make a small picture of the page's detail (text and drawings) for noticing changes.

    The page is flattened to 384 x 512, halved, and a blurred copy is subtracted, so that
    lighting and paper colour drop out and only fine detail is left.

    Args:
        frame: BGR image.
        corners: ordered corners.

    Returns:
        float32 array of shape (256, 192).
    """
    t = cv2.resize(warp_page(frame, corners, 384, 512), (192, 256),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    return t - cv2.GaussianBlur(t, (0, 0), 4)


def same_page(reference, current):
    """
    Decide whether two thumbnails show the same page.

    The middle of the reference is slid up to 6 pixels over the current thumbnail, to allow
    for small corner errors, and the best normalized correlation is compared with SAME_PAGE.
    A surface with almost no detail (spread below FLAT_LEVEL) matches only another such one.

    Args:
        reference, current: thumbnail() results.

    Returns:
        True if they match.
    """
    middle = reference[6:-6, 6:-6]
    flat_a, flat_b = middle.std() < FLAT_LEVEL, current[6:-6, 6:-6].std() < FLAT_LEVEL
    if flat_a or flat_b:
        return bool(flat_a and flat_b)
    return float(cv2.matchTemplate(current, middle, cv2.TM_CCOEFF_NORMED).max()) >= SAME_PAGE


def align_corners(corners, reference):
    """
    Number the corners the same way as an earlier set.

    A page turned about 45 degrees can have its first corner chosen differently from frame
    to frame; this picks the rotation of the corner list that is closest to the reference.

    Args:
        corners, reference: arrays of shape (4, 2) in clockwise order.

    Returns:
        corners, cyclically reordered.
    """
    return min((np.roll(corners, k, axis=0) for k in range(4)),
               key=lambda c: np.linalg.norm(c - reference, axis=1).max())


class Tracker:
    """
    Decide when to read the page, using its position over time.

    States:
        searching: no page.
        settling: a page is visible; waiting for it to hold still for STILL_SECONDS.
            Movement is measured from the last steady frame, so slow drift does not add up.
            Only MOVE_FRAMES moving frames in a row restart the timer.
        reading: one frame has been handed out to be read.
        shown: the result is on screen.
    From reading or shown, the tracker returns to settling if, for CHANGE_FRAMES frames in
    a row, the corners are more than 3 x MOVE_TOL from the last steady position or
    same_page() says the content differs. A page missing for LOST_SECONDS returns it to searching.

    Attributes:
        state: current state name.
        result: latest result for the page now in view, or None.
        token: number identifying the current page; results for older tokens are dropped.
        anchor: corners from the last steady frame.
        moved: latest corner movement from anchor, as a fraction of the frame diagonal.
        progress: 0 to 1, how much of STILL_SECONDS has passed while settling.
    """

    def __init__(self):
        """Start in the searching state with token 0."""
        self.token = 0
        self.reset()

    def reset(self):
        """Forget the current page and any result, and invalidate pending reads."""
        self.state, self.result = "searching", None
        self.anchor = self.best = self.reference = self.lost_since = None
        self.token += 1
        self.strikes = self.move_strikes = 0
        self.moved = self.progress = 0.0

    def settle(self, now, corners):
        """
        Start waiting for the page to hold still.

        Args:
            now: time in seconds.
            corners: current page corners.
        """
        self.state, self.result, self.best = "settling", None, None
        self.anchor, self.still_since, self.strikes = corners, now, 0
        self.move_strikes, self.progress = 0, 0.0
        self.token += 1

    def update(self, now, frame, corners):
        """
        Take one frame into account.

        While settling, the sharpest steady frame seen since the timer started is kept (focus
        measured on the page area), and that frame is the one handed out for reading. Frames
        that moved more than MOVE_TOL are never kept. In every state a steady frame becomes
        the new anchor, so the tracker follows slow drift.

        Args:
            now: time in seconds, increasing between calls.
            frame: BGR image.
            corners: find_page() result for this frame, or None.

        Returns:
            (token, frame, corners) when a page should be read now, otherwise None.
        """
        if corners is None:
            if self.lost_since is None:
                self.lost_since = now
            elif self.state != "searching" and now - self.lost_since >= LOST_SECONDS:
                self.reset()
            return None
        self.lost_since = None
        if self.state == "searching":
            self.settle(now, corners)
        corners = align_corners(corners, self.anchor)
        moved = np.linalg.norm(corners - self.anchor, axis=1).max() / np.hypot(*frame.shape[:2])
        self.moved = float(moved)

        if self.state == "settling":
            if moved > MOVE_TOL:
                self.move_strikes += 1
                if self.move_strikes >= MOVE_FRAMES:
                    self.settle(now, corners)
                return None
            self.move_strikes, self.anchor = 0, corners
            self.progress = min((now - self.still_since) / STILL_SECONDS, 1.0)
            x, y, w, h = cv2.boundingRect(corners.astype(np.int32))
            crop = frame[max(y, 0):y + h, max(x, 0):x + w]
            focus = sharpness(crop) if crop.size else 0.0
            if self.best is None or focus > self.best[0]:
                self.best = (focus, frame.copy(), corners)
            if now - self.still_since >= STILL_SECONDS:
                _, best_frame, best_corners = self.best
                self.state, self.anchor = "reading", best_corners
                self.reference = thumbnail(best_frame, best_corners)
                return self.token, best_frame, best_corners
            return None

        differs = (moved > 3 * MOVE_TOL
                   or not same_page(self.reference, thumbnail(frame, corners)))
        self.strikes = self.strikes + 1 if differs else 0
        if not differs:
            self.anchor = corners           # follow slow drift
        if self.strikes >= CHANGE_FRAMES:
            self.settle(now, corners)
        return None

    def finish(self, token, result):
        """
        Accept a finished reading if its page is still the one in view.

        Args:
            token: token returned by update().
            result: read_page() result.

        Returns:
            True if the result was accepted.
        """
        if token != self.token or self.state != "reading":
            return False
        self.state, self.result = "shown", result
        return True


class OpenCVSource:
    """Frames from a webcam, an iPhone used as a Mac webcam, or a video file."""

    def __init__(self, source, width, height):
        """
        Open the source.

        For a camera, the requested size is set; if no frame arrives, the camera is
        reopened with its default size. The first 10 frames are discarded so exposure can
        settle.

        Args:
            source: camera index (int) or video file path (str).
            width, height: requested camera frame size.

        Exits with a message if no frames can be read.
        """
        self.is_file = isinstance(source, str)
        for sized in ((True, False) if not self.is_file else (False,)):
            self.cap = cv2.VideoCapture(source)
            if sized:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if self.is_file:
                if self.cap.isOpened():
                    break
            elif any([self.cap.read()[0] for _ in range(10)]):
                break
            self.cap.release()
        if not self.cap.isOpened():
            sys.exit(f"Cannot read from {source!r}. Try --list, and allow camera access.")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 15

    def read(self):
        """
        Get the next frame.

        Returns:
            BGR image, or None at the end of a file or if the camera stops.
        """
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        """Release the camera or file."""
        self.cap.release()


class PiCameraSource:
    """
    Frames from a Raspberry Pi camera module through the picamera2 library.

    USB webcams on a Pi should use OpenCVSource instead.
    """
    is_file = False

    def __init__(self, width, height):
        """
        Start the camera, with continuous autofocus if the module supports it.

        Args:
            width, height: frame size.

        Exits with a message if picamera2 is not installed.
        """
        try:
            from picamera2 import Picamera2
        except ImportError:
            sys.exit("picamera2 is not available. Run this on a Raspberry Pi that has it.")
        self.cam = Picamera2()
        # picamera2's "RGB888" arrays are in the blue-green-red order OpenCV expects
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}))
        self.cam.start()
        if "AfMode" in self.cam.camera_controls:
            from libcamera import controls
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})

    def read(self):
        """
        Get the next frame.

        Returns:
            BGR image.
        """
        return self.cam.capture_array()

    def close(self):
        """Stop the camera."""
        self.cam.stop()


def draw(frame, corners, tracker):
    """
    Make the preview picture: page outline, status and result.

    Args:
        frame: BGR image.
        corners: current page corners or None.
        tracker: Tracker.

    Returns:
        BGR image at most 1280 pixels wide.
    """
    scale = min(1.0, 1280 / frame.shape[1])
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    r = tracker.result
    key = r["action"] if r else tracker.state
    color = COLORS.get(key, (255, 255, 255))
    if corners is not None:
        cv2.polylines(view, [(corners * scale).astype(np.int32)], True, color, 3)
    if r:
        detail = f"words {r['words']}  confidence {r['mean_confidence']}  dpi {r['approx_dpi']}"
        if "p_resume" in r:
            detail += f"  p(resume) {r['p_resume']}"
        if "score" in r:
            detail += f"  score {r['score']}"
        lines = [LABELS[r["action"]], r["reason"], detail]
    else:
        lines = [{"searching": "Show a page", "settling": "Hold still",
                  "reading": "Reading..."}.get(tracker.state, "")]
        if tracker.state == "settling" and corners is None:
            lines.append("page outline lost")
        elif tracker.state == "settling":
            lines.append(f"movement {tracker.moved:.1%}  limit {MOVE_TOL:.1%}")
            lines.append(f"steady {tracker.progress:.0%}")
    for i, line in enumerate(lines):
        size = 1.1 if i == 0 else 0.6
        org = (15, 40 + 35 * i)
        cv2.putText(view, line, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, line, org, cv2.FONT_HERSHEY_SIMPLEX, size,
                    color if i == 0 else (255, 255, 255), 2, cv2.LINE_AA)
    return view


def list_cameras():
    """
    Try camera numbers 0 to 4 and print the ones that deliver a frame, with its size.

    OpenCV's warnings about numbers that do not exist are switched off first.
    """
    if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    found = 0
    for i in range(5):
        cap = cv2.VideoCapture(i)
        frames = [cap.read() for _ in range(5)]
        cap.release()
        good = [f for ok, f in frames if ok]
        if good:
            h, w = good[-1].shape[:2]
            print(f"camera {i}: {w}x{h}")
            found += 1
    if not found:
        print("No camera delivered a frame. Check the connection and camera permission.")


def main():
    """
    Command-line entry point: open the source and run the live loop.

    Each frame is searched with find_page() and passed to a Tracker. Pages are read in a
    background thread so the preview keeps moving; a result is dropped if the page changed
    while it was being read. Video files are processed in order, with time taken from the
    frame rate and reading done in place, so runs are repeatable. Each accepted result is
    printed as one JSON line.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help='camera number, or "picam"')
    ap.add_argument("--video", help="use a video file instead of a camera")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--list", action="store_true", help="list camera numbers and exit")
    ap.add_argument("--text", action="store_true", help="also print the text that was read")
    ap.add_argument("--no-window", action="store_true", help="no preview (for testing)")
    a = ap.parse_args()
    if a.list:
        return list_cameras()
    if not judge.MODEL.exists():
        sys.exit("No model yet: run  python resume_vision/judge.py train")
    model = joblib.load(judge.MODEL)
    pytesseract.get_tesseract_version()          # fail now if Tesseract is missing
    if a.video:
        source = OpenCVSource(a.video, a.width, a.height)
    elif a.camera == "picam":
        source = PiCameraSource(a.width, a.height)
    elif a.camera.isdigit():
        source = OpenCVSource(int(a.camera), a.width, a.height)
    else:
        sys.exit('--camera takes a number or "picam"')

    tracker, pool, pending, count = Tracker(), ThreadPoolExecutor(max_workers=1), [], 0
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            if count == 0:
                print(f"frame size {frame.shape[1]}x{frame.shape[0]}", file=sys.stderr)
            now = count / source.fps if source.is_file else time.monotonic()
            count += 1
            corners = find_page(frame)
            job = tracker.update(now, frame, corners)
            if job:
                token, shot, shot_corners = job
                future = pool.submit(read_page, shot, shot_corners, model)
                if source.is_file:
                    future.result()
                pending.append((token, future))
            for token, future in [p for p in pending if p[1].done()]:
                pending.remove((token, future))
                if future.exception():
                    print(f"reading failed: {future.exception()}", file=sys.stderr)
                    if token == tracker.token:
                        tracker.reset()
                elif tracker.finish(token, future.result()):
                    shown = {k: v for k, v in future.result().items() if a.text or k != "text"}
                    print(json.dumps(shown), flush=True)
            if not a.no_window:
                cv2.imshow("Bezotron9000", draw(frame, corners, tracker))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    tracker.reset()
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        pool.shutdown(wait=False, cancel_futures=True)
        if not a.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
