# Bezotron9000

Desk robot arm that reads resumes, finds every one of them not good enough, and trashes it.

**Satire / portfolio project.** The rejection is rigged on purpose. Use fake resumes only.

## Layout
- `resume_vision/` webcam to text (`scan_ocr.py`), classify and reject (`judge.py`), fake training data (`synth.py`)
- `docs/` plans and test results

## Setup on macOS (run from this folder)
    brew install tesseract
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run
    cd resume_vision
    python judge.py train
    python scan_ocr.py --calibrate     # click corners: top-left, top-right, bottom-right, bottom-left
    python scan_ocr.py | python judge.py judge

- 1080p camera: add `--width 1920 --height 1080` to both `scan_ocr.py` commands.
- Wrong camera opens: add `--camera 1` to both.
- macOS may ask to give your terminal camera access.

## Status
Tested on simulated pages only. No real camera test and no arm motion yet.
`trash` is only printed; nothing moves.
# bezoTron9000
