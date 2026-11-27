# Arm: resume vision pipeline plan (OCR, classify, score)

Status: portfolio / joke project (decided by the user, 26 Nov 2026): every resume is judged not good enough and trashed. Steps 1-3 are drafted (`scan_ocr.py`, `judge.py`, `synth.py`), tested on synthetic pages only. No webcam test, no arm motion yet. The robot is named Bezotron9000; all robot code lives in the Desktop folder `Bezotron9000` (code in `resume_vision/`, this plan in `docs/`). Nothing pushed to a repo.

## 0. What is built
Run: `python judge.py train`, then `python scan_ocr.py | python judge.py judge`.
- Actions: `trash` (resume), `leave` (not a resume; assumed default), `retake` (unreadable or P(resume) between 0.35 and 0.65). Word floor is 15 in both scripts.
- Guaranteed rejection: required = max(95, score + 0.1), always above the score.
- Classifier: logistic regression, TF-IDF + layout counts, 600 fake resumes and 600 fake non-resumes. 1.000 on fresh pages from the same templates, which says nothing about real pages.
- Scorer: target is a hand-written rubric plus noise (sd 5). 5-fold mean absolute error: random forest 4.46, scikit-learn histogram boosted trees 4.19 (used). Noise floor about 3.99. The model only imitates the rubric.
- Tests: required > score for 1001 score values; 300 fresh synthetic resumes all `trash`; 1500 non-resumes all `leave`; 8 rendered resumes through image, OCR and judge all `trash` with features matching the clean text; 5 non-resume images `leave`; blank page `retake`.
- Fixed in testing: short resumes were held as unreadable (40 of 300); OCR read "opencv" as "opency".
- Known limit: unusual section headings give zero features (hand-written test resume scored 14.2).

## 1. Pipeline and where it can fail
| # | Sub-task | Output | Can go wrong | Pass test |
|---|---|---|---|---|
| 1 | Capture | frame | focus, motion, glare, arm in view, camera ignores requested resolution | sharp frame at expected size |
| 2 | Crop, flatten, deskew | page image | wrong corners, moved mount, uneven light | text straight, background white |
| 3 | OCR | text + confidence | small text, columns read in wrong order, icons, tables | under 2% character error on 20 real scans (proposed target) |
| 4 | Quality gate | retake or continue | thresholds untuned | blank and blurred pages rejected |
| 5 | Classify | P(resume) | job descriptions and cover letters look similar | precision and recall on your own scans |
| 6 | Extract features | numbers | headings missed, date formats | spot check against 20 pages |
| 7 | Score | score + reasons | no valid labels, bias | beats the rubric baseline |
| 8 | Decide, move arm | tray or trash | unrecoverable action on a wrong call | unsure cases are held, not trashed |

## 2. Camera resolution (calculated)
Field of view must cover 295 x 232 mm (letter page + 16 mm placement tolerance, long axis along image width).
dpi = min(width_px / 295, height_px / 232) x 25.4

| Camera | px/mm (width, height) | dpi | x-height of 10 pt Carlito |
|---|---|---|---|
| 1080p webcam | 6.51, 4.66 | 118 | 7.7 px |
| 4K webcam | 13.02, 9.31 | 236 | 15.3 px |
| Pi Camera Module 3 | 15.62, 11.17 | 284 | 18.5 px |

Tesseract's guidance is about 300 dpi; accuracy is poor below about 10 px x-height. Recommend 4K webcam or Pi Camera Module 3.

## 3. OCR test (synthetic)
One generated resume page, 10 pt, with simulated 1 degree tilt, 0.7 px blur, 25% light falloff, low contrast, sensor noise. Character error rate:

| Stage | 118 dpi | 236 dpi | 284 dpi |
|---|---|---|---|
| Clean | 0.13% | 0.13% | 0.00% |
| + tilt, blur, uneven light | 7.74% | 7.87% | 7.23% |
| + noise (1 seed) | 100% | 50.25% | 22.72% |
| After flatten + deskew (mean of 3 seeds) | 0.08% | 0.00% | 0.00% |

Reading: lighting plus noise broke OCR; flattening fixed it. Limits: one page, one font, single column, no glare, perspective error, focus error or JPEG-from-webcam artefacts beyond mild compression. The 118 dpi result is optimistic; do not buy a camera on it.

End-to-end run of `scan_ocr.py` on simulated landscape frames with exact corners (3 seeds each): 0.04% at 118 dpi, 0.00% at 236 and 284.

## 4. OCR engine
Start with Tesseract (runs on CPU, simple install). Keep OCR behind one function. Try PaddleOCR only if real scans miss the target (multi-column layouts are the likely reason). On ARM64, check the PaddlePaddle wheel version before installing. EasyOCR not evaluated.

## 5. Classifier: logistic regression
- Features: TF-IDF of words and word pairs, section-heading flags, counts of email, phone, date ranges.
- p = 1 / (1 + e^-z), z = b0 + sum(weight x feature).
- Illustrative weights (not trained): b0 = -4.0, experience +1.5, education +1.8, skills +1.2, "responsibilities" -2.0.
  - Resume: z = -4.0 + 1.5 + 1.8 + 1.2 = 0.5, p = 0.62.
  - Job description with the same three words: also 0.62. Adding "responsibilities": z = -1.5, p = 0.18.
- Training data: RVL-CDIP (400,000 grayscale document images, 16 classes, 25,000 each, includes resume; old scans, longest side 1000 px or less, license listed as "other"). Use a subset, add job descriptions and cover letters, and train on OCR output, not clean text.
- Test on your own webcam scans. 95% interval at 95% accuracy: +/-4.3 points (n=100), +/-3.0 (n=200), +/-2.1 (n=400).

## 6. Scoring: random forest or boosted trees
- Blocker: needs a target. What job, and who labels?
- Step A: written rubric against one job description (baseline, explainable).
- Step B: collect human labels (a few hundred is a working guess) or pairwise "which is better" choices.
- Step C: random forest vs one boosted library (LightGBM or XGBoost), cross-validated against the rubric.
- If labels come from the rubric, the model only relearns the rubric.
- Features: years of experience, degree level, required skills matched, quantified results. Exclude name, address, photo, gender, age and graduation year; others can still act as proxies.

## 7. Use on real applicants (not intended; satire only, use fake resumes)
NYC Local Law 144 requires a bias audit and candidate notice for covered automated hiring tools. Illinois HB 3773 (effective 1 Jan 2026) covers discriminatory effect and notice. Other states have rules too. Get legal review before any real use. Keep resumes local, delete images, use fake resumes for the demo.

## 8. Open questions
1. Should non-resumes survive (current default) or be trashed too?
2. Which camera, run on the Pi 5, and should the Bezotron9000 folder become a git repo?
3. How should `trash` trigger the arm (taught poses over serial to the Arduino Mega is the likely route)?

## Sources
- Tesseract ImproveQuality wiki: https://github.com/tesseract-ocr/tesseract/wiki/ImproveQuality
- RVL-CDIP: https://huggingface.co/datasets/chainyo/rvl-cdip/blob/main/README.md
- PaddlePaddle ARM64 note (third-party page): https://paddleocr.dev/install
- Hiring law summaries (secondary): https://findskill.ai/blog/ai-resume-screening-disclosure-laws/ , https://workintelhub.com/blogs/ai-hiring-laws-by-state
