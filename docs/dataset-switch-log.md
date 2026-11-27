# Step log: switch training resumes from synthetic to Kaggle

Working rule: complicated tasks are done in small steps, and each step is documented here.

| Step | Task | Check before moving on | Status |
|---|---|---|---|
| 1 | Put the Kaggle dataset in `data/kaggle/` | file opens; source page and license noted | Identified; waiting for the download |
| 2 | Inspect it (`resume_vision/inspect_dataset.py`) | text column, labels, duplicates, line breaks known | Checker written (CSV and PDF folders), tested on made-up data |
| 3 | Clean, remove duplicates, split train / validation / test | no text appears in two splits | Not started |
| 4 | Choose "not resume" examples | both classes come from comparably real sources | Not started |
| 5 | Train the classifier on Kaggle resumes | precision and recall on the test split and on webcam scans | Not started |
| 6 | Adapt `parse()` to real section headings | spot check features on 20 resumes | Not started |
| 7 | Redefine the scoring target | target written down | Not started |
| 8 | Retrain, test the whole chain, record results | resumes end in `trash`, other pages in `leave` | Not started |

## Step 1: dataset
- 26 Nov 2026: no file or link arrived. None found in `Bezotron9000` or in a name search of the Desktop. Downloads was not checked.
- 26 Nov 2026: source is https://www.kaggle.com/datasets/hadikp/resume-data-pdf (Hadi K P, version 1, 2.39 GB, listed license MIT). Category folders of PDFs converted from a public Kaggle set of resume images; the page preview shows paired names such as `Accountant` and `Accountant resumes`. The original image source and its license are not named on the visible page.
- Because the PDFs come from images, plan on OCR through the `scan_ocr.py` cleanup steps (to be confirmed on the files).

## Step 2: checker
- Run from the project folder: `python resume_vision/inspect_dataset.py data/kaggle`
- Reads a .csv, .zip or folder. Prints counts only, no resume text.
- For PDFs: counts per category folder (groups simple spelling variants) and identical copies.
- Tested PDF counting on 5 made-up files as a zip and a folder: 2 categories, 2 extra copies, 1 file in two categories.
- Tested on a 12-row made-up table as a file, a zip and a folder: row, empty, duplicate, line-break and label counts matched. A missing path exits with status 1.

## Risks to settle with the data in hand
- Step 4: real resumes against template-made non-resumes would let the classifier separate them by writing style, so its accuracy would mislead.
- Step 6: `parse()` only finds headings on their own line. Text stored as one long line would give zero features.
- Step 7: a position category says which job a resume is for, not how good it is.
- Privacy: `data/` is listed in `.gitignore`; keep the dataset there so it is not committed.
