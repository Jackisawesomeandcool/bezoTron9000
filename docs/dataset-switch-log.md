# Step log: switch training resumes from synthetic to Kaggle

Working rule: complicated tasks are done in small steps, and each step is documented here.

| Step | Task | Check before moving on | Status |
|---|---|---|---|
| 1 | Put the Kaggle dataset in `data/kaggle/` | file opens; source page and license noted | Identified; waiting for the download |
| 2 | Inspect it (`resume_vision/inspect_dataset.py`) | text column, labels, duplicates, line breaks known | Checker written (CSV and PDF folders), tested on made-up data |
| 3 | Remove duplicates, split train / validation / test (`prepare_dataset.py`) | no duplicate appears in two splits | Written, tested on made-up PDFs; waiting for the data |
| 4 | Choose "not resume" examples | both classes come from comparably real sources | Not started |
| 5 | Train the classifier on Kaggle resumes | precision and recall on the test split and on webcam scans | Not started |
| 6 | Adapt `parse()` to real section headings | spot check features on 20 resumes | Not started |
| 7 | Redefine the scoring target | target written down | Not started |
| 8 | Retrain, test the whole chain, record results | resumes end in `trash`, other pages in `leave` | Not started |

## Step 1: dataset
- 26 Nov 2026: no file or link arrived. None found in `Bezotron9000` or in a name search of the Desktop. Downloads was not checked.
- 26 Nov 2026: source is https://www.kaggle.com/datasets/hadikp/resume-data-pdf (Hadi K P, version 1, 2.39 GB, listed license MIT). Category folders of PDFs converted from a public Kaggle set of resume images; the page preview shows paired names such as `Accountant` and `Accountant resumes`. The original image source and its license are not named on the visible page.
- Because the PDFs come from images, plan on OCR (to be confirmed on the files).
- 26 Nov 2026: `data/kaggle/` created; still empty.

## Step 2: checker
- Run from the project folder: `python resume_vision/inspect_dataset.py data/kaggle`
- Reads a .csv, .zip or folder. Prints counts only, no resume text.
- For PDFs: counts per category folder (groups simple spelling variants) and identical copies.
- Tested PDF counting on 5 made-up files as a zip and a folder: 2 categories, 2 extra copies, 1 file in two categories.
- Tested on a 12-row made-up table as a file, a zip and a folder: row, empty, duplicate, line-break and label counts matched. A missing path exits with status 1.

## Step 3: remove duplicates and split
Decisions (26 Nov 2026): remove all duplicates; keep non-technical resumes. No category is dropped or capped.

Run from the project folder:
1. `python resume_vision/prepare_dataset.py data/kaggle --trial 50` (measures seconds per file)
2. `python resume_vision/prepare_dataset.py data/kaggle` (can be stopped and rerun; extracted text is cached)

Method:
1. Group byte-identical files.
2. Read each distinct file: text layer if it has at least 15 words, otherwise OCR (`scan_ocr.ocr`, page long side 3300 px, first 3 pages). Webcam cleanup is not applied.
3. Exclude unreadable files and files under 15 words.
4. Compare text as sets of 3-word fragments (Jaccard similarity). Files at 0.6 or higher are grouped; one is kept (highest OCR confidence, then most words). Grouping is transitive.
5. Split each category about 70 / 15 / 15 with a fixed seed. Categories with 3 or fewer resumes go to train.

Output in `data/prepared/` (ignored by git): `resumes.csv`, `duplicates.csv`, `excluded.csv`, `review.csv` (kept pairs from 0.4 to 0.6).

Test on made-up files (26 Nov 2026): 120 distinct synthetic resumes, 54 planted copies, 1 blank page, 1 damaged file = 176 PDFs.
- Result: 120 kept + 12 identical copies + 42 similar text + 2 excluded = 176. No copy remained and no distinct resume was removed.
- Split: 84 / 18 / 18. Highest similarity between files in different splits: 0.188.

| Pair type | Pairs | Lowest similarity | Highest similarity |
|---|---|---|---|
| Same resume, low resolution and heavy compression | 12 | 0.707 | |
| Same resume, tilted 0.7 degrees | 6 | 0.885 | |
| Same resume, text PDF against image PDF | 12 | 0.899 | |
| Different resumes | 14,997 | | 0.224 |

- The fast pair search matched a compare-everything search, including 3,000 random cases.
- Rerun and resume after a cut-off cache file gave identical outputs.

Limits:
- A copy whose OCR text differs a lot, or a heavily rewritten resume from the same person, can fall below 0.6 and survive.
- Different people using the same template text could be merged. Read `duplicates.csv` and `review.csv` on the real data before accepting 0.6.
- Real resumes are longer and more varied than the test files, so these similarity values may not carry over.

## Risks to settle with the data in hand
- Step 4: real resumes against template-made non-resumes would let the classifier separate them by writing style, so its accuracy would mislead.
- Step 6: `parse()` only finds headings on their own line. Text stored as one long line would give zero features.
- Step 7: a position category says which job a resume is for, not how good it is.
- Privacy: `data/` is listed in `.gitignore`; keep the dataset there so it is not committed.
