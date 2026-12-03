# Step log: switch training resumes from synthetic to Kaggle

Working rule: complicated tasks are done in small steps, and each step is documented here.

| Step | Task | Check before moving on | Status |
|---|---|---|---|
| 1 | Put the Kaggle dataset in `data/kaggle/` | file opens; source page and license noted | Done: `data/kaggle/archive.zip` in place |
| 2 | Inspect it (`resume_vision/inspect_dataset.py`) | text column, labels, duplicates, line breaks known | Done: 8,905 PDFs, no identical copies |
| 3 | Remove duplicates, split train / validation / test (`prepare_dataset.py`) | no duplicate appears in two splits | Done: 7,564 resumes kept (27 Nov 2026) |
| 4 | Choose "not resume" examples | both classes come from comparably real sources | Done: 2,913 pages kept (27 Nov 2026) |
| 5 | Train the classifier on Kaggle resumes | precision and recall on the test split and on webcam scans | Code installed; modern non-resumes added (27 Nov 2026). Full run on the Mac, test split and webcam scans pending |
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

### Full run on the Kaggle data (27 Nov 2026)
- 8,905 PDFs = 7,564 kept + 1,332 removed as similar text + 9 excluded (under 15 words).
- Split: 5,296 train / 1,134 validation / 1,134 test.
- All 7,564 kept files were read by OCR. Median 404 words, median confidence 90.9.
- Similarity of removed files to the kept file: under 0.6: 116 (linked through a chain); 0.6 to 0.7: 243; 0.7 to 0.8: 240; 0.8 to 0.9: 111; 0.9 and up: 622.
- No identical text (ignoring case and spacing) appears in two splits or in both sources.
- `review.csv`: 286 kept pairs, 126 across splits, 68 of those at 0.5 or higher. The 4 closest cross-split pairs share sample or template wording, so Kaggle test scores may be somewhat optimistic. Threshold left at 0.6.

## Step 4: not-resume pages
- 26 Nov 2026: https://huggingface.co/datasets/vaclavpechtor/rvl_cdip-small-200 downloaded to `data/other_docs/rvl_cdip_small/`: 3,200 TIFF pages, 16 folders of 200 (160 train, 40 validation each), one identical pair. The dataset page states no license and points to the RVL-CDIP site.
- `resume_vision/prepare_other_docs.py`: the `resume` folder is labelled 1, the other 15 folders 0. Pools the dataset's two folders and splits 70 / 15 / 15 per folder name. Source files are not moved.
- Images are enlarged to a 3300 px long side before OCR. On 16 sample pages this raised mean confidence from 65.1 to 75.4 and words read from 2,631 to 3,462.
- Test on 82 copied pages (80 distinct plus 1 planted copy and 1 planted wrong label): 63 kept + 1 duplicate + 18 excluded. 16 of the 20 `file_folder` pages had under 15 words.
- Run: `python resume_vision/prepare_other_docs.py data/other_docs/rvl_cdip_small` (add `--trial 40` first to time it).

### Full run on RVL-CDIP (27 Nov 2026)
- 3,200 pages = 2,913 kept + 13 duplicates + 274 excluded (all under 15 words; 150 of them `file_folder`).

| Label | Train | Validation | Test | Median words | Median OCR confidence |
|---|---|---|---|---|---|
| Resume | 138 | 30 | 30 | 328 | 90.8 |
| Not resume | 1,897 | 409 | 409 | 184 | 78.7 |

- Both sources together: train 5,434 resumes to 1,897 other pages (about 2.9 to 1); validation and test 1,164 to 409 each.

## Step 5: train the classifier
Decisions (27 Nov 2026): train on real data only; handle imbalance with class weights.

Changes in `resume_vision/judge.py`:
- `load_split` reads one split of `resumes.csv` and `other_docs.csv`. Training uses the train split plus `data/resume/*.txt` and `data/not_resume/*.txt`.
- Logistic regression uses `class_weight="balanced"`. Features and C=1.0 are unchanged.
- `action_for` holds the thresholds (leave at 0.35 or lower, trash at 0.65 or higher, otherwise retake).
- `report` prints decisions by source and writes `data/prepared/<split>_mistakes.csv`.
- New command `test`. The scorer is unchanged (synthetic data).

Run: `python resume_vision/judge.py train`, then `python resume_vision/judge.py test` once settings are final.

Validation result (run on a copy in a Linux workspace, scikit-learn 1.9.1; trained on 5,434 resumes and 1,897 other pages):

| Group | Pages | Trash | Retake | Leave |
|---|---|---|---|---|
| Resume, Kaggle | 1,134 | 1,070 | 44 | 20 |
| Resume, old scans | 30 | 24 | 0 | 6 |
| Not resume, old scans | 409 | 0 | 1 | 408 |

- All pages: precision 1.000, recall 0.940. Old scans only: precision 1.000, recall 0.800 (30 resumes).
- The test split was run once to check the command; its output was discarded unread.

Limits found:
- All real non-resume pages come from one old-scan collection. Words such as "tobacco", "smoking" and "cigarette" rank among the strongest "not resume" weights.
- Some OCR fragments ("ee", "aed", "pee") carry "resume" weight.
- Hand-written modern pages: a job description with Experience, Skills and Education headings scored 1.000 (trash), a cover letter 0.811 (trash), a course syllabus 0.611 (retake), a recipe 0.116 (leave). Four pages only.
- Needed before step 8: modern non-resume pages, especially job ads and cover letters, in training and in testing.

## Step 5b: modern non-resume pages
Downloaded to `data/other_docs/` (27 Nov 2026):

| Folder | Source | License | Contents |
|---|---|---|---|
| `job_ads` | https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english | MIT | 141,897 IT job descriptions, 2020 to 2023 |
| `cover_letters` | https://huggingface.co/datasets/ShashiVish/cover-letter-dataset | not stated | 1,162 letters, templated |
| `doclaynet_small` | https://huggingface.co/datasets/pierreguillou/DocLayNet-small | CDLA-Permissive-1.0 | 804 page images |

Run: `pip install -r requirements.txt`, then `python resume_vision/prepare_modern_docs.py data/other_docs` (`--preview 12` saves sample images; `--trial 30` times it).

Method (`resume_vision/prepare_modern_docs.py`):
- Job ads: 700 sampled, 80 to 600 words, no Cyrillic, one per company, drawn in turn from each job keyword.
- Cover letters: near-duplicates removed from the source text at 0.6 (1,162 to 731). All go to train.
- Job ads and letters are drawn on letter-size pages (random font and layout), given mild blur, noise, tilt and JPEG compression, then read by OCR. Contact lines use invented example.com addresses and 555 numbers.
- In 35% of job ads, requirement headings are renamed to "Skills", "Experience" or similar.
- DocLayNet: restored to the original page shape, read from the zip without extracting. Split by source document.
- Output: `data/prepared/modern_docs.csv` (all label 0). `judge.py` loads it if present; "old scans only" now means source `rvl_cdip`.

Full run in a Linux workspace (Linux fonts; Mac results will differ slightly):
- 2,235 pages = 2,211 kept + 1 duplicate + 23 excluded (under 15 words).
- Kept: job ads 489 / 105 / 105; cover letters 731 / 0 / 0; DocLayNet 528 / 103 / 103 (train / validation / test).
- Median OCR confidence: job ads 95.3, cover letters 95.4, DocLayNet 92.1.

Retrained (5,434 resumes, 3,645 other pages), validation:

| Group | Pages | Trash | Retake | Leave |
|---|---|---|---|---|
| Resume, Kaggle | 1,134 | 1,061 | 51 | 22 |
| Resume, old scans | 30 | 23 | 1 | 6 |
| Job ads | 105 | 2 | 11 | 92 |
| DocLayNet | 103 | 0 | 0 | 103 |
| Not resume, old scans | 409 | 1 | 0 | 408 |

- All pages: precision 0.997, recall 0.931.
- Four hand-written probe pages, before to after: job description with headings 1.000 to 0.985 (still trash); cover letter 0.811 to 0.073; syllabus 0.611 to 0.168; recipe 0.116 to 0.102.
- Cause of the remaining error: the section-count layout feature. Only 2 of 489 training job ads have 2 or more sections detected, against about 66% of Kaggle resumes.

Experiment, validation only, not installed:

| Layout features | Resume recall | Other pages trashed | Other pages held | Job description probe | Syllabus probe |
|---|---|---|---|---|---|
| Current (4) | 0.931 | 3 of 617 | 11 | 0.985 | 0.168 |
| Without section count | 0.932 | 2 of 617 | 12 | 0.223 | 0.379 |
| None | 0.942 | 2 of 617 | 23 | 0.214 | 0.455 |

The probes are no longer an independent check once used to choose settings. The test split has not been examined.

### Section count removed from the classifier (27 Nov 2026)
`layout_features` now returns email, phone and year-range columns only. `parse()` still counts sections for the scorer. Retrain before using any older `model.joblib`.

Validation in a Linux workspace, with modern pages:

| Group | Pages | Trash | Retake | Leave |
|---|---|---|---|---|
| Resume, Kaggle | 1,134 | 1,063 | 51 | 20 |
| Resume, old scans | 30 | 22 | 3 | 5 |
| Job ads | 105 | 1 | 10 | 94 |
| DocLayNet | 103 | 0 | 1 | 102 |
| Not resume, old scans | 409 | 1 | 1 | 407 |

- All pages: precision 0.998, recall 0.932.
- Probes: job description 0.223 (leave), cover letter 0.141 (leave), syllabus 0.379 (retake), recipe 0.169 (leave).

## Step 5c: three-way sort (27 Nov 2026)
Correction: the section-count change above did not reach the Mac copy of `judge.py` when first installed. It is included in this update (file checked by checksum).

Decisions: CS means any computer science resume, student or professional. A model decides resume or not; text rules decide CS. CS resumes go to the trash, other resumes to a second pile.

| Classifier probability | CS rules | Action | `kind` |
|---|---|---|---|
| 0.35 or lower | any | `leave` | `not_resume` |
| between 0.35 and 0.65 | any | `retake` | none |
| 0.65 or higher | CS | `trash` | `cs_resume` |
| 0.65 or higher | not CS | `set_aside` | `other_resume` |

`is_cs(text)` is true if any one holds:
1. A computing field is named (computer science, computer engineering, software engineering, comp sci, computer applications, BCA, MCA).
2. A software job title starts in the first 300 characters.
3. Software job titles appear at least twice.

Skills alone or an IT degree alone do not count. The classifier was not changed by this step.

CS rules checked against Kaggle job folders (rough labels). The rules were written using the train split; validation was not used to change them.

| Split | Software folders flagged CS | Non-computing folders flagged CS | All resumes flagged CS |
|---|---|---|---|
| Train | 420 of 571 (73.6%) | 16 of 2,396 (0.7%) | 1,045 of 5,296 |
| Validation | 92 of 122 (75.4%) | 6 of 512 (1.2%) | 225 of 1,134 |

Validation, full pipeline (Linux workspace):

| Group | Pages | Trash | Set aside | Retake | Leave |
|---|---|---|---|---|---|
| Resume, Kaggle | 1,134 | 215 | 848 | 51 | 20 |
| Resume, old scans | 30 | 0 | 22 | 3 | 5 |
| Job ads | 105 | 1 | 0 | 10 | 94 |
| DocLayNet | 103 | 0 | 0 | 1 | 102 |
| Not resume, old scans | 409 | 0 | 1 | 1 | 407 |

- Resume or not: precision 0.998, recall 0.932.
- Software folders, called resumes only: 86 of 111 trashed (77.5%). Of the 25 set aside, a keyword count suggests about 17 are teacher, sales or similar resumes filed in the wrong folder, and about 8 are real tech resumes the rules miss (unlisted titles, damaged OCR).
- Non-computing folders: 6 of 478 trashed. All 6 name computer science or computer engineering on the page.
- Mistakes are listed in `data/prepared/validation_mistakes.csv` (now with a `cs_rule` column).
- The arm needs a second drop spot for `set_aside`. No arm code reads these actions yet.

### Mac run (27 Nov 2026)
Reported from the Mac after `pip install -r requirements.txt` added pandas and pyarrow.

- Modern pages: 2,235 = 2,212 kept + 1 duplicate + 22 excluded (under 15 words). Median OCR confidence: cover letters 95.4, job ads 95.3, DocLayNet 92.1.
- Training pages: 5,434 resumes, 3,646 other.
- Validation: precision 0.998, recall 0.931, 2 of 617 non-resumes called resumes. Job ads: 1 trash, 11 retake, 93 leave.
- CS rules: 86 of 111 software-folder resumes trashed (77.5%); 6 of 477 non-computing (1.3%).
- Cover letters are training-only, so validation does not measure them.

## Step 5d: new score, new CS check, three bins (27 Nov 2026)
Decisions: rate education 1-10, work experience 1-10 and projects 1-8 against computer science; years do not count; a missing part scores 0; only CS resumes are scored. CS if either a computing degree or a computing role in past work.

| Classifier probability | CS check | Action |
|---|---|---|
| 0.35 or lower | any | `non_resume_bin` |
| between 0.35 and 0.65 | any | `retake` |
| 0.65 or higher | CS | `cs_bin` |
| 0.65 or higher | not CS | `non_cs_bin` |

Score (rules, no trained model; synthetic scorer removed, `synth.py` no longer imported):
- Education: field (computing 7, related 4, other 1) plus level (associate or unspecified 0, bachelor 1, master 2, doctorate 3). School named but no degree found: 1.
- Experience: 1, plus 2 per distinct computing role (max 2), plus 1 per 2 distinct tech terms (max 4), plus 1 for a percentage result.
- Projects: 1, plus 1 per distinct tech term (max 5), plus 1 for a percentage, plus 1 for a link or release.
- Total = points / 28 x 100. `score` and the rejection message use it.

The classifier is unchanged, so an existing `model.joblib` still loads.

Choosing the role rule (train split, Kaggle resumes flagged CS):

| Rule | Software folders (571) | Non-computing folders (2,396) |
|---|---|---|
| Computing degree or role title (used) | 75.5% | 3.1% |
| Also any mention of "software" in experience | 77.2% | 14.9% |

Rules were developed on the train split. Validation, full pipeline (Linux workspace):

| Group | Pages | cs_bin | non_cs_bin | Retake | non_resume_bin |
|---|---|---|---|---|---|
| Resume, Kaggle | 1,134 | 308 | 755 | 51 | 20 |
| Resume, old scans | 30 | 0 | 22 | 3 | 5 |
| Job ads | 105 | 0 | 1 | 10 | 94 |
| DocLayNet | 103 | 0 | 0 | 1 | 102 |
| Not resume, old scans | 409 | 0 | 1 | 1 | 407 |

- Resume or not: precision 0.998, recall 0.932.
- CS check on recognized resumes: software folders 93 of 111 (83.8%, was 77.5%); non-computing folders 23 of 478 (4.8%, was 1.3%). Of the 23, 11 have a computing degree found and 12 a role only.
- 308 resumes scored: median 35.7; no projects found on 95.1%, education 0 on 9.1%, experience 0 on 2.6%. Without a projects section the most a resume can score is 71.4.
- A short hand-written new-graduate resume got probability 0.562 (retake).
- Not checked: whether the part ratings agree with a person's ratings.

## Step 5e: technical skills in the CS check, new weighting (27 Nov 2026)
Decisions: 5 or more different technical terms anywhere on the page also marks a resume as CS. With no projects section, experience takes the 8 project points (experience 18, education 10).

Experiment, Kaggle resumes flagged CS (all resumes in the folders, before the classifier):

| Rule | Train software | Train non-computing | Val. software | Val. non-computing |
|---|---|---|---|---|
| Degree or role (step 5d) | 75.5% | 3.1% | 79.5% | 4.7% |
| Or 5+ terms in skills section | 76.9% | 3.2% | 80.3% | 4.7% |
| Or 5+ terms anywhere (used) | 80.7% | 3.4% | 83.6% | 4.7% |
| 5+ terms anywhere, alone | 59.2% | 0.4% | 68.0% | 0.4% |

The threshold was picked from train and validation results, so the test split is the independent check.

Validation, full pipeline (Linux workspace):
- Resume, Kaggle (1,134): 320 cs_bin, 743 non_cs_bin, 51 retake, 20 non_resume_bin. Resume-or-not results unchanged.
- Recognized resumes: software folders 96 of 111 to cs_bin (86.5%); non-computing 23 of 478 (4.8%).
- 320 scored: median 47.9, 10th to 90th percentile 26.4 to 76.4, maximum 96.4, 12 at 90 or above ("Overqualified"). No projects section on 94%.
- A missing projects section is no longer given as a rejection reason.

## Step 5f: live camera sorting (27 Nov 2026)

Goal: classify pages live from a camera, without corner calibration. Chosen: read automatically once a page is
still; find the page anywhere in view. Script: `resume_vision/live_scan.py`. `judge.py` and `scan_ocr.py` are unchanged.

### Run (Mac)
1. `cd ~/Desktop/Robot_arm/Bezotron9000` and `source .venv/bin/activate`
2. `python resume_vision/live_scan.py --list` prints the camera numbers that deliver frames.
3. `python resume_vision/live_scan.py --camera N` opens the preview. q or Esc quits, r reads again.

Options: `--text` also prints the text read; `--video FILE` uses a recording; `--no-window` hides the preview;
`--width`/`--height` request a frame size (default 3840x2160; the size obtained is printed at start).

### Flow per frame
find the page, track it, wait 1 s of stillness, take the sharpest frame, then (background thread) flatten the
perspective, OCR, and `judge.judge()`. The preview shows the bin, reason, word count, OCR confidence and approximate dpi.

### Methods
| Method | What it does | Technical detail |
|---|---|---|
| `find_page` | Locates the page corners | 800 px copy; Otsu bright mask and Canny edges; 4-corner convex hull, 4% to 95% of frame, contour fills 85% of hull, side ratio at most 2.2; paper-bright candidates first, then largest |
| `order_corners`, `side_lengths`, `align_corners` | Consistent corner numbering | Sort by angle; match the earlier numbering so pages near 45 degrees stay stable |
| `warp_page`, `page_image` | Flat upright page | Perspective transform; portrait; long side 3300 px; 0.8% inset |
| `read_page` | Text to bin | `flatten`, `deskew`, `ocr`; tries 180 degrees if confidence is under 75 or words under 15; unreadable if confidence under 70 or words under 15 |
| `thumbnail`, `same_page` | Notices a changed page | 192x256 detail image; best correlation within 6 px, threshold 0.6; blank surfaces handled separately |
| `Tracker` | searching, settling, reading, shown | Still: corners move under 1.2% of diagonal for 1 s; re-read after 3 differing frames; lost after 0.7 s; stale results dropped |
| `OpenCVSource` | Webcam, iPhone on Mac, video file | MJPG, requested size, falls back to default size |
| `PiCameraSource` | Pi camera module (`--camera picam`) | picamera2, continuous autofocus if offered. Untested |
| `draw`, `list_cameras`, `main` | Preview, camera list, loop | One worker thread; one JSON line per accepted result |

### Tests (Linux workspace, 2 cores; synthetic 1920x1080 footage, not a real camera)
- Page detection, still pages on dark, wood-grain and gray tables: 336 frames each, none missed or wrong; empty table never detected as a page (0 of 12 each).
- Videos on dark, wood, gray and light tables: 7 text pages per table (CS, nurse, recipe swapped in place, upside down, sideways, 45 degrees, CS again) all got the expected bin.
- Time to read: 1.5 to 2.0 s per page, 3.1 to 3.6 s upside down. Detection per frame: 11 ms at 1080p, 23 ms at 4K.
- Real-time playback with background reading: 6 of 7. The upside-down page left before its reading finished (3 s on screen).
- Page size in these tests was about 82 dpi with clean rendered text. Real camera images are likely harder.
- Found and fixed: a recipe swapped in place of a resume went unnoticed (old brightness-difference test); wood grain sometimes produced a large false outline.

### Known limits
- Dark book cover with large white title: RETAKE (0 to 4 words) on wood, gray and light tables; not detected on the dark table. Pages under 15 words never reach the non-resume bin.
- Two nearly identical resumes swapped with no gap are not re-read (correlation 0.92). Remove the page briefly or press r.
- Needs a contrasting background; a covered edge or a page leaving the view can stop detection.
- Not tested: real camera, preview window on screen, Pi hardware.

### Porting to the Pi
- USB webcam: same OpenCV source; the camera number may differ.
- Pi camera module: `--camera picam`.
- Install Tesseract on the Pi; use the scikit-learn version that saved `model.joblib` (or retrain there). Pi reading speed is unmeasured.

## Step 5g: less strict stillness check (2 Dec 2026)

Problem reported: with a phone as camera, the preview often stayed on "Hold still". Change in
`live_scan.py` only. This replaces the Tracker timing and tolerance figures in step 5f. Not tested.

| Change | Detail |
|---|---|
| Movement reference | Measured from the last steady frame, not from where the timer started |
| Brief jumps | Timer restarts only after `MOVE_FRAMES` = 3 moving frames in a row; those frames are never read |
| Settings | `MOVE_TOL` 0.012 to 0.02, `STILL_SECONDS` 1.0 to 0.5 |
| Reading and shown | Reference follows slow drift; jump limit is 3 x `MOVE_TOL` (now 6%, was 3.6%) |
| Preview | Shows movement against the limit, percent steady, or "page outline lost" |

Previous version: `resume_vision/live_scan.py.bak`.

## Risks to settle with the data in hand
- Step 4: real resumes against template-made non-resumes would let the classifier separate them by writing style, so its accuracy would mislead.
- Step 6: `parse()` only finds headings on their own line. Text stored as one long line would give zero features.
- Step 7: a position category says which job a resume is for, not how good it is.
- Privacy: `data/` is listed in `.gitignore`; keep the dataset there so it is not committed.
