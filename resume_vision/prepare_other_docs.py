"""
Prepare the RVL-CDIP pages: label them, OCR them, remove duplicates and split them into
train / validation / test sets. The downloaded files are only read; nothing is moved.

Usage (from the project folder):
    python resume_vision/prepare_other_docs.py data/other_docs/rvl_cdip_small --trial 40
    python resume_vision/prepare_other_docs.py data/other_docs/rvl_cdip_small

A page is labelled 1 (resume) if its folder is named "resume", otherwise 0. The dataset's
own train/ and validation/ folders are pooled and split again, 70 / 15 / 15 within each
folder name, so these pages are split the same way as the Kaggle resumes.

Outputs, in data/prepared/ (ignored by git):
    other_docs.csv             one row per kept page, with label and split
    other_docs_duplicates.csv  removed pages and the page kept in place of each
    other_docs_excluded.csv    pages that were left out, and why
    other_docs_cache.jsonl     OCR text, so an interrupted run resumes where it stopped
"""
import argparse, hashlib, json, os, random, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from prepare_dataset import (MIN_WORDS, RENDER_PIXELS, group, jaccard, load_cache, shingles,
                             similar_pairs, split, write_csv)
from scan_ocr import ocr

SOURCE = "rvl_cdip"
RESUME_FOLDER = "resume"
CACHE_VERSION = 1       # stored as "pages" in the cache; each image is a single page


def list_pages(root):
    """
    Find every TIFF page below a folder.

    Hidden folders (such as the .cache folder left by the download tool) are skipped.

    Args:
        root: pathlib.Path of the downloaded dataset.

    Returns:
        Sorted list of pathlib.Path.
    """
    return sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in (".tif", ".tiff")
                  and not any(part.startswith(".") for part in p.relative_to(root).parts))


def read_page(path):
    """
    OCR one page image.

    The image is read as grayscale and resized (bicubic) so its long side is RENDER_PIXELS
    pixels, the size prepare_dataset.py renders PDF pages at, then passed to scan_ocr.ocr
    as 300 dpi. The webcam corrections (flatten, deskew) are not applied.

    Args:
        path: image file.

    Returns:
        Dict with text (str), words (int) and confidence (mean OCR confidence, 0-100).

    Raises:
        ValueError if the file cannot be decoded; Tesseract errors are passed on.
    """
    gray = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("image could not be decoded")
    scale = RENDER_PIXELS / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    text, confidence, _ = ocr(gray, 300)
    return {"text": text, "words": len(text.split()), "confidence": round(confidence, 1)}


def work(sha, path):
    """
    Process-pool wrapper around read_page() that reports errors instead of raising them.

    Args:
        sha: SHA-256 hex digest identifying the file.
        path: image file.

    Returns:
        The read_page() dict plus sha and pages, or {sha, pages, error} on failure.
    """
    try:
        return {"sha": sha, "pages": CACHE_VERSION, **read_page(path)}
    except Exception as e:
        return {"sha": sha, "pages": CACHE_VERSION, "error": f"{type(e).__name__}: {e}"[:200]}


def read_all(todo, cache, cache_path, workers):
    """
    OCR the listed pages in parallel and append each result to the cache.

    Successful results are written and flushed as they finish. Failed pages are not
    cached, so they are retried on the next run. Progress is printed every 100 pages.

    Args:
        todo: list of (sha, path) tuples.
        cache: dict from load_cache(); updated in place.
        cache_path: JSON-lines file to append to.
        workers: number of worker processes.

    Returns:
        Dict mapping sha to error message for pages that failed.
    """
    errors, start = {}, time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool, \
            cache_path.open("a", encoding="utf-8") as out:
        futures = [pool.submit(work, sha, str(path)) for sha, path in todo]
        for done, future in enumerate(as_completed(futures), 1):
            record = future.result()
            if "error" in record:
                errors[record["sha"]] = record["error"]
            else:
                cache[record["sha"]] = record
                out.write(json.dumps(record) + "\n")
                out.flush()
            if done % 100 == 0:
                print(f"  {done}/{len(todo)} pages, {time.time() - start:.0f} s", flush=True)
    return errors


def label_of(path):
    """
    Label a page from its folder name.

    Args:
        path: pathlib.Path of the page.

    Returns:
        1 if the parent folder is RESUME_FOLDER, otherwise 0.
    """
    return int(path.parent.name == RESUME_FOLDER)


def main():
    """
    Command-line entry point.

    1. List pages and group byte-identical files by SHA-256.
    2. OCR each distinct file, reusing the cache.
    3. Exclude files that carry both labels, fail to read or have fewer than MIN_WORDS
       words (judge.py asks for a retake on such pages, so they never reach the model).
    4. Group pages whose text similarity is at least --threshold. A group containing both
       labels is excluded; otherwise the page with the highest OCR confidence (then most
       words, then first path) is kept.
    5. Split the kept pages with prepare_dataset.split and write the CSV files.

    With --trial N, only steps 1 and 2 run, on N random uncached pages, and the time for
    the remaining pages is estimated.

    Exit status: 0 on success, 1 if the folder is missing, holds no TIFF files, has no
    "resume" folder or Tesseract is not installed.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="folder of the downloaded dataset")
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--threshold", type=float, default=0.6, help="text similarity counted as a duplicate")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trial", type=int, help="process this many pages, report timing and stop")
    a = p.parse_args()

    if not a.input.is_dir():
        sys.exit(f"Folder not found: {a.input}")
    pages = list_pages(a.input)
    if not pages:
        sys.exit(f"No TIFF files found in {a.input}")
    if not any(label_of(x) for x in pages):
        sys.exit(f'No folder named "{RESUME_FOLDER}" found: check the input path')
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        sys.exit("Tesseract is not installed (macOS: brew install tesseract)")
    os.environ["OMP_THREAD_LIMIT"] = "1"     # one thread per Tesseract; workers give parallelism

    copies = defaultdict(list)
    for path in pages:
        copies[hashlib.sha256(path.read_bytes()).hexdigest()].append(path)
    print(f"pages: {len(pages)}  distinct files: {len(copies)}", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    cache_path = a.out / "other_docs_cache.jsonl"
    cache = load_cache(cache_path, CACHE_VERSION)
    todo = [(s, copies[s][0]) for s in sorted(copies) if s not in cache]
    print(f"already read: {len(copies) - len(todo)}  to read: {len(todo)}", flush=True)

    if a.trial:
        sample = random.Random(a.seed).sample(todo, min(a.trial, len(todo)))
        start = time.time()
        errors = read_all(sample, cache, cache_path, a.workers)
        if sample:
            rate = (time.time() - start) / len(sample)
            left = len(todo) - len(sample)
            print(f"trial: {len(sample)} pages, {len(errors)} failed, {rate:.2f} s per page "
                  f"with {a.workers} workers")
            print(f"estimate for the remaining {left}: {left * rate / 60:.0f} min")
        return

    errors = read_all(todo, cache, cache_path, a.workers)

    excluded, sets = [], {}      # excluded: (path, reason); sets: sha -> text fragments
    for sha, paths in sorted(copies.items()):
        record = cache.get(sha)
        if len({label_of(x) for x in paths}) > 1:
            reason = "identical file under both labels"
        elif record is None:
            reason = errors.get(sha, "not read")
        elif record["words"] < MIN_WORDS or not shingles(record["text"]):
            reason = f"fewer than {MIN_WORDS} words"
        else:
            sets[sha] = shingles(record["text"])
            continue
        excluded += [(x, reason) for x in paths]

    print(f"comparing text of {len(sets)} pages", flush=True)
    pairs = similar_pairs(sets, a.threshold)
    kept, duplicates = [], []
    for members in group(sets, pairs):
        if len({label_of(copies[s][0]) for s in members}) > 1:
            excluded += [(x, "similar text under both labels") for s in members for x in copies[s]]
            continue
        best = min(members, key=lambda s: (-cache[s]["confidence"], -cache[s]["words"], copies[s][0]))
        kept.append(best)
        for sha in members:
            for i, path in enumerate(copies[sha]):
                if sha == best and i == 0:
                    continue
                reason = "identical file" if i else "similar text"
                similarity = 1.0 if sha == best else jaccard(sets[sha], sets[best])
                duplicates.append([path.as_posix(), copies[best][0].as_posix(), reason,
                                   f"{similarity:.3f}"])

    assignment = split({s: copies[s][0].parent.name for s in kept}, a.seed)
    write_csv(a.out / "other_docs.csv",
              ["id", "split", "label", "category", "source", "file", "words", "confidence", "text"],
              [[s[:16], assignment[s], label_of(copies[s][0]), copies[s][0].parent.name, SOURCE,
                copies[s][0].as_posix(), cache[s]["words"], cache[s]["confidence"], cache[s]["text"]]
               for s in sorted(kept)])
    write_csv(a.out / "other_docs_duplicates.csv",
              ["removed_file", "duplicate_of", "reason", "similarity"], sorted(duplicates))
    write_csv(a.out / "other_docs_excluded.csv", ["file", "reason"],
              sorted([x.as_posix(), why] for x, why in excluded))

    print(f"\n{len(pages)} pages = {len(kept)} kept + {len(duplicates)} duplicates + "
          f"{len(excluded)} excluded")
    assert len(pages) == len(kept) + len(duplicates) + len(excluded), "page counts do not add up"
    table = Counter((copies[s][0].parent.name, assignment[s]) for s in kept)
    names = ("train", "validation", "test")
    print(f"\n{'folder':24s}" + "".join(f"{n:>12s}" for n in names) + f"{'left out':>10s}")
    for category in sorted({x.parent.name for x in pages}):
        total = sum(x.parent.name == category for x in pages)
        used = sum(table[category, n] for n in names)
        print(f"{category:24s}" + "".join(f"{table[category, n]:12d}" for n in names)
              + f"{total - used:10d}")
    for label, title in ((1, "resume"), (0, "not resume")):
        counts = Counter(assignment[s] for s in kept if label_of(copies[s][0]) == label)
        print(f"{title}: " + ", ".join(f"{n} {counts[n]}" for n in names))
    print(f"wrote {a.out}/other_docs.csv, other_docs_duplicates.csv, other_docs_excluded.csv")


if __name__ == "__main__":
    main()
