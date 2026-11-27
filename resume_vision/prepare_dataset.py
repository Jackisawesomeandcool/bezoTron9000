"""
Step 3 of the dataset switch: read every resume PDF, remove duplicates and split the rest
into train / validation / test sets. All job categories are kept.

Usage:
    python resume_vision/prepare_dataset.py data/kaggle --trial 50   # time a sample first
    python resume_vision/prepare_dataset.py data/kaggle              # full run

Outputs, in data/prepared/ (these contain resume text and are ignored by git):
    resumes.csv     one row per kept resume, with its split
    duplicates.csv  removed files and the file kept in place of each
    review.csv      kept pairs just below the similarity threshold
    excluded.csv    files that could not be read
    ocr_cache.jsonl extracted text, so an interrupted run resumes where it stopped
"""
import argparse, csv, hashlib, json, math, os, random, re, sys, time, zipfile
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pypdfium2 as pdfium
import pytesseract

from inspect_dataset import category_key
from scan_ocr import ocr

MIN_WORDS = 15          # same floor as scan_ocr.py
RENDER_PIXELS = 3300    # long side of a rendered page: 11 in at 300 dpi
SHINGLE = 3             # words per overlapping text fragment


def list_pdfs(path):
    """
    Find every PDF in a zip archive, a folder or a single file.

    Zip entries are listed from the archive index and are not extracted to disk. Folders are
    searched recursively. If a folder contains zip files, their PDFs are included as well.
    macOS metadata entries (__MACOSX folders and names starting with "._") are skipped.

    Args:
        path: pathlib.Path to a .zip, .pdf or directory.

    Returns:
        List of (name, source) tuples sorted by name. name is the path used for reports and
        category lookup. source is (zip_path, entry_name) for archive entries, or
        (file_path, None) for files on disk.
    """
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    found = []
    for f in files:
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                found += [(n, (str(f), n)) for n in z.namelist() if n.lower().endswith(".pdf")]
        elif f.suffix.lower() == ".pdf":
            found.append((str(f), (str(f), None)))
    return sorted((n, s) for n, s in found
                  if "__MACOSX" not in n and not Path(n).name.startswith("._"))


def read_bytes(source, archives):
    """
    Load the raw bytes of one PDF.

    Args:
        source: (path, entry_name) tuple from list_pdfs.
        archives: dict used to keep each zip file open between calls; filled as needed.

    Returns:
        The file content as bytes.
    """
    path, entry = source
    if entry is None:
        return Path(path).read_bytes()
    if path not in archives:
        archives[path] = zipfile.ZipFile(path)
    return archives[path].read(entry)


def extract(data, max_pages):
    """
    Get the text of a PDF, using OCR only where a page has no usable text layer.

    For each of the first `max_pages` pages: if the embedded text layer has at least
    MIN_WORDS words it is used directly. Otherwise the page is rendered in grayscale so its
    long side is RENDER_PIXELS pixels and passed to scan_ocr.ocr with 300 dpi. The webcam
    corrections (flatten, deskew) are not applied, because these pages are digital images.

    Args:
        data: PDF file content.
        max_pages: number of pages to read from the start of the file.

    Returns:
        Dict with text (str), words (int), confidence (mean OCR confidence weighted by word
        count, or None if no page needed OCR) and method ("text", "ocr" or "mixed").

    Raises:
        Whatever pypdfium2 or pytesseract raise for a damaged file or failed OCR.
    """
    texts, methods, conf_sum, conf_words = [], set(), 0.0, 0
    pdf = pdfium.PdfDocument(data)
    try:
        for i in range(min(len(pdf), max_pages)):
            page = pdf[i]
            layer = page.get_textpage().get_text_range().replace("\r", "")
            if len(layer.split()) >= MIN_WORDS:
                texts.append(layer)
                methods.add("text")
                continue
            width, height = page.get_size()
            image = page.render(scale=RENDER_PIXELS / max(width, height), grayscale=True).to_numpy()
            if image.ndim == 3:
                image = image[:, :, 0]
            text, conf, n = ocr(image, 300)
            texts.append(text)
            methods.add("ocr")
            conf_sum += conf * n
            conf_words += n
    finally:
        pdf.close()
    text = "\n".join(texts)
    return {"text": text, "words": len(text.split()),
            "confidence": round(conf_sum / conf_words, 1) if conf_words else None,
            "method": methods.pop() if len(methods) == 1 else "mixed" if methods else "empty"}


def work(sha, data, max_pages):
    """
    Process-pool wrapper around extract() that reports errors instead of raising them.

    Args:
        sha: SHA-256 hex digest identifying the file.
        data: PDF file content.
        max_pages: page limit passed to extract().

    Returns:
        The extract() dict plus sha and pages, or {sha, pages, error} on failure.
    """
    try:
        return {"sha": sha, "pages": max_pages, **extract(data, max_pages)}
    except Exception as e:
        return {"sha": sha, "pages": max_pages, "error": f"{type(e).__name__}: {e}"[:200]}


def load_cache(path, max_pages):
    """
    Read previously extracted text.

    Lines that are not complete JSON (for example from an interrupted write) are ignored,
    as are records made with a different page limit. If the file does not end in a newline,
    one is appended so the next record starts on its own line.

    Args:
        path: JSON-lines cache file; may not exist.
        max_pages: page limit of the current run.

    Returns:
        Dict mapping sha to record.
    """
    cache = {}
    if not path.exists():
        return cache
    content = path.read_text(encoding="utf-8")
    for line in content.split("\n"):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("pages") == max_pages:
            cache[record["sha"]] = record
    if content and not content.endswith("\n"):
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
    return cache


def extract_all(todo, cache, cache_path, max_pages, workers):
    """
    Extract text for the listed files in parallel and append each result to the cache.

    At most 2 * workers files are held in memory at once. Successful results are written
    and flushed as soon as they finish. Failed files are returned but not cached, so they
    are retried on the next run. Progress and elapsed time are printed every 100 files.

    Args:
        todo: list of (sha, source) tuples still to be processed.
        cache: dict from load_cache(); updated in place.
        cache_path: JSON-lines file to append to.
        max_pages: page limit passed to extract().
        workers: number of worker processes.

    Returns:
        Dict mapping sha to error message for files that failed.
    """
    errors, archives, pending = {}, {}, set()
    queue, done_count, start = iter(todo), 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool, \
            cache_path.open("a", encoding="utf-8") as out:
        while True:
            while len(pending) < 2 * workers:
                item = next(queue, None)
                if item is None:
                    break
                sha, source = item
                pending.add(pool.submit(work, sha, read_bytes(source, archives), max_pages))
            if not pending:
                return errors
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                record = future.result()
                if "error" in record:
                    errors[record["sha"]] = record["error"]
                else:
                    cache[record["sha"]] = record
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                done_count += 1
                if done_count % 100 == 0:
                    print(f"  {done_count}/{len(todo)} files, {time.time() - start:.0f} s", flush=True)


def shingles(text):
    """
    Turn text into a set of overlapping word fragments for comparison.

    The text is lower-cased and reduced to runs of letters and digits, so punctuation, line
    breaks and spacing do not affect the result. Every run of SHINGLE consecutive words
    becomes one element.

    Args:
        text: resume text.

    Returns:
        Set of strings.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def jaccard(a, b):
    """
    Jaccard similarity of two sets: shared elements divided by all distinct elements.

    Args:
        a, b: sets.

    Returns:
        Float from 0.0 to 1.0; 0.0 if both sets are empty.
    """
    shared = len(a & b)
    return shared / (len(a) + len(b) - shared) if a or b else 0.0


def similar_pairs(sets, threshold):
    """
    Find every pair of sets with Jaccard similarity of at least `threshold`.

    Uses prefix filtering, which returns the same pairs as comparing everything with
    everything but skips most comparisons. Elements are ordered from rarest to most common.
    Two sets can only reach the threshold if they share an element among the first
    n - ceil(threshold * n) + 1 elements of each, so only those are indexed. Sets are
    visited from smallest to largest, and candidates smaller than threshold * n are skipped.

    Args:
        sets: dict mapping key to a non-empty set of strings.
        threshold: minimum similarity, greater than 0 and at most 1.

    Returns:
        List of (key_a, key_b, similarity).
    """
    frequency = Counter(x for s in sets.values() for x in s)
    index, pairs = defaultdict(list), []
    for key in sorted(sets, key=lambda k: (len(sets[k]), k)):
        s = sets[key]
        n = len(s)
        smallest = threshold * n - 1e-9          # tolerance for floating point error
        prefix = sorted(s, key=lambda x: (frequency[x], x))[:n - math.ceil(smallest) + 1]
        candidates = {other for x in prefix for other in index.get(x, ())}
        for other in sorted(candidates):
            if len(sets[other]) >= smallest:
                similarity = jaccard(s, sets[other])
                if similarity >= threshold - 1e-9:
                    pairs.append((other, key, similarity))
        for x in prefix:
            index[x].append(key)
    return pairs


def group(keys, pairs):
    """
    Merge matching pairs into groups (union-find).

    Grouping is transitive: if A matches B and B matches C, all three share a group even
    when A and C are below the threshold.

    Args:
        keys: all item keys.
        pairs: iterable of (key_a, key_b, similarity) that belong together.

    Returns:
        List of groups, each a sorted list of keys. Unmatched keys form groups of one.
    """
    parent = {k: k for k in keys}

    def find(k):
        """
        Return the representative key of the group containing k, shortening the path.

        Args:
            k: item key.

        Returns:
            Root key of the group.
        """
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b, _ in pairs:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for k in sorted(parent):
        groups[find(k)].append(k)
    return list(groups.values())


def split(items, seed, val_share=0.15, test_share=0.15):
    """
    Assign each item to train, validation or test, separately within each category.

    Items of a category are sorted by key and shuffled with a generator seeded by the seed
    and category name, so the same input always gives the same split. round(share * count)
    items go to validation and to test; the rest go to train. Categories with three or
    fewer items therefore go entirely to train.

    Args:
        items: dict mapping key to category name.
        seed: integer seed.
        val_share, test_share: fractions of each category.

    Returns:
        Dict mapping key to "train", "validation" or "test".
    """
    by_category = defaultdict(list)
    for key, category in items.items():
        by_category[category].append(key)
    result = {}
    for category, keys in sorted(by_category.items()):
        keys.sort()
        random.Random(f"{seed}:{category}").shuffle(keys)
        n_val, n_test = round(val_share * len(keys)), round(test_share * len(keys))
        for i, key in enumerate(keys):
            result[key] = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
    return result


def write_csv(path, header, rows):
    """
    Write a UTF-8 CSV file, replacing any existing one.

    Args:
        path: destination path.
        header: list of column names.
        rows: iterable of row lists.

    Returns:
        None.
    """
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    """
    Command-line entry point.

    1. List PDFs and group byte-identical files by SHA-256.
    2. Extract text once per distinct file, reusing ocr_cache.jsonl.
    3. Exclude files with errors or fewer than MIN_WORDS words.
    4. Group files whose text similarity is at least --threshold and keep one per group:
       the one with the highest OCR confidence (a text layer counts as 100), then the most
       words, then the first path. In duplicates.csv, duplicate_of is the kept file and
       similarity is measured against it; "identical file" marks a byte-for-byte extra copy
       and "similar text" a file matched on its text.
    5. Split the kept files and write the CSV outputs.

    With --trial N, only steps 1 and 2 run, on N randomly chosen uncached files, and the
    time for the remaining files is estimated from the measured rate.

    Exit status: 0 on success, 1 if the input is missing, holds no PDFs or Tesseract is not
    installed.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="zip file, folder or PDF")
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--threshold", type=float, default=0.6, help="text similarity counted as a duplicate")
    p.add_argument("--pages", type=int, default=3, help="pages read per PDF")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trial", type=int, help="process this many files, report timing and stop")
    a = p.parse_args()

    if not a.input.exists():
        sys.exit(f"Not found: {a.input}")
    files = list_pdfs(a.input)
    if not files:
        sys.exit(f"No PDFs found in {a.input}")
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        sys.exit("Tesseract is not installed (macOS: brew install tesseract)")
    os.environ["OMP_THREAD_LIMIT"] = "1"     # one thread per Tesseract; workers give parallelism

    archives, copies, sources = {}, defaultdict(list), {}
    for name, source in files:
        sha = hashlib.sha256(read_bytes(source, archives)).hexdigest()
        copies[sha].append(name)
        sources.setdefault(sha, source)
    print(f"PDFs: {len(files)}  distinct files: {len(copies)}", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    cache_path = a.out / "ocr_cache.jsonl"
    cache = load_cache(cache_path, a.pages)
    todo = [(s, sources[s]) for s in sorted(copies) if s not in cache]
    print(f"already read: {len(copies) - len(todo)}  to read: {len(todo)}", flush=True)

    if a.trial:
        sample = random.Random(a.seed).sample(todo, min(a.trial, len(todo)))
        start = time.time()
        errors = extract_all(sample, cache, cache_path, a.pages, a.workers)
        if sample:
            rate = (time.time() - start) / len(sample)
            left = len(todo) - len(sample)
            print(f"trial: {len(sample)} files, {len(errors)} failed, {rate:.2f} s per file "
                  f"with {a.workers} workers")
            print(f"estimate for the remaining {left}: {left} x {rate:.2f} s = {left * rate / 60:.0f} min")
        return

    errors = extract_all(todo, cache, cache_path, a.pages, a.workers)

    # Exclude unreadable files, then compare the rest.
    excluded, sets = [], {}
    for sha in sorted(copies):
        record = cache.get(sha)
        if record is None:
            excluded.append((sha, errors.get(sha, "not read")))
            continue
        s = shingles(record["text"])
        if record["words"] < MIN_WORDS or not s:
            excluded.append((sha, f"fewer than {MIN_WORDS} words"))
        else:
            sets[sha] = s
    print(f"comparing text of {len(sets)} files", flush=True)
    low = max(a.threshold - 0.2, 0.3)
    pairs = similar_pairs(sets, min(low, a.threshold))
    groups = group(sets, [x for x in pairs if x[2] >= a.threshold - 1e-9])

    def quality(sha):
        """
        Sort key for choosing which member of a duplicate group to keep (smallest wins).

        Args:
            sha: file digest.

        Returns:
            Tuple of negated confidence, negated word count and first file name.
        """
        r = cache[sha]
        conf = 100.0 if r["confidence"] is None else r["confidence"]
        return -conf, -r["words"], copies[sha][0]

    kept, duplicates = {}, []
    for members in groups:
        best = min(members, key=quality)
        names = [n for sha in members for n in copies[sha]]
        categories = sorted({category_key(Path(n).parent.name) or "unknown" for n in names})
        primary = category_key(Path(copies[best][0]).parent.name) or "unknown"
        kept[best] = (primary, [c for c in categories if c != primary])
        for sha in members:
            for i, name in enumerate(copies[sha]):
                if sha == best and i == 0:
                    continue
                reason = "identical file" if i else "similar text"
                similarity = 1.0 if sha == best else jaccard(sets[sha], sets[best])
                duplicates.append([name, copies[best][0], reason, f"{similarity:.3f}"])

    assignment = split({k: v[0] for k, v in kept.items()}, a.seed)
    write_csv(a.out / "resumes.csv",
              ["id", "split", "category", "other_categories", "file", "words", "confidence", "method", "text"],
              [[sha[:16], assignment[sha], kept[sha][0], ";".join(kept[sha][1]), copies[sha][0],
                cache[sha]["words"], cache[sha]["confidence"], cache[sha]["method"], cache[sha]["text"]]
               for sha in sorted(kept)])
    write_csv(a.out / "duplicates.csv", ["removed_file", "duplicate_of", "reason", "similarity"],
              sorted(duplicates))
    write_csv(a.out / "excluded.csv", ["file", "reason"],
              sorted([name, why] for sha, why in excluded for name in copies[sha]))
    write_csv(a.out / "review.csv", ["file_a", "file_b", "similarity"],
              sorted(([copies[x][0], copies[y][0], f"{s:.3f}"] for x, y, s in pairs
                      if x in kept and y in kept), key=lambda r: r[2], reverse=True))

    identical = sum(1 for d in duplicates if d[2] == "identical file")
    similar = len(duplicates) - identical
    n_excluded = sum(len(copies[sha]) for sha, _ in excluded)
    # An excluded file's identical copies are all listed as excluded, not as duplicates.
    print(f"\n{len(files)} PDFs = {len(kept)} kept + {identical} identical copies + "
          f"{similar} similar text + {n_excluded} excluded")
    assert len(files) == len(kept) + identical + similar + n_excluded, "file counts do not add up"
    sizes = Counter(assignment.values())
    for name in ("train", "validation", "test"):
        print(f"  {name:10s} {sizes[name]:6d}  ({100 * sizes[name] / max(len(kept), 1):.1f}%)")
    per_category = Counter(v[0] for v in kept.values())
    tested = {kept[k][0] for k, v in assignment.items() if v == "test"}
    print(f"categories: {len(per_category)}  without a test resume: {len(set(per_category) - tested)}")
    for c, n in per_category.most_common():
        print(f"  {n:6d}  {c}")
    print(f"largest duplicate group: {max((len(g) for g in groups), default=0)} distinct files")
    print(f"wrote {a.out}/resumes.csv, duplicates.csv, review.csv, excluded.csv")


if __name__ == "__main__":
    main()
