"""
Turn modern non-resume sources into OCR pages, remove duplicates and split them into
train / validation / test sets. Every page written here is labelled 0 (not a resume).

Sources, inside the input folder (data/other_docs):
    job_ads/data/*.parquet                    Djinni job descriptions (text)
    cover_letters/data/*.parquet              cover letters (text; templated, training only)
    doclaynet_small/data/dataset_small.zip    modern document page images

Text sources are drawn onto page images first, so they pass through the same OCR as the
resumes. The zip is read in memory and is not extracted.

Usage:
    python resume_vision/prepare_modern_docs.py data/other_docs --preview 12   # look first
    python resume_vision/prepare_modern_docs.py data/other_docs --trial 30     # time it
    python resume_vision/prepare_modern_docs.py data/other_docs                # full run

Outputs, in data/prepared/ (ignored by git):
    modern_docs.csv              one row per kept page, with its split
    modern_docs_duplicates.csv   removed pages and the page kept in place of each
    modern_docs_excluded.csv     pages that could not be read
    modern_docs_cache.jsonl      OCR text, so an interrupted run resumes where it stopped
    modern_preview/              sample page images, only with --preview
"""
import argparse, hashlib, io, json, os, random, re, statistics, sys, time, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageDraw, ImageFont

from prepare_dataset import (MIN_WORDS, RENDER_PIXELS, group, jaccard, load_cache, shingles,
                             similar_pairs, split, write_csv)
from scan_ocr import ocr

CACHE_VERSION = 1       # raise this if page drawing or OCR changes, to discard old results
DPI = 300
PAGE_W, PAGE_H = 2550, 3300                 # US letter at 300 dpi
AD_WORDS = (80, 600)                        # job ads outside this length are not sampled
FONT_PAIRS = [                              # (regular, bold) file names; macOS, then Linux
    ("Arial.ttf", "Arial Bold.ttf"),
    ("Times New Roman.ttf", "Times New Roman Bold.ttf"),
    ("Georgia.ttf", "Georgia Bold.ttf"),
    ("Verdana.ttf", "Verdana Bold.ttf"),
    ("Trebuchet MS.ttf", "Trebuchet MS Bold.ttf"),
    ("Courier New.ttf", "Courier New Bold.ttf"),
    ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
    ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
    ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
    ("Carlito-Regular.ttf", "Carlito-Bold.ttf"),
]
FONT_DIRS = ["/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts", "/usr/share/fonts"]
CHARACTERS = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-",
              "—": "-", "…": "...", " ": " ", " ": " ", "\t": " ",
              **{c: "- " for c in "•●▪◦·✔✓➤►"
                                  "■□♦∙"}}
REQUIREMENT_HEADING = (r"(key |main )?requirements|(required )?(skills|qualifications)"
                       r"|must haves?|what we expect|what you need")
RESUME_STYLE_HEADINGS = ["Skills", "Experience", "Technical Skills", "Professional Experience"]
ZIPS = {}                                   # per-process cache of open zip files


def clean_text(text):
    """
    Reduce source text to characters that the fonts can draw and English OCR can read.

    Curly quotes, dashes and special spaces become plain ones, common bullet symbols become
    "- ", markdown asterisks and underscores used for emphasis are removed, any remaining
    non-ASCII character is dropped, and runs of spaces or blank lines are collapsed.

    Args:
        text: raw string from a dataset.

    Returns:
        Cleaned string.
    """
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    for old, new in CHARACTERS.items():
        text = text.replace(old, new)
    text = re.sub(r"\*+|__+", "", text)
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r" +", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parquet_rows(folder, columns):
    """
    Read the named columns of every parquet file in folder/data, in file-name order.

    Args:
        folder: pathlib.Path of one downloaded dataset.
        columns: list of column names.

    Returns:
        pandas.DataFrame with a fresh 0..n-1 index.

    Exits with a message if no parquet file is found.
    """
    files = sorted((folder / "data").glob("*.parquet"))
    if not files:
        sys.exit(f"No .parquet files in {folder / 'data'}")
    frames = [pd.read_parquet(f, columns=columns) for f in files]
    return pd.concat(frames, ignore_index=True).fillna("")


def load_job_ads(folder, count, seed):
    """
    Choose a varied sample of job ads.

    Ads are eligible if their length is within AD_WORDS words and they contain no Cyrillic
    letters. They are shuffled with the seed and limited to one per company. The sample is
    then drawn in turn from each "Primary Keyword" value, so that less common job types are
    represented about as often as common ones until they run out.

    Args:
        folder: job_ads dataset folder.
        count: number of ads wanted.
        seed: random seed.

    Returns:
        List of item dicts: key, source, category, ref, data.
    """
    table = parquet_rows(folder, ["id", "Position", "Long Description", "Company Name",
                                  "Primary Keyword"])
    body = table["Long Description"]
    table = table[body.str.split().str.len().between(*AD_WORDS)
                  & ~body.str.contains("[Ѐ-ӿ]", regex=True)]
    table = table.sort_values("id").sample(frac=1, random_state=seed)
    table = table.drop_duplicates("Company Name")
    queues = {k: list(g.to_dict("records")) for k, g in table.groupby("Primary Keyword")}
    chosen = []
    while len(chosen) < count and any(queues.values()):
        for keyword in sorted(queues):
            if queues[keyword] and len(chosen) < count:
                chosen.append(queues[keyword].pop())
    return [{"key": f"job:{r['id']}", "source": "djinni", "category": "job_ad",
             "ref": f"job_ads:{r['id']}",
             "data": {"title": clean_text(r["Position"]), "company": clean_text(r["Company Name"]),
                      "body": clean_text(r["Long Description"])}}
            for r in chosen]


def load_cover_letters(folder, count, seed, threshold):
    """
    Load cover letters and remove near-duplicates before any page is drawn.

    Letters are compared on their source text (3-word fragments, Jaccard similarity). Each
    group at or above the threshold keeps its first member. Comparing the source text keeps
    reworded copies of one template from being counted many times.

    Args:
        folder: cover_letters dataset folder.
        count: maximum number of letters after duplicate removal, or None for all.
        seed: random seed used when count limits the result.
        threshold: similarity counted as a duplicate.

    Returns:
        (items, duplicates): items as in load_job_ads, and duplicate rows
        [removed, kept, reason, similarity].
    """
    table = parquet_rows(folder, ["Applicant Name", "Hiring Company", "Cover Letter"])
    letters = {i: clean_text(t) for i, t in enumerate(table["Cover Letter"])}
    sets = {i: s for i, s in ((i, shingles(t)) for i, t in letters.items()) if s}
    kept, duplicates = [], []
    for members in group(sets, similar_pairs(sets, threshold)):
        kept.append(members[0])
        duplicates += [[f"cover_letters:{i}", f"cover_letters:{members[0]}", "similar source text",
                        f"{jaccard(sets[i], sets[members[0]]):.3f}"] for i in members[1:]]
    kept.sort()
    if count is not None and count < len(kept):
        kept = sorted(random.Random(seed).sample(kept, count))
    items = [{"key": f"cover:{i:05d}", "source": "cover_letters", "category": "cover_letter",
              "ref": f"cover_letters:{i}",
              "data": {"name": clean_text(table["Applicant Name"][i]),
                       "company": clean_text(table["Hiring Company"][i]), "body": letters[i]}}
             for i in kept]
    return items, duplicates


def load_doclaynet(path, count, seed):
    """
    List the page images in the DocLayNet zip, pooling its train, val and test folders.

    Category, source document and original page size come from each page's annotation file.

    Args:
        path: pathlib.Path of dataset_small.zip.
        count: number of pages to sample, or None for all.
        seed: random seed used when count limits the result.

    Returns:
        List of item dicts as in load_job_ads, plus "document", the original file name.
    """
    items = []
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist()
                       if "/images/" in n and n.endswith(".png") and "__MACOSX" not in n)
        if count is not None and count < len(names):
            names = sorted(random.Random(seed).sample(names, count))
        for name in names:
            meta = json.loads(z.read(name.replace("/images/", "/annotations/")[:-4] + ".json"))
            meta = meta["metadata"]
            items.append({"key": f"doc:{meta['page_hash']}", "source": "doclaynet",
                          "category": meta["doc_category"],
                          "document": meta["original_filename"],
                          "ref": f"doclaynet:{meta['original_filename']}#{meta['page_no']}",
                          "data": {"zip": str(path), "image": name,
                                   "width": float(meta["original_width"]),
                                   "height": float(meta["original_height"])}})
    return items


def find_fonts():
    """
    Find the installed font pairs from FONT_PAIRS.

    Returns:
        List of (regular_path, bold_path). Empty if none are installed, in which case
        Pillow's built-in font is used.
    """
    found = {}
    for folder in FONT_DIRS:
        root = Path(folder).expanduser()
        if root.is_dir():
            for p in sorted(root.rglob("*.ttf")):
                found.setdefault(p.name, str(p))
    return [(found[a], found[b]) for a, b in FONT_PAIRS if a in found and b in found]


def paragraphs(body):
    """
    Split letter text into paragraphs.

    Newlines separate paragraphs. A single paragraph longer than 80 words is divided into up
    to three groups of sentences.

    Args:
        body: cleaned letter text.

    Returns:
        List of paragraph strings.
    """
    parts = [p.strip() for p in body.split("\n") if p.strip()]
    if len(parts) == 1 and len(parts[0].split()) > 80:
        sentences = re.split(r"(?<=[.!?]) +", parts[0])
        size = -(-len(sentences) // 3)
        parts = [" ".join(sentences[i:i + size]) for i in range(0, len(sentences), size)]
    return parts


def blocks_for(item, rng):
    """
    Arrange one text item as a list of page blocks, with random layout variation.

    Job ad: title, company, a contact line (half the time, with an invented example.com
    address and 555 number), then the description. Short lines without final punctuation
    are drawn as headings. In 35% of ads, requirement headings are renamed to a resume-style
    heading such as "Skills" or "Experience", so these words are not a resume-only signal.

    Cover letter: applicant name, contact line (70%), date (60%), company (60%), a greeting
    if the text has none (85%), the paragraphs, and a sign-off if the text has none.

    Args:
        item: item dict with category "job_ad" or "cover_letter".
        rng: random.Random for this item.

    Returns:
        List of (text, style) with style "title", "heading", "body" or "gap".
    """
    d = item["data"]
    phone = f"(555) 010-{rng.randint(0, 9999):04d}"
    if item["category"] == "job_ad":
        user = "careers"
        blocks = [(d["title"], "title"), (d["company"], "body")]
        if rng.random() < .5:
            blocks.append((f"{user}@company{rng.randint(1, 999)}.example.com | {phone}", "body"))
        blocks.append(("", "gap"))
        rename = rng.random() < .35
        for line in d["body"].split("\n"):
            line = line.strip()
            if not line:
                blocks.append(("", "gap"))
                continue
            short = len(line.split()) <= 5 and not line.startswith("-") \
                and not line.endswith((".", ",", ";"))
            bare = re.sub(r"[^a-z ]", "", line.lower()).strip()
            if short and rename and re.fullmatch(REQUIREMENT_HEADING, bare):
                line = rng.choice(RESUME_STYLE_HEADINGS)
            blocks.append((line, "heading" if short else "body"))
        return blocks

    name = d["name"] or "Applicant"
    low = d["body"].lower()
    blocks = [(name, "title")]
    if rng.random() < .7:
        user = re.sub(r"[^a-z]+", ".", name.lower()).strip(".") or "applicant"
        blocks.append((f"{user}@example.com | {phone}", "body"))
    blocks.append(("", "gap"))
    if rng.random() < .6:
        month = rng.choice(["January", "March", "May", "June", "September", "November"])
        blocks += [(f"{month} {rng.randint(1, 28)}, {rng.randint(2020, 2026)}", "body"), ("", "gap")]
    if d["company"] and rng.random() < .6:
        blocks += [(d["company"], "body"), ("", "gap")]
    if not low.startswith("dear") and rng.random() < .85:
        blocks += [("Dear Hiring Manager,", "body"), ("", "gap")]
    for p in paragraphs(d["body"]):
        blocks += [(p, "body"), ("", "gap")]
    if "sincerely" not in low and "regards" not in low:
        blocks += [("Sincerely,", "body"), (name, "body")]
    return blocks


def draw_page(item, rng, fonts):
    """
    Draw a text item onto a letter-size page image with a random font and layout.

    Font pair, body size (10 to 12.5 pt), margins and line spacing vary per page. Lines are
    wrapped to the page width; text that does not fit on one page is cut off.

    Args:
        item: item dict for a job ad or cover letter.
        rng: random.Random for this item.
        fonts: list from find_fonts().

    Returns:
        (image, paper): uint8 grayscale array of shape (PAGE_H, PAGE_W) and the paper shade.
    """
    pair = rng.choice(fonts) if fonts else None
    base = rng.uniform(10, 12.5) * DPI / 72
    sizes = {"title": base * 1.5, "heading": base * 1.1, "body": base}

    def font(style):
        """
        Load the font for one block style.

        Args:
            style: "title", "heading" or "body".

        Returns:
            Pillow font object.
        """
        size = round(sizes[style])
        if pair is None:
            return ImageFont.load_default(size)
        return ImageFont.truetype(pair[0] if style == "body" else pair[1], size)

    loaded = {s: font(s) for s in sizes}
    paper, ink = rng.randint(235, 255), rng.randint(0, 60)
    margin, spacing = rng.randint(180, 360), rng.uniform(1.15, 1.5)
    image = Image.new("L", (PAGE_W, PAGE_H), paper)
    draw = ImageDraw.Draw(image)
    y, width = margin, PAGE_W - 2 * margin
    for text, style in blocks_for(item, rng):
        if style == "gap":
            y += base * 0.7
            continue
        face = loaded[style]
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and face.getlength(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        for out in lines + [line]:
            if y + sizes[style] > PAGE_H - margin:
                return np.array(image), paper
            draw.text((margin, y), out, font=face, fill=ink)
            y += sizes[style] * spacing
    return np.array(image), paper


def degrade(image, paper, rng):
    """
    Add mild, random capture defects so drawn pages are not perfectly clean.

    Applies a rotation of up to 0.8 degrees, a loss of resolution (to 55-100% and back),
    Gaussian blur (sigma up to 1.0), Gaussian noise (sigma up to 6) and JPEG compression
    (quality 55 to 95).

    Args:
        image: uint8 grayscale page.
        paper: background shade used to fill rotated corners.
        rng: random.Random for this page.

    Returns:
        uint8 grayscale array of the same shape.
    """
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-.8, .8), 1)
    image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)
    scale = rng.uniform(.55, 1.0)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(.01, 1.0))
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 6), image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 95)])
    return cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE) if ok else image


def page_image(item, seed, fonts):
    """
    Produce the page image for any item.

    DocLayNet images are stored as squares; they are resized back to the original page shape
    with a long side of RENDER_PIXELS. Text items are drawn and then degraded, using a
    random generator seeded by the seed and item key.

    Args:
        item: item dict.
        seed: run seed.
        fonts: list from find_fonts().

    Returns:
        uint8 grayscale array.
    """
    if item["source"] == "doclaynet":
        d = item["data"]
        if d["zip"] not in ZIPS:
            ZIPS[d["zip"]] = zipfile.ZipFile(d["zip"])
        with Image.open(io.BytesIO(ZIPS[d["zip"]].read(d["image"]))) as im:
            gray = np.array(im.convert("L"))
        scale = RENDER_PIXELS / max(d["width"], d["height"])
        size = (round(d["width"] * scale), round(d["height"] * scale))
        return cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)
    rng = random.Random(f"{seed}:{item['key']}")
    image, paper = draw_page(item, rng, fonts)
    return degrade(image, paper, rng)


def digest(item, seed):
    """
    Identify an item's page for the OCR cache.

    Args:
        item: item dict.
        seed: run seed.

    Returns:
        SHA-256 hex digest of the cache version, seed, key and source data (the zip's
        location is left out, so moving the project keeps the cache).
    """
    data = {k: v for k, v in item["data"].items() if k != "zip"}
    return hashlib.sha256(json.dumps([CACHE_VERSION, seed, item["key"], data],
                                     sort_keys=True).encode()).hexdigest()


def work(sha, item, seed, fonts):
    """
    Process-pool worker: produce one page image, OCR it and report errors instead of raising.

    Args:
        sha: digest from digest().
        item: item dict.
        seed: run seed.
        fonts: list from find_fonts().

    Returns:
        {sha, pages, text, words, confidence}, or {sha, pages, error}. "pages" holds
        CACHE_VERSION, the field load_cache() checks.
    """
    try:
        text, confidence, words = ocr(page_image(item, seed, fonts), DPI)
        return {"sha": sha, "pages": CACHE_VERSION, "text": text, "words": words,
                "confidence": round(float(confidence), 1)}
    except Exception as e:
        return {"sha": sha, "pages": CACHE_VERSION, "error": f"{type(e).__name__}: {e}"[:200]}


def read_all(todo, cache, cache_path, seed, fonts, workers):
    """
    OCR the listed items in parallel and append each successful result to the cache.

    Failed pages are returned but not cached, so they are retried on the next run. Progress
    and elapsed time are printed every 100 pages.

    Args:
        todo: list of (sha, item).
        cache: dict from load_cache(); updated in place.
        cache_path: JSON-lines file to append to.
        seed: run seed.
        fonts: list from find_fonts().
        workers: number of worker processes.

    Returns:
        Dict mapping sha to error message.
    """
    errors, start = {}, time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool, \
            cache_path.open("a", encoding="utf-8") as out:
        futures = [pool.submit(work, sha, item, seed, fonts) for sha, item in todo]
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


def assign_splits(kept, seed):
    """
    Assign kept pages to splits according to their source.

    Cover letters all go to train, because they are templated and would make validation and
    test scores look better than they are. Job ads are split 70 / 15 / 15. DocLayNet is
    split by source document within each category, so pages of one document never fall in
    different splits.

    Args:
        kept: dict mapping sha to item.
        seed: run seed.

    Returns:
        Dict mapping sha to "train", "validation" or "test".
    """
    ads = split({s: "job_ad" for s, i in kept.items() if i["source"] == "djinni"}, seed)
    documents = split({i["document"]: i["category"] for i in kept.values()
                       if i["source"] == "doclaynet"}, seed)
    result = {}
    for sha, item in kept.items():
        if item["source"] == "doclaynet":
            result[sha] = documents[item["document"]]
        else:
            result[sha] = ads.get(sha, "train")
    return result


def main():
    """
    Command-line entry point.

    1. Load the three sources: a sample of job ads, de-duplicated cover letters and
       DocLayNet pages.
    2. Make each page image and OCR it, reusing modern_docs_cache.jsonl.
    3. Exclude failed pages and pages under MIN_WORDS words.
    4. Group pages whose OCR text similarity is at least --threshold and keep the one with
       the highest confidence (then most words, then first key).
    5. Split with assign_splits() and write the CSV files.

    --preview N saves N page images spread across the sources and stops. --trial N runs
    steps 1 and 2 on N random uncached pages, estimates the remaining time and stops.

    Exit status: 0 on success, 1 if a source is missing or Tesseract is not installed.
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="folder holding the three downloads")
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--job-ads", type=int, default=700, help="job ads to sample")
    p.add_argument("--cover-letters", type=int, help="limit on cover letters (default: all)")
    p.add_argument("--doc-pages", type=int, help="limit on DocLayNet pages (default: all)")
    p.add_argument("--threshold", type=float, default=0.6, help="text similarity counted as a duplicate")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trial", type=int, help="process this many pages, report timing and stop")
    p.add_argument("--preview", type=int, help="save this many page images and stop")
    a = p.parse_args()

    zip_path = a.input / "doclaynet_small" / "data" / "dataset_small.zip"
    if not zip_path.exists():
        sys.exit(f"Not found: {zip_path}")
    ads = load_job_ads(a.input / "job_ads", a.job_ads, a.seed)
    letters, source_duplicates = load_cover_letters(a.input / "cover_letters", a.cover_letters,
                                                    a.seed, a.threshold)
    pages = load_doclaynet(zip_path, a.doc_pages, a.seed)
    items = ads + letters + pages
    print(f"job ads: {len(ads)}  cover letters: {len(letters)} "
          f"({len(source_duplicates)} similar ones removed)  DocLayNet pages: {len(pages)}", flush=True)
    fonts = find_fonts()
    print(f"font families: {len(fonts) or 'none found, using the built-in font'}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.preview:
        folder = a.out / "modern_preview"
        folder.mkdir(exist_ok=True)
        queues = [list(x) for x in (ads, letters, pages) if x]
        for n in range(a.preview):
            queue = queues[n % len(queues)]
            if n // len(queues) < len(queue):
                item = queue[n // len(queues)]
                name = f"{n:03d}_{item['category']}.png"
                cv2.imwrite(str(folder / name), page_image(item, a.seed, fonts))
        print(f"saved page images to {folder}")
        return

    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        sys.exit("Tesseract is not installed (see: conda install -n base conda-forge::tesseract)")
    os.environ["OMP_THREAD_LIMIT"] = "1"     # one thread per Tesseract; workers give parallelism

    by_sha = {digest(i, a.seed): i for i in items}
    cache_path = a.out / "modern_docs_cache.jsonl"
    cache = load_cache(cache_path, CACHE_VERSION)
    todo = [(s, by_sha[s]) for s in sorted(by_sha) if s not in cache]
    print(f"already read: {len(by_sha) - len(todo)}  to read: {len(todo)}", flush=True)

    if a.trial:
        sample = random.Random(a.seed).sample(todo, min(a.trial, len(todo)))
        start = time.time()
        errors = read_all(sample, cache, cache_path, a.seed, fonts, a.workers)
        if sample:
            rate = (time.time() - start) / len(sample)
            left = len(todo) - len(sample)
            print(f"trial: {len(sample)} pages, {len(errors)} failed, {rate:.2f} s per page "
                  f"with {a.workers} workers")
            for message in sorted(set(errors.values())):
                print(f"  error: {message}")
            print(f"estimate for the remaining {left}: {left * rate / 60:.0f} min")
        return

    errors = read_all(todo, cache, cache_path, a.seed, fonts, a.workers)

    excluded, sets = [], {}
    for sha in sorted(by_sha):
        record = cache.get(sha)
        if record is None:
            excluded.append((sha, errors.get(sha, "not read")))
            continue
        s = shingles(record["text"])
        if record["words"] < MIN_WORDS or not s:
            excluded.append((sha, f"fewer than {MIN_WORDS} words"))
        else:
            sets[sha] = s
    print(f"comparing text of {len(sets)} pages", flush=True)

    kept, duplicates = {}, []
    for members in group(sets, similar_pairs(sets, a.threshold)):
        best = min(members, key=lambda s: (-cache[s]["confidence"], -cache[s]["words"],
                                           by_sha[s]["key"]))
        kept[best] = by_sha[best]
        duplicates += [[by_sha[s]["ref"], by_sha[best]["ref"], "similar OCR text",
                        f"{jaccard(sets[s], sets[best]):.3f}"] for s in members if s != best]
    assert len(items) == len(kept) + len(duplicates) + len(excluded), "page counts do not add up"
    assignment = assign_splits(kept, a.seed)
    order = sorted(kept, key=lambda s: kept[s]["key"])

    write_csv(a.out / "modern_docs.csv",
              ["id", "split", "label", "category", "source", "file", "words", "confidence", "text"],
              [[s[:16], assignment[s], 0, kept[s]["category"], kept[s]["source"], kept[s]["ref"],
                cache[s]["words"], cache[s]["confidence"], cache[s]["text"]] for s in order])
    write_csv(a.out / "modern_docs_duplicates.csv",
              ["removed_file", "duplicate_of", "reason", "similarity"],
              sorted(source_duplicates + duplicates))
    write_csv(a.out / "modern_docs_excluded.csv", ["file", "reason"],
              sorted([by_sha[s]["ref"], why] for s, why in excluded))

    print(f"\n{len(items)} pages = {len(kept)} kept + {len(duplicates)} duplicates + "
          f"{len(excluded)} excluded (also {len(source_duplicates)} cover letters removed earlier)")
    for message, n in Counter(why for _, why in excluded).most_common():
        print(f"  excluded, {message}: {n}")
    table = defaultdict(Counter)
    for sha, item in kept.items():
        table[item["category"]][assignment[sha]] += 1
    print(f"\n{'category':<26}{'train':>7}{'validation':>12}{'test':>7}")
    for category, c in sorted(table.items()):
        print(f"{category:<26}{c['train']:>7}{c['validation']:>12}{c['test']:>7}")
    for source in sorted({i["source"] for i in kept.values()}):
        group_ids = [s for s, i in kept.items() if i["source"] == source]
        print(f"{source}: median {statistics.median(cache[s]['words'] for s in group_ids):.0f} words, "
              f"median OCR confidence {statistics.median(cache[s]['confidence'] for s in group_ids):.1f}")
    print(f"wrote {a.out}/modern_docs.csv, modern_docs_duplicates.csv, modern_docs_excluded.csv")


if __name__ == "__main__":
    main()
