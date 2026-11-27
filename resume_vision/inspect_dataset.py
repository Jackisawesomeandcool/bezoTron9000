#!/usr/bin/env python3
"""Report the structure of a resume dataset without printing any resume text.

Use:  python inspect_dataset.py PATH
PATH is a .csv file, a .zip archive, or a folder. Standard library only.
"""
import argparse, csv, hashlib, io, re, statistics, sys, zipfile
from collections import Counter
from pathlib import Path

HEADING = re.compile(r"^\W*((work |professional )?experience|employment( history)?|education"
                     r"|academic background|(technical )?skills)\W*$", re.I | re.M)


def read_csv(handle):
    """
    Load a CSV stream into memory.

    Args:
        handle: text-mode file object positioned at the header row.

    Returns:
        (columns, rows): list of header names and list of dicts, one per data row.
        Missing trailing fields become empty strings.
    """
    csv.field_size_limit(10 ** 9)
    reader = csv.DictReader(handle, restval="")
    return reader.fieldnames or [], list(reader)


def summarize(name, columns, rows):
    """
    Print statistics for one table.

    The text column is the column with the greatest mean value length. A label column is
    any other column with 2 to 100 distinct values and fewer distinct values than half
    the row count. For the text column: empty rows, exact duplicates (after collapsing
    whitespace and lowercasing), median length, share of rows containing newlines, and
    share containing at least one section heading on its own line.

    Args:
        name: display name of the table.
        columns: header names.
        rows: list of dicts keyed by header name.
    """
    print(f"\n== {name}\nrows: {len(rows)}\ncolumns: {columns}")
    if not rows or not columns:
        return
    values = {c: [r.get(c) or "" for r in rows] for c in columns}
    text_col = max(columns, key=lambda c: sum(map(len, values[c])))
    texts = [t for t in values[text_col] if t.strip()]
    print(f"text column: {text_col!r}  empty rows: {len(rows) - len(texts)}")
    if texts:
        unique = len({" ".join(t.split()).lower() for t in texts})
        print(f"unique texts: {unique}  exact duplicates: {len(texts) - unique}")
        print(f"median length: {int(statistics.median(map(len, texts)))} characters")
        print(f"rows with line breaks: {sum(chr(10) in t.strip() for t in texts) / len(texts):.1%}")
        print(f"rows with a heading on its own line: "
              f"{sum(bool(HEADING.search(t)) for t in texts) / len(texts):.1%}")
    for c in columns:
        counts = Counter(values[c])
        if c != text_col and 2 <= len(counts) <= 100 and len(counts) < len(rows) / 2:
            print(f"label column {c!r}: {len(counts)} values")
            for value, n in counts.most_common():
                print(f"    {n:6d}  {value[:60]}")


def category_key(folder):
    """
    Normalise a category folder name so that spelling variants group together.

    Lowercases, removes non-letters, then removes a trailing "resumes" and a trailing "s".
    For example "Architect" and "Architects resumes" both become "architect".

    Args:
        folder: folder name.

    Returns:
        Key string.
    """
    key = re.sub(r"[^a-z]", "", folder.lower())
    return key.removesuffix("resumes").removesuffix("s")


def pdf_report(entries):
    """
    Print PDF counts per category and the number of identical files.

    A PDF's category is the name of its parent folder. Files are identical when their
    fingerprints are equal; this does not detect the same page saved with different bytes.

    Args:
        entries: list of (path, fingerprint) tuples, one per PDF.
    """
    if not entries:
        return
    folders = Counter(Path(name).parent.name for name, _ in entries)
    groups = {}
    for folder, n in folders.items():
        groups.setdefault(category_key(folder), []).append((folder, n))
    print(f"\nPDFs: {len(entries)}  folders: {len(folders)}  categories after grouping: {len(groups)}")
    for key in sorted(groups):
        parts = ", ".join(f"{f} ({n})" for f, n in sorted(groups[key]))
        print(f"    {sum(n for _, n in groups[key]):6d}  {parts}")
    copies = Counter(mark for _, mark in entries)
    cross = {}
    for name, mark in entries:
        cross.setdefault(mark, set()).add(category_key(Path(name).parent.name))
    print(f"identical extra copies: {len(entries) - len(copies)}")
    print(f"files found in more than one category: {sum(len(v) > 1 for v in cross.values())}")


def inspect(path):
    """
    Report file types under a path, summarise every CSV and count PDFs by category.

    Zip members are read directly from the archive; nothing is extracted to disk. PDF
    fingerprints are (size, CRC-32) for zip members and SHA-256 for files on disk.

    Args:
        path: pathlib.Path to a .csv file, .zip archive or folder.

    Exits with status 1 if the path does not exist.
    """
    if not path.exists():
        sys.exit(f"Not found: {path}")
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            print("file types:", dict(Counter(Path(n).suffix.lower() for n in names)))
            for n in names:
                if n.lower().endswith(".csv"):
                    with z.open(n) as raw:
                        handle = io.TextIOWrapper(raw, "utf-8-sig", errors="replace", newline="")
                        summarize(n, *read_csv(handle))
            pdf_report([(i.filename, (i.file_size, i.CRC)) for i in z.infolist()
                        if i.filename.lower().endswith(".pdf")])
        return
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    print("file types:", dict(Counter(p.suffix.lower() for p in files)))
    for p in files:
        if p.suffix.lower() == ".csv":
            with p.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
                summarize(p.name, *read_csv(handle))
    pdf_report([(str(p), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files
                if p.suffix.lower() == ".pdf"])


def main():
    """
    Command-line entry point: parse the dataset path and call inspect().
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    inspect(ap.parse_args().path)


if __name__ == "__main__":
    main()
