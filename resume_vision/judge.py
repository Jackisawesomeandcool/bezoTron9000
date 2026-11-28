#!/usr/bin/env python3
"""Steps 2 and 3: 
We want to know if a page is a resume, and if so how good it is.
 This module trains a classifier and a scorer, and applies them to one page.
Pages go to one of three bins: computer science resumes, other resumes, and pages that are
not resumes. A trained model decides resume or not; the text rules in is_cs() decide whether
a resume is computer science. CS resumes are scored by fixed rules (parse, total_score).
Use:  python judge.py train                          # builds model.joblib, reports validation
      python judge.py test                           # reports the test split; run last
      python scan_ocr.py | python judge.py judge     # one scanned page
      python judge.py judge page.txt                 # a text file
The classifier trains on data/prepared/resumes.csv and other_docs.csv (see
prepare_dataset.py and prepare_other_docs.py), plus modern_docs.csv if present
(prepare_modern_docs.py) and optional data/resume/*.txt and data/not_resume/*.txt.
"""
import argparse, csv, difflib, json, random, re, sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

MODEL = Path(__file__).with_name("model.joblib")
DATA = Path(__file__).resolve().parent.parent / "data"
LOW, HIGH = 0.35, 0.65      # p <= LOW: not a resume; p >= HIGH: resume; in between: retake
CS_TECH_MIN = 5             # is_cs(): this many different TECH terms marks a resume as CS
csv.field_size_limit(10 ** 7)
HEADINGS = {
    "experience": r"(?:(?:work|professional|relevant|related|teaching|volunteer|internship"
                  r"|other) )?(?:experiences?|employment(?: history)?|work history|internships?)"
                  r"|career history",
    "education": r"education(?:al)?(?: (?:and )?(?:training|certifications?|background"
                 r"|qualifications?|details))?"
                 r"|academic(?: (?:background|qualifications?|credentials|details|history))?",
    "projects": r"(?:(?:academic|personal|key|selected|major|mini|capstone|college|side|recent"
                r"|university|software|current key) )?"
                r"projects?(?: (?:experience|details|undertaken|work|summary|profile))?",
    "other": r"(?:(?:technical|professional|key|core|computer|soft|hard|additional|personal"
             r"|interpersonal) )?skills|(?:professional |career |executive )?summary|objective"
             r"|career (?:objective|overview|focus|highlights)|profile|highlights"
             r"|accomplishments|certifications?|languages|interests|hobbies|references"
             r"|achievements|awards",
}
# Headings that OCR often damages slightly ("worx history"); matched approximately.
FUZZY = {"experience": "experience", "work history": "experience",
         "work experience": "experience", "professional experience": "experience",
         "employment history": "experience", "education": "education",
         "education and training": "education", "projects": "projects"}
EMAIL = r"[\w.+-]+@[\w-]+\.\w+"
PHONE = r"\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}"
RANGE = r"\b((?:19|20)\d\d)\s*(?:-|–|—|to)\s*((?:19|20)\d\d|present|current)\b"
MONTH = r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? *|\d{1,2} */ *)"
JOB_DATES = (rf"(?:19|20)\d\d *(?:-|–|—|to) *(?:{MONTH}?(?:19|20)\d\d|present|current|ongoing)")

# Degree words by level: 3 doctorate, 2 master's, 1 bachelor's, 0 associate or unspecified.
DEGREES = (
    (3, r"\bph\.? ?d\b|\bdoctorate\b|\bdoctor of (?:philosophy|science|engineering)"),
    (2, r"\bmaster'?s\b|\bmaster (?:of|in|degree)\b|\bmaster ?:|\bm\.s\b|\bm\.?sc\b|\bm\.? ?tech\b"
        r"|\bm\.?c\.?a\b(?!\.s)|\bm\.e\.|\bm\.?eng\b|\bmba\b|\bm\.a\."
        r"|(?-i:\bMS\b(?= *(?:in\b|\()))"),
    (1, r"\bbachelor'?s?\b|\bb\.s\b|\bb\.?sc\b|\bb\.? ?tech\b|\bb\.?c\.?a\b|\bb\.e\.|\bb\.?eng\b"
        r"|\bb\.a\.|\bbba\b|(?-i:\b(?:BS|BE)\b(?= *(?:in\b|\()))"),
    (0, r"\bassociate'?s\b|\bassociate (?:of|in|degree)\b|\ba\.a\.(?:s\.)?|\ba\.s\."
        r"|(?<!school )\bdiploma\b|\bdegree (?:in|of)\b|\bdegree ?:|\bmajor(?:ing)? in\b"),
)
COMPUTING_FIELD = (
    r"computer (?:science|engineering|applications?|technology|systems|programming|networking"
    r"|information|and information)|computing\b|\bcomp\.? ?sci\b"
    r"|software (?:engineering|development"
    r"|technology)|information (?:technology|systems?|science|security)|informatics"
    r"|data (?:science|analytics)|artificial intelligence|machine learning|cyber ?security"
    r"|electrical (?:and|&) computer|electronics (?:and|&) computer|network (?:engineering"
    r"|administration|technology|security)|web development|\b[bm]\.?c\.?a\b(?!\.s)")
# Abbreviations are accepted only in capitals and just after a degree word.
COMPUTING_SHORT = r"\b(?:CS|CSE|ECE|CE|IT|CIS)\b"
RELATED_FIELD = (r"mathematics|\bmath\b|statistics|physics|electrical|electronics|mechatronics"
                 r"|robotics|engineering")
FIELD_BASE = {"computing": 7, "related": 4, "other": 1}
SCHOOL = r"\buniversity\b|\bcollege\b|\binstitute\b|\bhigh school\b|\bdiploma\b"
CS_ROLE = (
    r"\bsoftware[ -](?:\w+[ -])?(?:engineer|developer|development|engineering|tester|analyst"
    r"|architect|consultant|intern|programmer|specialist|designer)"
    r"|\bdata (?:scien\w+|engineer\w*|analyst|architect)"
    r"|\bmachine learning (?:engineer|scientist|developer|intern|researcher)"
    r"|\b(?:web|java|python|\.?net|dot ?net|react(?:\.?js)?|front[ -]?end|back[ -]?end"
    r"|full[ -]?stack|mobile|android|ios|blockchain|etl|sql|database|hadoop|cloud|devops|game"
    r"|application|ui|bi) (?:developer|engineer|programmer|administrator|architect)"
    r"|\bprogrammer\b|\bcomputer (?:programmer|scientist|engineer|technician|systems analyst)"
    r"|\binformation technology\b|\bit (?:specialist|support|analyst|technician|intern"
    r"|consultant|administrator|engineer)\b|\b(?:systems?|network|linux) (?:administrator"
    r"|engineer|admin)\b|\bdevops\b|\bcyber ?security\b")
TECH = ("python", "java", "javascript", "typescript", "c++", "c#", ".net", "php", "ruby", "kotlin",
        "swift", "scala", "matlab", "sql", "mysql", "postgresql", "mongodb", "oracle", "html",
        "css", "react", "angular", "node.js", "django", "flask", "spring", "rest api", "graphql",
        "aws", "azure", "docker", "kubernetes", "git", "github", "linux", "jenkins", "tensorflow",
        "pytorch", "pandas", "opencv", "hadoop", "spark", "tableau", "power bi", "etl", "android",
        "ios", "machine learning", "deep learning", "data analysis", "database", "algorithm",
        "arduino", "raspberry pi", "robotics", "blockchain", "api")
PERCENT = r"\d+ *(?:%|percent)"
LINK = r"github|gitlab|https?:|www\.|\bdeployed\b|app store|play store"
PART_MAX = {"education": 10, "experience": 10, "projects": 8}
FEATURES = list(PART_MAX)
# Kaggle job folders that are clearly software or clearly not computing. Used only to check
# is_cs() in report(); folders not listed are mixed. Some listed folders hold stray resumes.
CS_CATEGORIES = {"javadeveloper", "pythondeveloper", "react", "reactdeveloper", "dot",
                 "dotnetdeveloper", "datascience", "blockchain"}
OTHER_CATEGORIES = {"accountant", "advocate", "agricultural", "agriculture", "apparel", "art",
                    "automobile", "aviation", "banking", "buildingconstruction",
                    "civilengineer", "education", "finance", "food", "foodbeverage",
                    "healthfitnes", "hr", "humanresource", "sale", "mechanicalengineer",
                    "electricalengineer", "electricalengineering", "publicrelation"}


def sections(text):
    """
    Split page text into experience, education and projects blocks by heading lines.

    A line is a heading if, lowercased and reduced to letters and spaces, it fully matches a
    HEADINGS pattern, or (3 words or fewer) is close to a FUZZY heading (difflib cutoff
    0.85), which tolerates OCR slips. A line starting "Education:", "Experience:" or
    "Project:" / "Project 1 - " also opens that block, and keeps the rest of the line.
    Headings in the "other" group (skills, summary and so on) close the current block.

    Args:
        text: page text.

    Returns:
        Dict with a key for each of "experience", "education" and "projects" whose heading
        was found. The value is the text under it, which may be empty.
    """
    found, key = {}, None
    for line in text.splitlines():
        clean = " ".join(re.sub(r"[^a-z ]", " ", line.lower()).split())
        hit = next((k for k, p in HEADINGS.items() if re.fullmatch(p, clean)), None)
        if not hit and 0 < len(clean.split()) <= 3:
            close = difflib.get_close_matches(clean, FUZZY, n=1, cutoff=0.85)
            hit = FUZZY[close[0]] if close else None
        rest = ""
        if not hit:
            m = re.match(r"\W*(education|experience|projects?(?: *(?:\d+|title|name))?)"
                         r"(?: *[:#]| +[-–—] )(.*)", line, re.I)
            if m:
                word = m.group(1).lower()
                hit = "projects" if word.startswith("project") else word
                rest = m.group(2).strip()
        if hit:
            key = None if hit == "other" else hit
            if key:
                found.setdefault(key, [])
                if rest:
                    found[key].append(rest)
        elif key:
            found[key].append(line)
    return {k: "\n".join(v) for k, v in found.items()}


def degrees(text):
    """
    Find degree mentions and the field of each.

    For every DEGREES match, the field is looked for from the previous line to the next
    line, at most 80 characters before and 120 after. It is "computing" if COMPUTING_FIELD
    appears there, or a COMPUTING_SHORT abbreviation within 40 characters after the degree
    word ("ECE" is ignored on pages that mention early childhood); else "related" if
    RELATED_FIELD appears; else "other". A computing field named in the first 400
    characters of the education block counts as a computing entry of level 0, even
    without a degree word.

    Args:
        text: page text.

    Returns:
        List of (level, field) tuples.
    """
    found = []
    early = "early childhood" in text.lower()
    for level, pattern in DEGREES:
        for m in re.finditer(pattern, text, re.I):
            before = text.rfind("\n", 0, max(text.rfind("\n", 0, m.start()), 0))
            after = text.find("\n", m.end())
            after = text.find("\n", after + 1) if after >= 0 else -1
            start = max(m.start() - 80, before + 1)
            end = min(m.end() + 120, after if after >= 0 else len(text))
            near = " ".join(text[start:end].split())
            short = re.findall(COMPUTING_SHORT, text[m.start():m.end() + 40])
            if early:
                short = [s for s in short if s != "ECE"]
            if re.search(COMPUTING_FIELD, near, re.I) or short:
                field = "computing"
            elif re.search(RELATED_FIELD, near, re.I):
                field = "related"
            else:
                field = "other"
            found.append((level, field))
    block = " ".join(sections(text).get("education", "")[:400].split())
    if re.search(COMPUTING_FIELD, block, re.I):
        found.append((0, "computing"))
    return found


def experience_text(text):
    """
    Find the work experience part of a page. The number of years is not used.

    Experience exists if an experience heading is found, or a date range (JOB_DATES)
    appears outside the education block on a line that names no school or degree. A line of
    4 words or fewer is also checked against the line above it.
    The experience block is returned. If it holds fewer than 20 words (no heading, or a
    two-column layout that stacks the headings), the whole page without the education and
    projects blocks is returned instead.

    Args:
        text: page text.

    Returns:
        Experience text, or "" if the page shows no work experience.
    """
    found = sections(text)
    rest = text
    for k in ("education", "projects"):
        for line in found.get(k, "").splitlines():
            if line.strip():
                rest = rest.replace(line, "", 1)
    if "experience" not in found:
        lines = rest.splitlines()
        school = "|".join([SCHOOL] + [p for _, p in DEGREES])
        dated = False
        for i, line in enumerate(lines):
            if not re.search(JOB_DATES, line, re.I):
                continue
            # a short date line under a school or degree belongs to the education entry
            near = line if len(re.findall(r"[A-Za-z]+", line)) > 4 else " ".join(
                lines[max(i - 1, 0):i + 1])
            dated = dated or not re.search(school, near, re.I)
        if not dated:
            return ""
    block = found.get("experience", "")
    return block if len(block.split()) >= 20 else rest


def tech_terms(text):
    """
    Count the distinct TECH terms that appear in the text as whole words.

    Args:
        text: any text.

    Returns:
        Integer count.
    """
    low = " ".join(text.lower().split())
    return sum(bool(re.search(rf"(?<![\w]){re.escape(t)}(?![\w+#])", low)) for t in TECH)


def cs_roles(text):
    """
    Collect the distinct computing role phrases (CS_ROLE) in the text.

    Args:
        text: any text, normally from experience_text().

    Returns:
        Set of lowercase matched phrases. A match followed by a plural "s" ("worked with
        developers") is skipped, because it usually refers to colleagues.
    """
    low = " ".join(text.lower().split())
    return {m.group(0) for m in re.finditer(CS_ROLE, low) if not re.match(r"s\b", low[m.end():])}


def is_cs(text):
    """
    Decide by loose text rules whether a resume is a computer science resume.

    Any one of these is enough:
    1. A computing degree: degrees() finds a "computing" entry (CS, CE, ECE, IT,
       informatics, data science and similar). Studying toward it counts.
    2. A computing role in past work: experience_text() contains a CS_ROLE phrase, such as
       a title with "software" or "data science". Without work experience this rule does not
       apply.
    3. Technical skills: at least CS_TECH_MIN different TECH terms (Python, SQL, Docker and
       so on) anywhere on the page, with or without work experience. The whole page is used
       because a skills section often cannot be isolated in OCR text.

    Args:
        text: page text.

    Returns:
        True or False.
    """
    if tech_terms(text) >= CS_TECH_MIN:
        return True
    if any(field == "computing" for _, field in degrees(text)):
        return True
    return bool(cs_roles(experience_text(text)))


def parse(text):
    """
    Rate education, work experience and projects against a computer science applicant.

    A part that is missing is returned as 0. total_score() gives a missing projects part's
    weight to experience. Years of experience are not used.

    education, 1-10: best degree entry, as FIELD_BASE (computing 7, related 4, other 1)
        plus level (associate or unspecified 0, bachelor 1, master 2, doctorate 3). A page
        with an education heading or a school name but no degree found scores 1.
    experience, 1-10: 1, plus 2 for each distinct computing role phrase (at most 2), plus 1
        for every 2 distinct TECH terms (at most 4), plus 1 if a result is given as a
        percentage. All read from experience_text().
    projects, 1-8: 1, plus 1 per distinct TECH term in the projects block (at most 5), plus
        1 for a percentage there, plus 1 for a link or a release (GitHub, a web address,
        "deployed", an app store).

    Args:
        text: page text.

    Returns:
        List [education, experience, projects], in the order of FEATURES.
    """
    found = sections(text)
    entries = degrees(text)
    if entries:
        education = max(FIELD_BASE[field] + level for level, field in entries)
    else:
        education = int("education" in found or bool(re.search(SCHOOL, text, re.I)))

    work = experience_text(text)
    experience = 0
    if work:
        experience = (1 + 2 * min(len(cs_roles(work)), 2) + min(tech_terms(work) // 2, 4)
                      + bool(re.search(PERCENT, work, re.I)))

    block = found.get("projects", "")
    projects = 0
    if len(block.split()) >= 5:
        projects = (1 + min(tech_terms(block), 5) + bool(re.search(PERCENT, block, re.I))
                    + bool(re.search(LINK, block, re.I)))
    return [int(education), int(experience), int(projects)]


def earned_points(f):
    """
    Add up the part ratings, out of sum(PART_MAX) (28).

    If projects is 0 (no projects section, or one under 5 words), experience takes the
    projects weight: its rating is multiplied by (10 + 8) / 10, so experience is worth 18
    points and education 10. Otherwise the three ratings are simply added.

    Args:
        f: list as returned by parse().

    Returns:
        Float number of points.
    """
    education, experience, projects = f
    if projects == 0:
        top = PART_MAX["experience"]
        return education + experience * (top + PART_MAX["projects"]) / top
    return float(education + experience + projects)


def total_score(f):
    """
    Convert the part ratings into one score out of 100.

    Args:
        f: list as returned by parse().

    Returns:
        earned_points(f) divided by the sum of PART_MAX (28), times 100, to 1 decimal.
    """
    return round(100 * earned_points(f) / sum(PART_MAX.values()), 1)


def layout_features(texts):
    """
    Compute structural features used by the classifier alongside TF-IDF.

    Columns: email address present (0/1); phone number present (0/1); year ranges found,
    capped at 5 and divided by 5. The number of recognised sections is deliberately left
    out: job ads with resume-style headings were being classified as resumes.

    Args:
        texts: iterable of page strings.

    Returns:
        Float array of shape (len(texts), 3).

    Defined at module level so the fitted pipeline can be pickled by joblib.
    """
    return np.array([[len(re.findall(EMAIL, t)) > 0, len(re.findall(PHONE, t)) > 0,
                      min(len(re.findall(RANGE, t, re.I)), 5) / 5]
                     for t in texts], dtype=float)


def load_extra():
    """
    Load optional user-supplied training text.

    Reads *.txt files from data/resume (label 1) and data/not_resume (label 0) in the
    project's data folder. Undecodable bytes are ignored. Missing folders contribute
    nothing.

    Returns:
        (texts, labels) as two lists of equal length.
    """
    texts, labels = [], []
    for folder, label in (("resume", 1), ("not_resume", 0)):
        for p in sorted((DATA / folder).glob("*.txt")):
            texts.append(p.read_text(errors="ignore"))
            labels.append(label)
    return texts, labels


def load_split(split):
    """
    Load one split of the prepared real pages.

    Every row of data/prepared/resumes.csv is a resume (label 1, source "kaggle"). Rows of
    data/prepared/other_docs.csv and modern_docs.csv carry their own label and source
    columns. modern_docs.csv is optional; a message is printed when it is absent.

    Args:
        split: "train", "validation" or "test".

    Returns:
        List of dicts with keys "id", "source", "category", "label" (int) and "text".

    Exits with a message if a required file is missing or the split lacks either class.
    """
    rows = []
    for name, script, required in (("resumes.csv", "prepare_dataset.py", True),
                                   ("other_docs.csv", "prepare_other_docs.py", True),
                                   ("modern_docs.csv", "prepare_modern_docs.py", False)):
        path = DATA / "prepared" / name
        if not path.exists():
            if required:
                sys.exit(f"Missing {path}: run  python resume_vision/{script}  first")
            print(f"note: no {name}; the {split} split has no modern non-resume pages")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows += [{"id": r["id"], "source": r.get("source", "kaggle"),
                      "category": r["category"], "label": int(r.get("label", 1)),
                      "text": r["text"]}
                     for r in csv.DictReader(f) if r["split"] == split]
    if {r["label"] for r in rows} != {0, 1}:
        sys.exit(f"The {split} split needs both resumes and other pages")
    return rows


def action_for(p, cs):
    """
    Map a resume probability and the CS rule result to the robot's action.

    Args:
        p: classifier probability of the resume class.
        cs: result of is_cs() for the same text.

    Returns:
        "non_resume_bin" if p <= LOW; "retake" if LOW < p < HIGH; otherwise "cs_bin" if
        cs, else "non_cs_bin".
    """
    if p <= LOW:
        return "non_resume_bin"
    if p < HIGH:
        return "retake"
    return "cs_bin" if cs else "non_cs_bin"


def report(clf, split):
    """
    Print how the decisions fall on one split and save the mistakes.

    Prints cs_bin / non_cs_bin / retake / non_resume_bin counts for each source and class.
    Then, for all pages and for the old scans (source "rvl_cdip") alone, where both classes share a
    source, treating the two resume bins as "called a resume":
        precision: resumes among the pages called resumes
        recall: resumes called resumes, out of all resumes (retake does not count)
        others called resumes: non-resumes called resumes, out of all non-resumes
    Precision depends on the ratio of resumes to other pages in the split. The CS rules are
    then checked on Kaggle resumes that were called resumes, using their job folder as a
    rough label (CS_CATEGORIES, OTHER_CATEGORIES). Also counts, by category, non-resumes
    that did not go to the non-resume bin.

    Writes:
        data/prepared/<split>_mistakes.csv with every page whose action was not acceptable:
        id, source, category, label, p_resume, cs_rule, action. Acceptable actions are
        non_resume_bin for a non-resume, cs_bin for a resume in CS_CATEGORIES, non_cs_bin
        for one in OTHER_CATEGORIES, and either resume bin for any other resume.

    Args:
        clf: fitted classifier pipeline.
        split: "validation" or "test".
    """
    rows = load_split(split)
    probs = clf.predict_proba([r["text"] for r in rows])[:, 1]
    for r, p in zip(rows, probs):
        r["p"], r["cs"] = float(p), is_cs(r["text"])
        r["action"] = action_for(r["p"], r["cs"])
    called = ("cs_bin", "non_cs_bin")

    print(f"\n{split} pages (non-resume if p <= {LOW}, retake if below {HIGH}, otherwise"
          " a resume: CS or non-CS)")
    print(f"{'group':<24}{'pages':>7}{'cs_bin':>8}{'non_cs_bin':>12}{'retake':>8}"
          f"{'non_resume_bin':>16}")
    for label, source in sorted({(r["label"], r["source"]) for r in rows},
                                key=lambda g: (-g[0], g[1])):
        group = [r for r in rows if r["label"] == label and r["source"] == source]
        n = {a: sum(r["action"] == a for r in group) for a in (*called, "retake", "non_resume_bin")}
        name = f"{'resume' if label else 'other'}, {source}"
        print(f"{name:<24}{len(group):>7}{n['cs_bin']:>8}{n['non_cs_bin']:>12}"
              f"{n['retake']:>8}{n['non_resume_bin']:>16}")

    print("resume or not:")
    for title, part in (("all pages", rows),
                        ("old scans only", [r for r in rows if r["source"] == "rvl_cdip"])):
        resumes = [r for r in part if r["label"] == 1]
        others = [r for r in part if r["label"] == 0]
        hit = sum(r["action"] in called for r in resumes)
        false = sum(r["action"] in called for r in others)
        precision = f"{hit / (hit + false):.3f}" if hit + false else "n/a"
        recall = f"{hit / len(resumes):.3f}" if resumes else "n/a"
        print(f"  {title}: precision {precision}, recall {recall}, "
              f"others called resumes {false} of {len(others)}")

    print("CS rules, on Kaggle resumes called resumes (job folder as a rough label):")
    for title, folders in (("software folders", CS_CATEGORIES),
                           ("non-computing folders", OTHER_CATEGORIES)):
        part = [r for r in rows if r["source"] == "kaggle" and r["category"] in folders
                and r["action"] in called]
        n = sum(r["action"] == "cs_bin" for r in part)
        print(f"  {title}: {n} of {len(part)} sent to cs_bin"
              + (f" ({n / len(part):.1%})" if part else ""))

    kept = {}
    for r in rows:
        if r["label"] == 0:
            k = kept.setdefault(r["category"], [0, 0, 0])
            k[0] += r["action"] in called
            k[1] += r["action"] == "retake"
            k[2] += 1
    bad = sorted((v for v in kept.items() if v[1][0] or v[1][1]),
                 key=lambda v: (-v[1][0], -v[1][1], v[0]))
    if bad:
        print("non-resumes outside their bin, by category (called resume / retake / pages):")
        for category, (t, h, n) in bad:
            print(f"  {category:<24}{t:>4} /{h:>4} /{n:>4}")

    out = DATA / "prepared" / f"{split}_mistakes.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "category", "label", "p_resume", "cs_rule", "action"])
        for r in rows:
            if not r["label"]:
                fine = ("non_resume_bin",)
            elif r["category"] in CS_CATEGORIES:
                fine = ("cs_bin",)
            elif r["category"] in OTHER_CATEGORIES:
                fine = ("non_cs_bin",)
            else:
                fine = called
            if r["action"] not in fine:
                w.writerow([r["id"], r["source"], r["category"], r["label"],
                            f"{r['p']:.3f}", int(r["cs"]), r["action"]])
    print(f"mistakes written to {out.relative_to(DATA.parent)}")


def train():
    """
    Fit the classifier, save it to MODEL and report on validation pages.

    Classifier: TF-IDF of word unigrams and bigrams (min_df=3, alphabetic tokens of 2 or
    more characters, "+" allowed after the first) joined with layout_features(), followed
    by logistic regression (C=1.0, max_iter=2000, class_weight="balanced"). Training data
    is the train split from load_split() plus load_extra().
    Balanced class weights multiply each page's loss by n / (2 * pages in its class), so
    the two classes carry equal total weight even though resumes outnumber other pages.

    Writes:
        joblib file MODEL with key "clf", and the validation mistakes file described in
        report().
    """
    rows = load_split("train")
    extra_t, extra_y = load_extra()
    texts = [r["text"] for r in rows] + extra_t
    labels = [r["label"] for r in rows] + extra_y
    print(f"classifier training pages: {sum(labels)} resumes, "
          f"{len(labels) - sum(labels)} other ({len(extra_t)} from your own text files)")
    clf = Pipeline([
        ("features", FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, stop_words=None,
                                      token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+]+\b")),
            ("layout", FunctionTransformer(layout_features)),
        ])),
        ("logreg", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
    ]).fit(texts, labels)

    joblib.dump({"clf": clf}, MODEL)
    report(clf, "validation")


def rejection(score, f):
    """
    Compute the required score and select a reason string.

    required = max(95.0, score + 0.1), rounded to 1 decimal, so it is always above the
    score. For scores of 90 or more the reason is fixed. Otherwise one reason is chosen
    with random.choice (unseeded) from those whose condition holds (a part below its
    maximum) plus one unconditional fallback. A missing projects section is never given as
    a reason, because it is not scored.

    Args:
        score: total_score() output, 0-100.
        f: list as returned by parse().

    Returns:
        (required_score, reason).
    """
    required = round(max(95.0, score + 0.1), 1)
    education, experience, projects = f
    if score >= 90:
        return required, "Overqualified"
    reasons = []
    if education < PART_MAX["education"]:
        reasons.append("We were hoping for one more degree than you have.")
    if experience == 0:
        reasons.append("No work experience found. We only hire new grads who have had three jobs.")
    elif experience < PART_MAX["experience"]:
        reasons.append(f"Your experience is a {experience} out of 10. We imagined an 11.")
    if 0 < projects < PART_MAX["projects"]:
        reasons.append(f"Your projects scored {projects} of 8. The intern we imagined shipped 47.")
    reasons.append("We went with a candidate who does not exist.")
    return required, random.choice(reasons)


def judge(text, model, ok=True):
    """
    Choose an action for one page.

    Decision order:
    1. "retake" if ok is False or the text has fewer than 15 whitespace-separated tokens.
    2. p = classifier probability of the resume class.
    3. "retake" if LOW < p < HIGH.
    4. "non_resume_bin" if p <= LOW.
    5. "non_cs_bin" if the page is a resume and is_cs() is False.
    6. Otherwise "cs_bin": parse() and total_score() rate the resume, and rejection()
       supplies the required score and reason.

    Args:
        text: page text.
        model: dict loaded from MODEL, with key "clf".
        ok: OCR quality flag from scan_ocr.py.

    Returns:
        Dict with "action" and "reason". "p_resume" is added once the classifier has run.
        "kind" ("cs_resume", "other_resume" or "not_resume") is added unless the action is
        "retake". "score" (0-100), "points" (out of 28), "required" and "parts" are added
        for "cs_bin".
    """
    if not ok or len(text.split()) < 15:
        return {"action": "retake", "reason": "Page unreadable. Even the camera gave up."}
    p = float(model["clf"].predict_proba([text])[0, 1])
    action = action_for(p, is_cs(text))
    if action == "retake":
        return {"action": "retake", "p_resume": round(p, 3), "reason": "Unsure what this is."}
    if action == "non_resume_bin":
        return {"action": "non_resume_bin", "kind": "not_resume", "p_resume": round(p, 3),
                "reason": "Not a resume. It survives."}
    if action == "non_cs_bin":
        return {"action": "non_cs_bin", "kind": "other_resume", "p_resume": round(p, 3),
                "reason": "Not computer science. You get a different pile."}
    f = parse(text)
    score = total_score(f)
    required, reason = rejection(score, f)
    return {"action": "cs_bin", "kind": "cs_resume", "p_resume": round(p, 3), "score": score,
            "points": round(earned_points(f), 1), "required": required,
            "parts": dict(zip(FEATURES, f)), "reason": reason}


def main():
    """
    Command-line entry point with subcommands train, test and judge.

    train: imports this file as module `judge` before training, so pickled function
    references resolve from any importing script.

    test: loads MODEL and runs report() on the test split. Use it after settings are
    final, so the test figures stay unbiased.

    judge: reads the given file, or stdin if none. If the input is JSON containing "text"
    and "ok" (scan_ocr.py output), those fields are used; otherwise the input is treated as
    plain text with ok=True. Loads MODEL and prints the result of judge() as JSON.

    test and judge exit with status 1 if MODEL does not exist. Only load model files you
    created, because joblib.load can execute code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["train", "test", "judge"])
    ap.add_argument("file", nargs="?", help="text file; omit to read scan_ocr.py output on stdin")
    a = ap.parse_args()
    if a.command == "train":
        import judge as module   # so the saved model loads from any script
        return module.train()
    if not MODEL.exists():
        sys.exit("No model yet: run  python judge.py train")
    if a.command == "test":
        return report(joblib.load(MODEL)["clf"], "test")
    raw = Path(a.file).read_text() if a.file else sys.stdin.read()
    ok = True
    try:
        scan = json.loads(raw)
        raw, ok = scan["text"], scan["ok"]
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    print(json.dumps(judge(raw, joblib.load(MODEL), ok), indent=2))


if __name__ == "__main__":
    main()
