#!/usr/bin/env python3
"""Steps 2 and 3: 
We want to know if a page is a resume, and if so
Use:  python judge.py train                          # builds model.joblib
      python scan_ocr.py | python judge.py judge     # one scanned page
      python judge.py judge page.txt                 # a text file
Optional real data for training: data/resume/*.txt and data/not_resume/*.txt
"""
import argparse, difflib, json, random, re, sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

import synth

MODEL = Path(__file__).with_name("model.joblib")
HEADINGS = {
    "experience": r"(work |professional )?experience|employment( history)?",
    "education": r"education|academic background",
    "skills": r"(technical )?skills",
}
EMAIL = r"[\w.+-]+@[\w-]+\.\w+"
PHONE = r"\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}"
RANGE = r"\b((?:19|20)\d\d)\s*(?:-|–|—|to)\s*((?:19|20)\d\d|present|current)\b"


def sections(text):
    """
    Split page text into experience, education and skills sections.

    A line is a heading when, after lowercasing and removing every character other than
    a-z and space, it fully matches a pattern in HEADINGS. The lines "summary", "projects"
    and "certifications" end the current section. Lines outside a recognised section are
    dropped. A repeated heading restarts that section.

    Args:
        text: page text with newline-separated lines.

    Returns:
        Dict mapping each detected section name to its body text (possibly empty).
    """
    found, current = {}, None
    for line in text.splitlines():
        clean = re.sub(r"[^a-z ]", "", line.lower()).strip()
        hit = next((k for k, p in HEADINGS.items() if re.fullmatch(p, clean)), None)
        if hit:
            current = hit
            found[current] = []
        elif clean in ("summary", "projects", "certifications"):
            current = None
        elif current:
            found[current].append(line)
    return {k: "\n".join(v) for k, v in found.items()}


def layout_features(texts):
    """
    Compute structural features used by the classifier alongside TF-IDF.

    Columns: email address present (0/1); phone number present (0/1); year ranges found,
    capped at 5 and divided by 5; recognised sections found divided by 3.

    Args:
        texts: iterable of page strings.

    Returns:
        Float array of shape (len(texts), 4).

    Defined at module level so the fitted pipeline can be pickled by joblib.
    """
    return np.array([[len(re.findall(EMAIL, t)) > 0, len(re.findall(PHONE, t)) > 0,
                      min(len(re.findall(RANGE, t, re.I)), 5) / 5, len(sections(t)) / 3]
                     for t in texts], dtype=float)


FEATURES = ["years", "degree", "skills", "quantified", "sections"]


def parse(text):
    """
    Extract the numeric features used for scoring.

    years: sum of (end - start) over year ranges in the experience section. "Present" and
        "current" count as 2026. Negative spans count as 0, overlapping ranges are counted
        separately, and the total is capped at 15.
    degree: highest match in the education section. 4 doctorate, 3 master's,
        2 bachelor's, 1 associate, 0 none.
    skills: number of synth.SKILLS entries found anywhere in the text as whole terms.
        Alphabetic single-word skills of 6 or more letters also match approximately
        (difflib similarity cutoff 0.8) to tolerate OCR errors.
    quantified: count of numbers followed by "%" or "percent", capped at 8.
    sections: number of recognised sections, 0 to 3.

    Args:
        text: page text.

    Returns:
        List [years, degree, skills, quantified, sections], in the order of FEATURES.
    """
    s, low = sections(text), text.lower()
    years = 0
    for a, b in re.findall(RANGE, s.get("experience", ""), re.I):
        end = 2026 if not b.isdigit() else int(b)
        years += max(0, end - int(a))
    edu = s.get("education", "").lower()
    degree = (4 if re.search(r"ph\.?d|doctor", edu) else
              3 if re.search(r"\bm\.s\b|\bmaster|\bm\.?eng", edu) else
              2 if re.search(r"\bb\.s\b|\bbachelor|\bb\.a\b", edu) else
              1 if re.search(r"\ba\.a|associate", edu) else 0)
    words = re.findall(r"[a-z]+", low)
    skills = sum(bool(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", low))
                 # tolerate one OCR slip in longer single words, e.g. "opency"
                 or (len(k) >= 6 and k.isalpha()
                     and bool(difflib.get_close_matches(k, words, n=1, cutoff=0.8)))
                 for k in synth.SKILLS)
    quantified = len(re.findall(r"\d+\s*(?:%|percent)", low))
    return [min(years, 15), degree, skills, min(quantified, 8), len(s)]


def rubric(f):
    """
    Weighted 0-100 score used as the regression target for the scorer.

    Weights: years 35 (saturates at 8), degree 20 (saturates at 4), skills 25 (saturates
    at 10), quantified results 10 (saturates at 4), sections 10 (all 3).

    Args:
        f: feature list as returned by parse().

    Returns:
        Float score.
    """
    years, degree, skills, quantified, n_sections = f
    return (min(years, 8) / 8 * 35 + degree / 4 * 20 + min(skills, 10) / 10 * 25
            + min(quantified, 4) / 4 * 10 + n_sections / 3 * 10)


def load_extra():
    """
    Load optional user-supplied training text.

    Reads *.txt files from data/resume (label 1) and data/not_resume (label 0), relative to
    the current working directory. Undecodable bytes are ignored. Missing folders
    contribute nothing.

    Returns:
        (texts, labels) as two lists of equal length.
    """
    texts, labels = [], []
    for folder, label in (("data/resume", 1), ("data/not_resume", 0)):
        for p in Path(folder).glob("*.txt"):
            texts.append(p.read_text(errors="ignore"))
            labels.append(label)
    return texts, labels


def train():
    """
    Fit the classifier and the scorer and save both to MODEL.

    Classifier: TF-IDF of word unigrams and bigrams (min_df=3, alphabetic tokens of 2 or
    more characters, "+" allowed after the first) joined with layout_features(), followed
    by logistic regression (C=1.0, max_iter=2000). Training data is 600 synthetic resumes
    and 600 synthetic non-resumes (seed 1) plus load_extra(). Accuracy is reported on 400
    new synthetic pages (seed 999).

    Scorer: 800 synthetic resumes (seed 2) converted with parse(). Targets are rubric()
    values plus Gaussian noise (sd 5, seed 3), clipped to 0-100. A random forest (300
    trees, min_samples_leaf=3) and histogram gradient boosting (depth 3, learning rate
    0.05, 200 iterations) are compared by shuffled 5-fold mean absolute error. The model
    with the lower error is refitted on all 800 rows.

    Writes:
        joblib file with keys "clf", "scorer" and "name". Extra data from load_extra()
        affects only the classifier.
    """
    texts, labels = synth.dataset(600, seed=1)
    extra_t, extra_y = load_extra()
    clf = Pipeline([
        ("features", FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, stop_words=None,
                                      token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+]+\b")),
            ("layout", FunctionTransformer(layout_features)),
        ])),
        ("logreg", LogisticRegression(C=1.0, max_iter=2000)),
    ]).fit(texts + extra_t, labels + extra_y)

    test_t, test_y = synth.dataset(200, seed=999)
    print(f"classifier accuracy on fresh synthetic pages: {clf.score(test_t, test_y):.3f}"
          "  (same templates as training: says nothing about real pages)")

    rng = random.Random(2)
    X = np.array([parse(synth.resume(rng)) for _ in range(800)], dtype=float)
    noise = np.random.default_rng(3).normal(0, 5, len(X))      # Gaussian label noise, sd 5
    y = np.clip([rubric(f) for f in X] + noise, 0, 100)
    cv = KFold(5, shuffle=True, random_state=0)
    models = {"random forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
              "boosted trees": HistGradientBoostingRegressor(
                  max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)}
    results = {}
    for name, m in models.items():
        mae = -cross_val_score(m, X, y, cv=cv, scoring="neg_mean_absolute_error")
        results[name] = mae.mean()
        print(f"{name}: 5-fold mean absolute error {mae.mean():.2f} +/- {mae.std():.2f} points")
    best = min(results, key=results.get)
    print(f"using {best} (noise floor is about 5*sqrt(2/pi) = 3.99 points)")
    joblib.dump({"clf": clf, "scorer": models[best].fit(X, y), "name": best}, MODEL)


def rejection(score, f):
    """
    Compute the required score and select a reason string.

    required = max(95.0, score + 0.1), rounded to 1 decimal. For a score with 1 decimal in
    the range 0-100, required is greater than score. For scores of 90 or more the reason is
    fixed. Otherwise one reason is chosen with random.choice (unseeded) from those whose
    condition holds (years < 8, degree < 4, skills < 10, quantified < 4, sections < 3)
    plus one unconditional fallback.

    Args:
        score: scorer output, 0-100.
        f: feature list as returned by parse().

    Returns:
        (required_score, reason).
    """
    required = round(max(95.0, score + 0.1), 1)
    years, degree, skills, quantified, n_sections = f
    if score >= 90:
        return required, "Overqualified. We suspect you would leave."
    reasons = []
    if years < 8:
        reasons.append(f"Entry-level role requires {int(years) + 7} years of experience. You show {int(years)}.")
    if degree < 4:
        reasons.append("We were hoping for one more degree than you have.")
    if skills < 10:
        reasons.append(f"Only {int(skills)} skills listed. The intern we imagined has 47.")
    if quantified < 4:
        reasons.append("Impact not quantified enough. Please be 38% more measurable.")
    if n_sections < 3:
        reasons.append("We could not find a section we never asked for.")
    reasons.append("We went with a candidate who does not exist.")
    return required, random.choice(reasons)


def judge(text, model, ok=True):
    """
    Choose an action for one page.

    Decision order:
    1. "retake" if ok is False or the text has fewer than 15 whitespace-separated tokens.
    2. p = classifier probability of the resume class.
    3. "retake" if 0.35 < p < 0.65.
    4. "leave" if p <= 0.35.
    5. Otherwise "trash": features are scored, the score is clipped to 0-100 and rounded
       to 1 decimal, and rejection() supplies the required score and reason.

    Args:
        text: page text.
        model: dict loaded from MODEL, with keys "clf" and "scorer".
        ok: OCR quality flag from scan_ocr.py.

    Returns:
        Dict with "action" and "reason". "p_resume" is added once the classifier has run;
        "score", "required" and "features" are added for "trash".
    """
    if not ok or len(text.split()) < 15:
        return {"action": "retake", "reason": "Page unreadable. Even the camera gave up."}
    p = float(model["clf"].predict_proba([text])[0, 1])
    if 0.35 < p < 0.65:
        return {"action": "retake", "p_resume": round(p, 3), "reason": "Unsure what this is."}
    if p <= 0.35:
        return {"action": "leave", "p_resume": round(p, 3), "reason": "Not a resume. It survives."}
    f = parse(text)
    score = round(float(np.clip(model["scorer"].predict([f])[0], 0, 100)), 1)
    required, reason = rejection(score, f)
    return {"action": "trash", "p_resume": round(p, 3), "score": score, "required": required,
            "features": dict(zip(FEATURES, f)), "reason": reason}


def main():
    """
    Command-line entry point with subcommands train and judge.

    train: imports this file as module `judge` before training, so pickled function
    references resolve from any importing script.

    judge: reads the given file, or stdin if none. If the input is JSON containing "text"
    and "ok" (scan_ocr.py output), those fields are used; otherwise the input is treated as
    plain text with ok=True. Loads MODEL and prints the result of judge() as JSON. Exits
    with status 1 if MODEL does not exist. Only load model files you created, because
    joblib.load can execute code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["train", "judge"])
    ap.add_argument("file", nargs="?", help="text file; omit to read scan_ocr.py output on stdin")
    a = ap.parse_args()
    if a.command == "train":
        import judge as module   # so the saved model loads from any script
        return module.train()
    if not MODEL.exists():
        sys.exit("No model yet: run  python judge.py train")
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
