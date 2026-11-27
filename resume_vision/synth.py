"""Fake documents for bootstrapping the models. Every person and company here is invented."""
import random

SKILLS = ["python", "c++", "java", "matlab", "fusion 360", "solidworks", "ros", "opencv",
          "arduino", "raspberry pi", "git", "linux", "soldering", "3d printing", "mujoco",
          "scikit-learn", "sql", "excel", "pcb design", "machine learning"]
DEGREES = ["High School Diploma", "A.A.S. Electronics", "B.S. Mechanical Engineering",
           "B.S. Computer Science", "M.S. Robotics", "Ph.D. Mechanical Engineering"]
ROLES = ["Lab Assistant", "Intern", "Technician", "Software Developer", "Design Engineer",
         "Shift Lead", "Barista", "Research Assistant"]
ORGS = ["Example State University", "Sample Manufacturing", "Placeholder Labs",
        "Acme Test Co", "Demo Coffee", "Mock Systems"]
VERBS = ["Built", "Designed", "Tested", "Documented", "Automated", "Repaired", "Led", "Wrote"]
THINGS = ["fixtures", "test scripts", "a data logger", "maintenance records", "a gripper",
          "training guides", "a dashboard", "wiring harnesses"]
HEAD = {"exp": ["EXPERIENCE", "WORK EXPERIENCE", "EMPLOYMENT HISTORY"],
        "edu": ["EDUCATION", "ACADEMIC BACKGROUND"],
        "skl": ["SKILLS", "TECHNICAL SKILLS"]}


def resume(r):
    n = r.randint(100, 999)
    out = [f"APPLICANT {n}", f"applicant{n}@example.com | (555) 010-{r.randint(0, 9999):04d}"]
    if r.random() < .5:
        out += ["SUMMARY", "Motivated candidate seeking to apply hands-on skills."]
    year, jobs = 2026, []
    for _ in range(r.randint(0, 4)):
        start = year - r.randint(1, 3)
        end = "Present" if year == 2026 else str(year)
        jobs.append(f"{r.choice(ROLES)}, {r.choice(ORGS)}, {start} - {end}")
        for _ in range(r.randint(1, 3)):
            tail = f", improving throughput by {r.randint(3, 60)} percent" if r.random() < .35 else ""
            jobs.append(f"{r.choice(VERBS)} {r.choice(THINGS)}{tail}.")
        year = start
    edu = [f"{r.choice(DEGREES)}, {r.choice(ORGS)}, {r.randint(2015, 2028)}"]
    skl = [", ".join(r.sample(SKILLS, r.randint(2, 12)))]
    sections = [("edu", edu), ("exp", jobs), ("skl", skl)]
    r.shuffle(sections)
    for key, body in sections:
        if body:
            out += [r.choice(HEAD[key])] + body
    return "\n".join(out)


def job_ad(r):
    return "\n".join([
        f"{r.choice(ORGS)} is hiring: {r.choice(ROLES)}", "About the role",
        "We are looking for a motivated person to join our team.", "Responsibilities",
        *[f"{r.choice(['Build', 'Test', 'Maintain'])} {r.choice(THINGS)}." for _ in range(3)],
        "Requirements", f"{r.randint(1, 10)}+ years of experience. {r.choice(DEGREES)} preferred.",
        "Skills: " + ", ".join(r.sample(SKILLS, 5)),
        "What we offer: benefits and education assistance.", "Apply online today."])


def cover_letter(r):
    return "\n".join([
        "Dear Hiring Manager,",
        f"I am writing to apply for the {r.choice(ROLES)} position at {r.choice(ORGS)}.",
        f"My experience with {r.choice(SKILLS)} and {r.choice(SKILLS)} makes me a strong fit.",
        f"During my education I {r.choice(VERBS).lower()} {r.choice(THINGS)}.",
        "I would welcome the chance to discuss the role. Thank you for your time.",
        "Sincerely,", f"Applicant {r.randint(100, 999)}"])


def invoice(r):
    rows = [f"{r.choice(THINGS)}  qty {r.randint(1, 9)}  ${r.randint(5, 400)}.00" for _ in range(4)]
    return "\n".join([f"INVOICE #{r.randint(1000, 9999)}", r.choice(ORGS), "Bill to: Sample Customer",
                      *rows, "Subtotal", "Tax", "Total due within 30 days"])


def memo(r):
    return "\n".join([
        "MEMORANDUM", "To: All staff", f"From: {r.choice(ROLES)}",
        f"Subject: {r.choice(THINGS)}",
        f"Starting Monday, please {r.choice(['review', 'update', 'return'])} {r.choice(THINGS)}.",
        f"The {r.choice(ORGS)} education session covers {r.choice(SKILLS)} experience.",
        "Questions can be sent to the front office."])


def article(r):
    return "\n".join([
        f"How {r.choice(SKILLS)} is changing the workshop",
        f"Researchers at {r.choice(ORGS)} say experience matters more than ever.",
        f"The team {r.choice(VERBS).lower()} {r.choice(THINGS)} over {r.randint(2, 18)} months.",
        "Education programs are adapting, according to the report.",
        "Readers can learn more in next week's issue."])


NOT_RESUME = [job_ad, cover_letter, invoice, memo, article]


def dataset(n, seed=0):
    """n resumes and n non-resumes, as (texts, labels)."""
    r = random.Random(seed)
    texts = [resume(r) for _ in range(n)] + [r.choice(NOT_RESUME)(r) for _ in range(n)]
    return texts, [1] * n + [0] * n
