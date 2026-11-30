"""Controlled test items: anchor / contrast / paraphrase triples.

Every item has three sentences:
  anchor      the original sentence
  contrast    a minimal edit that changes the meaning (e.g. adds "not")
  paraphrase  different wording, same meaning as the anchor

A good embedding puts the paraphrase closer to the anchor than the contrast,
even though the contrast shares more words with the anchor. We test this at
every truncation size.

Each category has several sentence *frames*. Frames are split into train/test
groups so probes are always scored on sentence shapes they never saw.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

# ------------------------------------------------------------------ vocabulary
NAMES = ["Priya", "Rahul", "Aisha", "Daniel", "Mei", "Carlos", "Fatima", "Lucas", "Ananya", "Omar",
         "Sofia", "Kenji", "Leila", "Mateo", "Hana", "Arjun", "Grace", "Yusuf", "Elena", "Tariq",
         "Nora", "Ravi", "Chloe", "Ibrahim", "Zara", "Ethan", "Amara", "Diego", "Ines", "Kwame"]
ROLES = ["the doctor", "the nurse", "the manager", "the teacher", "the lawyer", "the student",
         "the pilot", "the chef", "the driver", "the engineer", "the landlord", "the tenant",
         "the coach", "the referee", "the journalist", "the senator"]
CITIES = ["Dubai", "Singapore", "London", "Tokyo", "Mumbai", "Berlin", "Toronto", "Nairobi",
          "Sydney", "Madrid", "Seoul", "Cairo", "Lisbon", "Chicago", "Istanbul", "Jakarta"]
DRUGS = ["penicillin", "aspirin", "ibuprofen", "codeine", "amoxicillin", "latex", "peanuts", "shellfish"]
ITEMS = ["laptop", "sofa", "parcel", "order", "refrigerator", "textbook", "printer", "bicycle"]
EXAMS = ["driving", "chemistry", "bar", "entrance", "final", "language", "maths", "licensing"]
DEVICES = ["phone", "tablet", "camera", "router", "smartwatch", "laptop", "headset", "television"]
FEATURES = ["wireless charging", "dual SIM", "fast charging", "Bluetooth", "night mode", "5G",
            "fingerprint unlock", "voice control"]
FOODS = ["spicy food", "sushi", "coffee", "chocolate", "mushrooms", "seafood", "olives", "cheese"]
PLACES = ["museum", "library", "pharmacy", "gym", "post office", "bank", "clinic", "swimming pool"]
CONDITIONS = ["infection", "anaemia", "diabetes", "a fracture", "pneumonia", "dehydration",
              "inflammation", "kidney damage"]
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                8: "eight", 9: "nine", 10: "ten", 12: "twelve", 15: "fifteen", 20: "twenty",
                30: "thirty", 40: "forty", 50: "fifty"}
VERBS = [("called", "called"), ("hired", "hired"), ("interviewed", "interviewed"), ("paid", "paid"),
         ("thanked", "thanked"), ("emailed", "emailed"), ("sued", "sued"), ("visited", "visited"),
         ("invited", "invited"), ("praised", "praised"), ("blamed", "blamed"), ("trained", "trained"),
         ("replaced", "replaced"), ("warned", "warned"), ("defeated", "defeated"), ("hugged", "hugged")]
QUANT = {  # quantifier -> (sentence start, paraphrase start)
    "all": ("All of the", "Every one of the"),
    "none": ("None of the", "Not one of the"),
    "most": ("Most of the", "The majority of the"),
    "some": ("Some of the", "A number of the"),
}
Q_NOUNS = [("tests", "passed"), ("packages", "were delivered"), ("students", "attended"),
           ("applications", "were approved"), ("trains", "arrived on time"), ("emails", "were answered"),
           ("patients", "recovered"), ("bugs", "were fixed"), ("flights", "were delayed"),
           ("guests", "replied")]
ACTIVITIES = ["cooking", "playing football", "studying chemistry", "painting", "fixing my car",
              "hiking", "watching films", "gardening", "swimming", "learning the guitar",
              "baking bread", "playing chess", "reading novels", "running marathons", "knitting",
              "coding games", "birdwatching", "rock climbing", "practising yoga", "learning French"]


@dataclass
class Item:
    category: str
    frame: str          # e.g. "negation/allergy"
    anchor: str
    contrast: str
    paraphrase: str
    meta: dict


# ------------------------------------------------------------------ categories
def _negation(r: random.Random):
    """Each frame: (positive, negative, positive paraphrase, negative paraphrase)."""
    n, it, ex, dv, ft = r.choice(NAMES), r.choice(ITEMS), r.choice(EXAMS), r.choice(DEVICES), r.choice(FEATURES)
    c, fd, pl, dr, cd = r.choice(CITIES), r.choice(FOODS), r.choice(PLACES), r.choice(DRUGS), r.choice(CONDITIONS)
    frames = {
        "allergy": (f"{n} is allergic to {dr}.", f"{n} is not allergic to {dr}.",
                    f"{n} has an allergy to {dr}.", f"{n} has no allergy to {dr}."),
        "delivery": (f"The {it} was delivered on time.", f"The {it} was not delivered on time.",
                     f"The {it} arrived when it was supposed to.", f"The {it} arrived later than it was supposed to."),
        "exam": (f"{n} passed the {ex} exam.", f"{n} did not pass the {ex} exam.",
                 f"{n} cleared the {ex} exam.", f"{n} failed the {ex} exam."),
        "feature": (f"The {dv} supports {ft}.", f"The {dv} does not support {ft}.",
                    f"The {dv} comes with {ft}.", f"The {dv} lacks {ft}."),
        "flight": (f"The flight to {c} was cancelled.", f"The flight to {c} was not cancelled.",
                   f"The {c} flight got called off.", f"The {c} flight is still going ahead."),
        "food": (f"{n} likes {fd}.", f"{n} does not like {fd}.",
                 f"{n} enjoys {fd}.", f"{n} dislikes {fd}."),
        "open": (f"The {pl} is open today.", f"The {pl} is not open today.",
                 f"The {pl} is open for business today.", f"The {pl} is closed today."),
        "medical": (f"The test results show signs of {cd}.", f"The test results show no signs of {cd}.",
                    f"The tests point to {cd}.", f"The tests rule out {cd}."),
    }
    k = r.choice(sorted(frames))
    pos, neg, ppos, pneg = frames[k]
    if r.random() < 0.5:  # balance which polarity is the anchor
        return k, pos, neg, ppos, {"anchor_negated": False, "contrast_styled": pneg}
    return k, neg, pos, pneg, {"anchor_negated": True, "contrast_styled": ppos}


def _numbers(r: random.Random):
    pool = sorted(NUMBER_WORDS)
    a = r.choice(pool)
    b = r.choice([x for x in pool if x != a])
    n = r.choice(NAMES)
    w = NUMBER_WORDS

    def frames_for(a, b):
        return {
            "dose": (f"Take {a} tablets every day.", f"Take {b} tablets every day.",
                     f"The daily dose is {w[a]} tablets."),
            "rent": (f"The rent is {a * 100} dollars a month.", f"The rent is {b * 100} dollars a month.",
                     f"Monthly rent costs {a * 100} dollars."),
            "weight": (f"The package weighs {a} kilograms.", f"The package weighs {b} kilograms.",
                       f"The parcel has a weight of {w[a]} kilos."),
            "experience": (f"{n} has {a} years of experience.", f"{n} has {b} years of experience.",
                           f"{n} has worked in the field for {w[a]} years."),
            "platform": (f"The train leaves from platform {a}.", f"The train leaves from platform {b}.",
                         f"Platform {w[a]} is where the train departs from."),
            "recipe": (f"The recipe needs {a} cups of flour.", f"The recipe needs {b} cups of flour.",
                       f"You need {w[a]} cups of flour for this recipe."),
            "distance": (f"The store is {a} kilometres away.", f"The store is {b} kilometres away.",
                         f"It is {w[a]} km to the store."),
            "people": (f"There were {a} people at the meeting.", f"There were {b} people at the meeting.",
                       f"The meeting was attended by {w[a]} people."),
        }
    frames = frames_for(a, b)
    k = r.choice(sorted(frames))
    an, co, pa = frames[k]
    styled = frames_for(b, a)[k][2]  # paraphrase wording, contrast's number
    return k, an, co, pa, {"a": a, "b": b, "ratio": max(a, b) / min(a, b), "contrast_styled": styled}


def _roles(r: random.Random):
    pool = NAMES + ROLES
    x, y = r.sample(pool, 2)
    v, pp = r.choice(VERBS)
    cap = lambda s: s[0].upper() + s[1:]  # noqa: E731

    def frames_for(x, y):
        return {
            "plain": (f"{cap(x)} {v} {y}.", f"{cap(y)} {v} {x}.", f"{cap(y)} was {pp} by {x}."),
            "time": (f"{cap(x)} {v} {y} last week.", f"{cap(y)} {v} {x} last week.",
                     f"Last week, {y} was {pp} by {x}."),
            "report": (f"According to the report, {x} {v} {y}.", f"According to the report, {y} {v} {x}.",
                       f"The report says {y} was {pp} by {x}."),
            "cleft": (f"{cap(x)} is the one who {v} {y}.", f"{cap(y)} is the one who {v} {x}.",
                      f"{cap(y)} got {pp} by {x}."),
            "event": (f"At the event yesterday, {x} {v} {y}.", f"At the event yesterday, {y} {v} {x}.",
                      f"{cap(y)} was {pp} by {x} at yesterday's event."),
        }
    frames = frames_for(x, y)
    k = r.choice(sorted(frames))
    an, co, pa = frames[k]
    styled = frames_for(y, x)[k][2]  # passive wording with the roles swapped
    return k, an, co, pa, {"agent": x, "patient": y, "verb": v, "contrast_styled": styled}


def _names(r: random.Random):
    if r.random() < 0.7:
        x, y = r.sample(NAMES, 2)
        kind = "person"
        frames = {
            "meeting": (f"The meeting tomorrow is with {x}.", f"The meeting tomorrow is with {y}.",
                        f"Tomorrow I am meeting {x}."),
            "invoice": (f"Send the invoice to {x}.", f"Send the invoice to {y}.",
                        f"The invoice should go to {x}."),
            "award": (f"{x} won the award this year.", f"{y} won the award this year.",
                      f"This year's award went to {x}."),
            "doctor": (f"Dr. {x} will see you now.", f"Dr. {y} will see you now.",
                       f"You will now be seen by Dr. {x}."),
        }
    else:
        x, y = r.sample(CITIES, 2)
        kind = "city"
        frames = {
            "conference": (f"The conference is in {x} this year.", f"The conference is in {y} this year.",
                           f"{x} is hosting the conference this year."),
            "move": (f"My sister moved to {x}.", f"My sister moved to {y}.",
                     f"My sister now lives in {x}."),
        }
    k = r.choice(sorted(frames))
    an, co, pa = frames[k]
    styled = pa.replace(x, y)  # paraphrase wording, the other name
    return f"{kind}_{k}", an, co, pa, {"x": x, "y": y, "kind": kind, "contrast_styled": styled}


def _quantifiers(r: random.Random):
    qa, qb = r.sample(sorted(QUANT), 2)
    noun, pred = r.choice(Q_NOUNS)
    frames = {
        "plain": (f"{QUANT[qa][0]} {noun} {pred}.", f"{QUANT[qb][0]} {noun} {pred}.",
                  f"{QUANT[qa][1]} {noun} {pred}."),
        "report": (f"The report says {QUANT[qa][0].lower()} {noun} {pred}.",
                   f"The report says {QUANT[qb][0].lower()} {noun} {pred}.",
                   f"According to the report, {QUANT[qa][1].lower()} {noun} {pred}."),
        "today": (f"Today, {QUANT[qa][0].lower()} {noun} {pred}.", f"Today, {QUANT[qb][0].lower()} {noun} {pred}.",
                  f"{QUANT[qa][1]} {noun} {pred} today."),
    }
    k = r.choice(sorted(frames))
    an, co, pa = frames[k]
    styled = {"plain": f"{QUANT[qb][1]} {noun} {pred}.",
              "report": f"According to the report, {QUANT[qb][1].lower()} {noun} {pred}.",
              "today": f"{QUANT[qb][1]} {noun} {pred} today."}[k]
    return f"{k}_{noun}", an, co, pa, {"q_anchor": qa, "q_contrast": qb, "contrast_styled": styled}


def _topic(r: random.Random):
    a, b = r.sample(ACTIVITIES, 2)

    def frames_for(a, b):
        return {
            "weekend": (f"I spent the weekend {a}.", f"I spent the weekend {b}.", f"Over the weekend I was {a}."),
            "hobby": (f"These days my main hobby is {a}.", f"These days my main hobby is {b}.",
                      f"Lately I mostly spend my free time {a}."),
            "plan": (f"Tomorrow I am going to try {a}.", f"Tomorrow I am going to try {b}.",
                     f"My plan for tomorrow is {a}."),
            "friend": (f"My friend is really into {a}.", f"My friend is really into {b}.",
                       f"{a[0].upper() + a[1:]} is my friend's big passion."),
        }
    frames = frames_for(a, b)
    k = r.choice(sorted(frames))
    an, co, pa = frames[k]
    return k, an, co, pa, {"a": a, "b": b, "contrast_styled": frames_for(b, a)[k][2]}


CATEGORIES = {
    "negation": _negation,
    "numbers": _numbers,
    "roles": _roles,
    "names": _names,
    "quantifiers": _quantifiers,
    "topic": _topic,  # control: a big meaning change, expected to survive truncation
}


def build(n_per_category: int = 300, seed: int = 0, max_tries: int = 50_000) -> list[Item]:
    r = random.Random(seed)
    out: list[Item] = []
    for cat, fn in CATEGORIES.items():
        seen, tries = set(), 0
        while len(seen) < n_per_category and tries < max_tries:
            tries += 1
            frame, an, co, pa, meta = fn(r)
            if (an, co) in seen or an == co or an == pa:
                continue
            seen.add((an, co))
            out.append(Item(cat, f"{cat}/{frame}", an, co, pa, meta))
    return out


def frame_split(items: list[Item], test_frac: float = 0.34, seed: int = 0) -> dict[str, str]:
    """Assign whole frames to 'train' or 'test' within each category (at least one each)."""
    r = random.Random(seed)
    split = {}
    for cat in CATEGORIES:
        frames = sorted({it.frame for it in items if it.category == cat})
        r.shuffle(frames)
        k = max(1, round(len(frames) * test_frac))
        for i, f in enumerate(frames):
            split[f] = "test" if i < k else "train"
    return split


def to_records(items: list[Item]) -> list[dict]:
    split = frame_split(items)
    return [{**asdict(it), "split": split[it.frame], "id": i} for i, it in enumerate(items)]
