"""Fresh numbers test set: new sentence frames, two paraphrase styles, style-matched contrasts.

None of these frames appear in the main test set. Each item has

  anchor                   "The ticket costs 45 dollars."
  contrast                 "The ticket costs 60 dollars."               (anchor wording, other number)
  paraphrase_words         "A ticket is priced at forty-five dollars."   (number written in words)
  contrast_words           "A ticket is priced at sixty dollars."
  paraphrase_restructured  "You pay 45 dollars for one ticket."          (new wording, digits kept)
  contrast_restructured    "You pay 60 dollars for one ticket."

so we can test (i) a fresh replication of the original numbers result and (ii) whether a
failure is about the number's value or about digits versus words. Every item is meant to be
checked by hand before use (data/numbers_fresh_review.csv).
"""
from __future__ import annotations

import random

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def words(n: int) -> str:
    """English words for 0-999, e.g. 145 -> 'one hundred and forty-five'."""
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + (f"-{ONES[o]}" if o else "")
    h, rest = divmod(n, 100)
    return f"{ONES[h]} hundred" + (f" and {words(rest)}" if rest else "")


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


# frame: (value range, anchor, words paraphrase, restructured paraphrase); {n} = digits, {w} = words
FRAMES = {
    "dose_mg": ((100, 800, 50), "The prescription is {n} mg of ibuprofen.",
                "Ibuprofen is prescribed at {w} milligrams.", "{n} mg of ibuprofen has been prescribed."),
    "oven": ((150, 250, 10), "Set the oven to {n} degrees.",
             "The oven should be heated to {w} degrees.", "Preheat to {n} degrees before baking."),
    "ticket": ((5, 95, 5), "The ticket costs {n} dollars.",
               "A ticket is priced at {w} dollars.", "You pay {n} dollars for one ticket."),
    "age": ((30, 99, 1), "My grandmother is {n} years old.",
            "My grandmother's age is {w}.", "My grandmother turned {n} this year."),
    "floor": ((2, 40, 1), "The office is on floor {n}.",
              "The office is located on level {w}.", "Go up to floor {n} to reach the office."),
    "bus": ((5, 60, 5), "The bus comes every {n} minutes.",
            "There is a bus every {w} minutes.", "Buses run at {n}-minute intervals."),
    "battery": ((5, 95, 5), "The battery is at {n} percent.",
                "{W} percent of the battery is left.", "Battery level: {n}%."),
    "goals": ((3, 60, 1), "Our team scored {n} goals this season.",
              "This season the team got {w} goals.", "Goals scored by our team this season: {n}."),
    "seats": ((12, 90, 1), "The bus has {n} seats.",
              "There are {w} seats on the bus.", "The seating capacity of the bus is {n}."),
    "deadline": ((2, 60, 1), "The report is due in {n} days.",
                 "We have {w} days until the report is due.", "Report deadline: {n} days from now."),
    "speed": ((30, 120, 10), "The speed limit here is {n} km/h.",
              "Here you may drive at most {w} kilometres per hour.", "Maximum speed on this road: {n} km/h."),
    "salary": ((20, 200, 5), "She earns {n} thousand dollars a year.",
               "Her yearly salary is {w} thousand dollars.", "Her annual pay is {n},000 dollars."),
}
BINS = ["close", "medium", "far"]  # ratio < 1.25, 1.25-2, > 2


def _fill(t: str, n: int) -> str:
    return t.format(n=n, w=words(n), W=cap(words(n)))


def _pick_pair(r: random.Random, lo: int, hi: int, step: int, want: str):
    values = list(range(lo, hi + 1, step))
    for _ in range(500):
        a, b = r.sample(values, 2)
        ratio = max(a, b) / min(a, b)
        got = "close" if ratio < 1.25 else "medium" if ratio <= 2 else "far"
        if got == want:
            return a, b, ratio
    return None


def build_fresh(per_frame: int = 10, seed: int = 7) -> list[dict]:
    r = random.Random(seed)
    out = []
    for frame, ((lo, hi, step), an, pw, pr) in FRAMES.items():
        seen = set()
        k = 0
        while len(seen) < per_frame and k < 200:
            want = BINS[len(seen) % 3]
            k += 1
            pick = _pick_pair(r, lo, hi, step, want)
            if pick is None or pick[:2] in seen:
                continue
            a, b, ratio = pick
            seen.add((a, b))
            out.append({"id": len(out), "category": "numbers_fresh", "frame": f"numbers_fresh/{frame}",
                        "a": a, "b": b, "ratio": round(ratio, 3), "ratio_bin": want,
                        "anchor": _fill(an, a), "contrast": _fill(an, b),
                        "paraphrase_words": _fill(pw, a), "contrast_words": _fill(pw, b),
                        "paraphrase_restructured": _fill(pr, a), "contrast_restructured": _fill(pr, b)})
    return out
