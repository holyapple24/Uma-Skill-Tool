#!/usr/bin/env python3
"""
Build a skill_tree.json (UmaExtractor/skill_extract.py layout) from a screen
recording of the Uma Musume skill-learning list.

Usage:  python skill_video_to_json.py recording.mp4 [--out DIR] [--fps 2]
Needs:  ffmpeg, tesseract, and  pip install opencv-python pytesseract numpy

Outputs in DIR:
  skill_tree.json     acquired_skills + buyable_skills (real skillIds are NOT
                      known from video; negative placeholders are used)
  skill_report.json   per-skill confidence and anything that needs checking
"""
import argparse, collections, difflib, json, math, os, re, subprocess, sys, tempfile
import cv2, numpy as np, pytesseract

# Layout calibrated on a 1180x2556 iPhone recording; coordinates are scaled
# automatically for other widths of the same aspect ratio.
REF_W = 1180
P_TOP, P_BOT = 960, 2035          # skill list panel (card area)
CARD_MIN_H = 255                  # a complete card is ~272 px tall
HINT_PCT_TO_LVL = {10: 1, 20: 2, 30: 3, 35: 4, 40: 5}


def rnd(x):
    return math.floor(x + 0.5)


def extract_frames(video, fps, folder):
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf",
                    f"fps={fps},scale={REF_W}:-2", os.path.join(folder, "f_%04d.png")],
                   check=True)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png"))


def segment(img):
    rgb = img[P_TOP:P_BOT, 100:1080].astype(int)
    white = rgb.min(axis=2) >= 244
    iscard = white.mean(axis=1) < 0.45
    segs, start = [], None
    for i, v in enumerate(iscard):
        if v and start is None:
            start = i
        if not v and start is not None:
            segs.append((start + P_TOP, i + P_TOP)); start = None
    if start is not None:
        segs.append((start + P_TOP, len(iscard) + P_TOP))
    return [s for s in segs if s[1] - s[0] > 150]


def ocr_digits(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return pytesseract.image_to_string(
        g, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()


def ocr_cost(img):
    """Cost digits are dark on a light box; thresholding is steadier than gray OCR."""
    m = (img.max(axis=2) < 150).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v = pytesseract.image_to_string(
        255 - m, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
    return v if v else ocr_digits(img)


def ocr_dark_text(img, psm=7):
    m = (img.max(axis=2) < 140).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return pytesseract.image_to_string(255 - m, config=f"--psm {psm}").strip()


MARKS = {"○": "○", "O": "○", "0": "○", "Q": "○",
         "◎": "◎", "©": "◎", "@": "◎", "®": "◎",
         "×": "×", "x": "×", "X": "×"}


def parse_name(raw):
    """Split the OCR'd title into (name, mark); mark is ○, ◎, × or ''."""
    raw = raw.replace("\n", " ").strip()
    mark = ""
    m = re.search(r"\s+(.)\s*[.:;=]*$", raw)
    if m and m.group(1) in MARKS:
        mark = MARKS[m.group(1)]
        raw = raw[:m.start()]
    raw = re.sub(r"[\s.:;=|_]+$", "", raw)
    return raw.strip(), mark


def circle_kind(img, y0):
    """Tell ○ (hollow) from ◎ (has an inner ring/dot) by shape, not OCR.
    OCR confuses them (often reads ○ as ©), so look at the last glyph's centre."""
    c = img[y0 + 12:y0 + 66, 225:845]
    m = (c.max(axis=2) < 140).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = sorted([st[i] for i in range(1, n) if st[i][4] > 15], key=lambda r: r[0])
    if not comps:
        return "○"
    x, y, w, h, _ = comps[-1]
    inner = m[y + int(h * 0.3):y + int(h * 0.7), x + int(w * 0.3):x + int(w * 0.7)]
    return "◎" if inner.size and inner.mean() > 0.15 else "○"


def card_fields(img, y0, y1):
    name_raw = ocr_dark_text(img[y0 + 12:y0 + 66, 225:845])
    name, mark = parse_name(name_raw)
    if mark in ("○", "◎"):
        mark = circle_kind(img, y0)
    cimg = img[y0 + 95:y0 + 175, 880:1040]
    costs = [v for v in (ocr_cost(cimg), ocr_digits(cimg)) if v.isdigit() and len(v) >= 2]

    badge = img[max(0, y0 - 12):y0 + 95, 840:1100]
    hsv = cv2.cvtColor(badge, cv2.COLOR_RGB2HSV)
    orange = ((hsv[..., 0] >= 6) & (hsv[..., 0] <= 16) &
              (hsv[..., 1] > 150) & (hsv[..., 2] > 200)).sum()
    pct, hint_ok = 0, True
    if orange > 1500:
        m = (badge.min(axis=2) > 225).astype(np.uint8) * 255
        m = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        txt = pytesseract.image_to_string(255 - m, config="--psm 6")
        mp = re.search(r"(\d{2})\s*[%°]", txt)
        if mp and int(mp.group(1)) in HINT_PCT_TO_LVL:
            pct = int(mp.group(1))
        elif re.search(r"max", txt, re.I):
            pct = 40
        else:
            hint_ok = False

    pill = img[y0:y1, 900:1110]
    obtained = ((pill[..., 0] > 215) & (pill[..., 1] < 110) &
                (pill[..., 2] > 70) & (pill[..., 2] < 170)).sum() > 1500
    mid = img[y0 + 40:y1 - 40, 230:800]
    gold = (((mid[..., 0] > 240) & (mid[..., 1] > 195) & (mid[..., 1] < 235) &
             (mid[..., 2] < 150)).mean()) > 0.25
    hsv_mid = cv2.cvtColor(img[y0 + 30:y1 - 30, 230:830], cv2.COLOR_RGB2HSV).reshape(-1, 3)
    hue, sat = np.median(hsv_mid[:, 0]), np.median(hsv_mid[:, 1])
    purple = bool((not obtained) and (not gold) and 125 <= hue <= 165 and sat >= 28)
    evo = False
    if gold:
        r = img[max(0, y0 - 22):y0 + 26, 55:420].astype(int)
        outline = (r[..., 0] > 170) & (r[..., 1] > 60) & (r[..., 1] < 140) & (r[..., 2] < 70)
        evo = bool(outline.sum() > 60)    # orange outline of the "Ready to evolve!" label
    return dict(name=name, mark=mark, purple=purple, costs=costs, pct=pct, hint_ok=hint_ok,
                obtained=bool(obtained), gold=bool(gold), evo=evo)


def read_skill_points(frames):
    votes = collections.Counter()
    for f in frames[:: max(1, len(frames) // 6)]:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        v = ocr_digits(img[845:900, 880:1020])
        if v.isdigit() and 2 <= len(v) <= 5:
            votes[int(v)] += 1
    return votes.most_common(1)[0][0] if votes else None


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_group(groups, name):
    n = norm(name)
    best, score = None, 0.0
    for g in groups:
        r = difflib.SequenceMatcher(None, n, g["key"]).ratio()
        if r > score:
            best, score = g, r
    return best if score >= 0.82 else None


def vote(values):
    values = [v for v in values if v not in ("", None)]
    return collections.Counter(values).most_common(1)[0][0] if values else None


def build(frames):
    groups = []                     # ordered list of skill groups
    for f in frames:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        prev = None
        for y0, y1 in segment(img):
            if y0 <= P_TOP + 3 or y1 >= P_BOT - 3 or (y1 - y0) < CARD_MIN_H:
                continue            # partially visible card
            c = card_fields(img, y0, y1)
            if len(norm(c["name"])) < 3:
                continue
            g = find_group(groups, c["name"])
            if g is None:
                g = {"key": norm(c["name"]), "obs": []}
                idx = groups.index(prev) + 1 if prev in groups else len(groups)
                groups.insert(idx, g)
            g["obs"].append(c)
            prev = g
    return groups


HERE = os.path.dirname(os.path.abspath(__file__))
MARK_CHARS = "○◎×"


def norm_key(name):
    m = re.search(r"\s*([○◎×])$", name)
    mark = m.group(1) if m else ""
    base = name[:m.start()] if m else name
    return re.sub(r"[^a-z0-9]", "", base.lower()) + mark


def load_id_table():
    """name -> real game skill ID. skill_ids_extra.json (optional) adds or overrides entries."""
    raw = {}
    for fn in ("skill_ids.json", "skill_ids_extra.json"):
        path = os.path.join(HERE, fn)
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    raw.update(json.load(f))
            except (OSError, ValueError):
                pass
    return {norm_key(k): int(v) for k, v in raw.items() if v}


def lookup_id(name, table):
    k = norm_key(name)
    if k in table:
        return table[k]
    mark = k[-1] if k and k[-1] in MARK_CHARS else ""
    cands = [t for t in table if (t[-1] if t and t[-1] in MARK_CHARS else "") == mark]
    best = difflib.get_close_matches(k, cands, n=1, cutoff=0.92)
    return table[best[0]] if best else None


def finalize(groups, sp):
    acquired, buyable, report = [], [], []
    id_table = load_id_table()
    missing_ids = []
    for i, g in enumerate(groups):
        o = g["obs"]
        name = vote([x["name"] for x in o])
        purple = sum(x["purple"] for x in o) > len(o) / 2
        mark = "×" if purple else (vote([x["mark"] for x in o]) or "")
        full_name = f"{name} {mark}" if mark else name
        obtained = sum(x["obtained"] for x in o) > len(o) / 2
        gold = sum(x["gold"] for x in o) > len(o) / 2
        evo = sum(x["evo"] for x in o) > len(o) / 2
        cost = vote([int(c) for x in o for c in x["costs"]])
        pct = vote([x["pct"] for x in o])
        notes = []
        if len(o) < 2: notes.append("seen in only one frame")
        if not obtained and cost is None: notes.append("cost unreadable")
        if len(set(x["name"] for x in o)) > 1: notes.append("name read differently across frames")
        if len({x["mark"] for x in o}) > 1: notes.append("○/◎/× mark read differently across frames")
        if purple and vote([x["mark"] for x in o]) not in ("×", None): notes.append("purple card but OCR mark is not ×")
        if len({x["pct"] for x in o}) > 1: notes.append("hint badge read differently")
        if any(not x["hint_ok"] for x in o): notes.append("hint badge text unclear")
        if obtained:
            sid = lookup_id(full_name, id_table)
            if sid is None:
                missing_ids.append(full_name)
            acquired.append({"skillId": sid if sid is not None else -(1000 + i),
                             "name": full_name, "currentLevel": 1})
            report.append({"name": full_name, "status": "acquired", "notes": notes})
            continue
        pct = pct or 0
        if pct and cost:
            est = cost / (1 - pct / 100)
            cands = [b for b in range(int(est) - 3, int(est) + 4)
                     if rnd(b * (1 - pct / 100)) == cost]
            base = min(cands, key=lambda b: abs(b - est)) if cands else rnd(est)
        else:
            base = cost
        sid = lookup_id(full_name, id_table)
        if sid is None:
            missing_ids.append(full_name)
        buyable.append({"skillId": sid if sid is not None else -(i + 1), "name": full_name, "baseCost": base,
                        "discountedCost": cost, "hintLevel": HINT_PCT_TO_LVL.get(pct, 0),
                        "discountPercent": pct, "rarity": 2 if gold else 1})
        report.append({"name": full_name, "cost": cost, "hint_percent": pct,
                       "gold": gold, "mark": mark, "purple_x_card": purple,
                       "ready_to_evolve": evo,
                       "frames_seen": len(o), "notes": notes})
    return ({"acquired_skills": acquired, "buyable_skills": buyable},
            {"skill_points": sp, "skills_found": len(report),
             "skills_with_real_id": len(report) - len(missing_ids),
             "missing_ids": missing_ids,
             "needs_review": [r for r in report if r["notes"]], "skills": report})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--out", default=".")
    ap.add_argument("--fps", type=float, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(a.video, a.fps, tmp)
        sp = read_skill_points(frames)
        groups = build(frames)
    tree, rep = finalize(groups, sp)
    json.dump(tree, open(os.path.join(a.out, "skill_tree.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(rep, open(os.path.join(a.out, "skill_report.json"), "w"), indent=2, ensure_ascii=False)
    print(f"skill points: {sp}  skills: {rep['skills_found']}  with real ID: "
          f"{rep['skills_with_real_id']}  needs review: {len(rep['needs_review'])}")


if __name__ == "__main__":
    main()
