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
SCRIPT_VERSION = "2026-12-13-d"   # shown in the app so mismatched files are easy to spot

import argparse, collections, difflib, json, math, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_THREAD_LIMIT", "1")     # one tesseract thread per call is much faster
import cv2, numpy as np, pytesseract

WORKERS = max(1, min(4, os.cpu_count() or 1))

# Layout calibrated on a 1180x2556 iPhone recording; coordinates are scaled
# automatically for other widths of the same aspect ratio.
REF_W = 1180
P_TOP, P_BOT = 960, 2035          # skill list panel (card area)
CARD_MIN_H = 255                  # a complete card is ~272 px tall
HINT_PCT_TO_LVL = {10: 1, 20: 2, 30: 3, 35: 4, 40: 5}


def rnd(x):
    return math.floor(x + 0.5)


FRAME_Y0, FRAME_H = 830, 1215     # slice of the scaled frame that holds the SP counter + skill list


def iter_frames(video, fps):
    """Decode the video once, in a pipe, yielding the skill-list part of each sampled frame.
    No image files are written, and OCR can run while ffmpeg keeps decoding."""
    cmd = ["ffmpeg", "-v", "error", "-threads", "0", "-i", video, "-vf",
           f"fps={fps},scale={REF_W}:-2:flags=fast_bilinear,"
           f"crop={REF_W}:{FRAME_H}:0:{FRAME_Y0}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = REF_W * FRAME_H * 3
    buf = np.zeros((FRAME_Y0 + FRAME_H, REF_W, 3), np.uint8)     # absolute coordinates
    n = 0
    try:
        while True:
            raw = bytearray()
            while len(raw) < size:
                chunk = proc.stdout.read(size - len(raw))
                if not chunk:
                    break
                raw += chunk
            if len(raw) < size:
                break
            buf[FRAME_Y0:] = np.frombuffer(raw, np.uint8).reshape(FRAME_H, REF_W, 3)
            n += 1
            yield buf
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if n == 0:
        raise ValueError("Couldn't read the video (or it isn't the expected phone layout).")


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
    return pytesseract.image_to_string(
        255 - m, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()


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
    icon = cv2.cvtColor(img[y0 + 60:y0 + 215, 80:200], cv2.COLOR_RGB2HSV).astype(int)
    red_icon = bool((((icon[..., 0] <= 5) | (icon[..., 0] >= 170)) &
                     (icon[..., 1] > 110) & (icon[..., 2] > 130)).mean() > 0.15)
    evo = False
    if gold:
        r = img[max(0, y0 - 22):y0 + 26, 55:420].astype(int)
        outline = (r[..., 0] > 170) & (r[..., 1] > 60) & (r[..., 1] < 140) & (r[..., 2] < 70)
        evo = bool(outline.sum() > 60)    # orange outline of the "Ready to evolve!" label
    return dict(name=name, mark=mark, purple=purple, red=red_icon, costs=costs, pct=pct, hint_ok=hint_ok,
                obtained=bool(obtained), gold=bool(gold), evo=evo)


def read_skill_points(img):
    """Skill points are the orange number above the list; read it from one frame."""
    v = ocr_digits(img[845:900, 880:1020])
    return int(v) if v.isdigit() and 2 <= len(v) <= 5 else None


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


def card_signature(img, y0):
    """Tiny fingerprint of a card (name, cost box, badge) so a card seen in several frames
    is only OCR'd once."""
    name = (img[y0 + 12:y0 + 66, 225:845].max(axis=2) < 140).astype(np.float32)
    cost = (img[y0 + 95:y0 + 175, 880:1040].max(axis=2) < 150).astype(np.float32)
    badge = cv2.cvtColor(img[max(0, y0 - 12):y0 + 95, 840:1100], cv2.COLOR_RGB2GRAY)
    parts = [cv2.resize(name, (103, 9), interpolation=cv2.INTER_AREA).ravel(),
             cv2.resize(cost, (26, 13), interpolation=cv2.INTER_AREA).ravel(),
             cv2.resize(badge, (26, 10), interpolation=cv2.INTER_AREA).ravel() / 255.0]
    return np.concatenate(parts).astype(np.float32)


SIG_TOL = 0.11           # same card seen again: distance <= ~0.08; different cards: >= ~0.15


def sig_dist(a, b):
    return float(np.abs(a - b).sum() / (np.maximum(a, b).sum() + 1e-6))


def _key(c):
    return (norm(c["name"]), c["mark"], tuple(c["costs"][:1]), c["pct"])


def _confident(c):
    return (len(norm(c["name"])) >= 3 and bool(c["costs"]) and len(set(c["costs"])) == 1
            and c["hint_ok"])


def _best_read(entry):
    counts = collections.Counter(_key(r) for r in entry["reads"])
    top = counts.most_common(1)[0][0]
    return next(r for r in entry["reads"] if _key(r) == top)


def build(frames):
    """frames: iterable of full-coordinate RGB arrays (see iter_frames) or file paths.
    Each distinct card is OCR'd once if both cost readings agree, otherwise again on later
    sightings (up to 3 reads) and the majority wins."""
    groups, cache, prev_gray = [], [], None
    pool = ThreadPoolExecutor(WORKERS)
    try:
        for item in frames:
            img = item if isinstance(item, np.ndarray) else cv2.cvtColor(cv2.imread(item), cv2.COLOR_BGR2RGB)
            small = cv2.resize(cv2.cvtColor(img[P_TOP:P_BOT, 100:1080], cv2.COLOR_RGB2GRAY),
                               (49, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_gray is not None and np.abs(small - prev_gray).mean() < 0.4:
                continue            # nothing moved since the last sampled frame
            prev_gray = small

            cards = []              # [y0, y1, signature, cache entry or None]
            for y0, y1 in segment(img):
                if y0 <= P_TOP + 3 or y1 >= P_BOT - 3 or (y1 - y0) < CARD_MIN_H:
                    continue        # partially visible card
                sig = card_signature(img, y0)
                entry = next((e for e in cache if sig_dist(e["sig"], sig) < SIG_TOL), None)
                cards.append([y0, y1, sig, entry])

            jobs = [k for k, c in enumerate(cards)
                    if c[3] is None or (not c[3]["settled"] and len(c[3]["reads"]) < 3)]
            if len(jobs) > 1 and WORKERS > 1:
                results = list(pool.map(lambda k: card_fields(img, cards[k][0], cards[k][1]), jobs))
            else:
                results = [card_fields(img, cards[k][0], cards[k][1]) for k in jobs]
            for k, c in zip(jobs, results):
                e = cards[k][3]
                if e is None:
                    e = {"sig": cards[k][2], "reads": [c], "settled": _confident(c)}
                    cache.append(e)
                    cards[k][3] = e
                else:
                    e["reads"].append(c)
                    top = collections.Counter(_key(r) for r in e["reads"]).most_common(1)[0][1]
                    e["settled"] = top >= 2 or len(e["reads"]) >= 3

            prev = None
            for _, _, _, e in cards:
                c = _best_read(e)
                if len(norm(c["name"])) < 3:
                    continue
                g = find_group(groups, c["name"])
                if g is None:
                    g = {"key": norm(c["name"]), "obs": []}
                    idx = groups.index(prev) + 1 if prev in groups else len(groups)
                    groups.insert(idx, g)
                g["obs"].append(c)
                prev = g
    finally:
        pool.shutdown(wait=False)
    return groups


HERE = os.path.dirname(os.path.abspath(__file__))
MARK_CHARS = "○◎×"


def norm_key(name):
    m = re.search(r"\s*([○◎×])$", name)
    mark = m.group(1) if m else ""
    base = name[:m.start()] if m else name
    return re.sub(r"[^a-z0-9]", "", base.lower()) + mark


def load_id_table():
    """Game skill IDs. skill_ids.json maps name -> ID (or a list of IDs when several
    skills share a name). Optional skill_ids_extra.json adds/overrides entries."""
    raw = {}
    for fn in ("skill_ids.json", "skill_ids_extra.json"):
        path = os.path.join(HERE, fn)
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    raw.update(json.load(f))
            except (OSError, ValueError):
                pass
    exact, norm, bases = {}, {}, {}
    for name, v in raw.items():
        ids = sorted({int(x) for x in (v if isinstance(v, list) else [v]) if x})
        if ids:
            exact[name] = ids
            norm.setdefault(norm_key(name), set()).update(ids)
            base = re.sub(r"\s*[○◎×]$", "", name)
            bases.setdefault(re.sub(r"[^a-z0-9]", "", base.lower()), base)
    return exact, {k: sorted(v) for k, v in norm.items()}, bases


def snap_name(name, table):
    """Replace an OCR'd base name with the closest known skill name (fixes 'Firra' -> 'Firm')."""
    bases = table[2]
    k = re.sub(r"[^a-z0-9]", "", name.lower())
    if k in bases:
        return bases[k]
    best = difflib.get_close_matches(k, list(bases), n=1, cutoff=0.88)
    return bases[best[0]] if best else name


def lookup_ids(name, table):
    """Candidate IDs for a skill name (empty list if unknown)."""
    exact, norm, _ = table
    if name in exact:
        return exact[name]
    k = norm_key(name)
    if k in norm:
        return norm[k]
    mark = k[-1] if k and k[-1] in MARK_CHARS else ""
    pool = [t for t in norm if (t[-1] if t and t[-1] in MARK_CHARS else "") == mark]
    best = difflib.get_close_matches(k, pool, n=1, cutoff=0.92)
    return norm[best[0]] if best else []


def finalize(groups, sp, add_tiers=False):
    acquired, buyable, report, skipped = [], [], [], []
    id_table = load_id_table()
    exact_ids = id_table[0]
    missing_ids, ambiguous_ids = [], []

    def resolve(full_name, notes):
        ids = lookup_ids(full_name, id_table)
        if not ids:
            missing_ids.append(full_name)
            return None
        if len(ids) > 1:
            ambiguous_ids.append({"name": full_name, "chosen": ids[0], "candidates": ids})
            notes.append(f"several skills share this name (IDs {ids}); used {ids[0]}")
        return ids[0]

    for i, g in enumerate(groups):
        o = g["obs"]
        name = snap_name(vote([x["name"] for x in o]), id_table)
        purple = sum(x["purple"] for x in o) > len(o) / 2
        red = sum(x.get("red", False) for x in o) > len(o) / 2
        mark = "×" if purple else (vote([x["mark"] for x in o]) or "")
        full_name = f"{name} {mark}" if mark else name
        obtained = sum(x["obtained"] for x in o) > len(o) / 2
        gold = sum(x["gold"] for x in o) > len(o) / 2
        evo = sum(x["evo"] for x in o) > len(o) / 2
        if red and not gold and not obtained:
            skipped.append(full_name)          # debuff (red icon) that isn't a gold skill
            continue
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
            sid = resolve(full_name, notes)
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
        sid = resolve(full_name, notes)
        entry = {"skillId": sid if sid is not None else -(i + 1), "name": full_name,
                 "baseCost": base, "discountedCost": cost,
                 "hintLevel": HINT_PCT_TO_LVL.get(pct, 0),
                 "discountPercent": pct, "rarity": 2 if gold else 1}
        buyable.append(entry)
        report.append({"name": full_name, "cost": cost, "hint_percent": pct,
                       "gold": gold, "mark": mark, "purple_x_card": purple,
                       "ready_to_evolve": evo,
                       "frames_seen": len(o), "notes": notes})

        # Tiered skills: the optimizer only considers tiers that are listed, so a ○ skill
        # also gets its ◎ tier, with the same hint level.
        if add_tiers and mark == "○":
            tier_name = f"{name} ◎"
            tier_ids = exact_ids.get(tier_name)
            if tier_ids and not any(b["name"] == tier_name for b in buyable):
                buyable.append({**entry, "skillId": tier_ids[0], "name": tier_name})
                report.append({"name": tier_name, "cost": cost, "hint_percent": pct,
                               "gold": gold, "mark": "◎", "purple_x_card": False,
                               "ready_to_evolve": False, "frames_seen": len(o),
                               "tier_added_from": full_name,
                               "notes": [],
                               "info": "added ◎ tier (same hint level); cost copied from the ○ tier, "
                                       "not read from the screen"})
    tiers_added = sum(1 for r in report if r.get("tier_added_from"))
    return ({"acquired_skills": acquired, "buyable_skills": buyable},
            {"skill_points": sp, "skills_found": len(report) - tiers_added,
             "tiers_added": tiers_added,
             "skills_with_real_id": len(report) - tiers_added - len(missing_ids),
             "missing_ids": missing_ids,
             "ambiguous_ids": ambiguous_ids,
             "skipped_debuffs": skipped,
             "needs_review": [r for r in report if r["notes"]], "skills": report})


def id_table_status():
    """(number of skill names loaded, path or None) - shown in the app so a missing
    skill_ids.json is obvious."""
    exact = load_id_table()[0]
    path = os.path.join(HERE, "skill_ids.json")
    return len(exact), (path if os.path.exists(path) else None)


def video_duration(video):
    """Length of the video in seconds (None if ffprobe can't tell)."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", video], capture_output=True, text=True, timeout=20)
        return float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def analyze_video(video, fps=2, max_frames=400, progress=None, add_tiers=False):
    """Video file -> (skill_tree dict, report dict, skill points).
    progress(fraction 0..1, message) is called as frames are read, if given."""
    sp = None
    dur = video_duration(video)
    expected = min(max_frames, max(1, math.ceil(dur * float(fps)))) if dur else None

    def report_progress(frac, msg):
        if progress:
            progress(min(max(frac, 0.0), 1.0), msg)

    def frames():
        nonlocal sp
        report_progress(0.0, "Reading the video…")
        for i, img in enumerate(iter_frames(video, float(fps))):
            if i >= max_frames:
                break
            if sp is None and i < 4:
                sp = read_skill_points(img)
            if expected:
                report_progress(0.95 * min(i + 1, expected) / expected,
                                f"Reading frame {min(i + 1, expected)} of about {expected}")
            else:
                report_progress(0.95 * (1 - 1 / (1 + i / 20)), f"Reading frame {i + 1}")
            yield img

    groups = build(frames())
    report_progress(0.97, "Matching skills and building the JSON…")
    if not groups:
        raise ValueError("No skill cards found. Record the skill-learning screen, "
                         "scrolling slowly through the whole list.")
    tree, rep = finalize(groups, sp, add_tiers)
    report_progress(1.0, "Done")
    return tree, rep, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--out", default=".")
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--add-tiers", action="store_true",
                    help="also list the ◎ tier of every ○ skill (same hint level)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tree, rep, sp = analyze_video(a.video, a.fps, add_tiers=a.add_tiers)
    json.dump(tree, open(os.path.join(a.out, "skill_tree.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(rep, open(os.path.join(a.out, "skill_report.json"), "w"), indent=2, ensure_ascii=False)
    print(f"skill points: {sp}  skills: {rep['skills_found']}  tiers added: {rep['tiers_added']}  "
          f"with real ID: {rep['skills_with_real_id']}  skipped debuffs: {len(rep['skipped_debuffs'])}  "
          f"needs review: {len(rep['needs_review'])}")


if __name__ == "__main__":
    main()
