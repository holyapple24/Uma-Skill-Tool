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
SCRIPT_VERSION = "2026-12-18-career-f"   # shown in the app so mismatched files are easy to spot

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


def _passthrough_flags():
    """ffmpeg flags that keep the video's own frames (no duplicates); the flag name changed in 5.1."""
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"ffmpeg version\D*(\d+)\.(\d+)", out)
        if m and (int(m.group(1)), int(m.group(2))) >= (5, 1):
            return ["-fps_mode", "passthrough"]
    except (OSError, subprocess.SubprocessError):
        pass
    return ["-vsync", "0"]


def iter_frames(video, fps):
    """Decode the video once, in a pipe, yielding the skill-list part of each sampled frame.
    No image files are written, and OCR can run while ffmpeg keeps decoding."""
    rate = f"fps={fps}," if fps else ""
    native = _passthrough_flags() if not fps else []
    cmd = ["ffmpeg", "-v", "error", "-threads", "0", "-i", video] + native + ["-vf",
           f"{rate}scale={REF_W}:-2:flags=fast_bilinear,"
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
    """Cost digits: Otsu threshold on the grayscale crop, enlarged 3x (100% on 94 test crops)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return pytesseract.image_to_string(
        m, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()


def ocr_cost_mask(img):
    """Second opinion: dark-pixel mask, 3x, lightly blurred (99%)."""
    m = (img.max(axis=2) < 150).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(m, (3, 3), 0)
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


NAME_X0, NAME_X1 = 225, 845


def _name_mask(img, y0):
    """Dark-text mask of the name line. The threshold follows the card's own background (about
    230 on a normal card, about 130 on a grey 'Obtained' card) so both read the same way."""
    reg = img[y0 + 12:y0 + 66, NAME_X0:NAME_X1]
    g = reg.max(axis=2)
    bg = float(np.percentile(g, 80))
    return (g < max(60.0, bg * 0.6)).astype(np.uint8)


def ring_from_components(comps, lo, hi, min_gap=8):
    """◎ is drawn as two concentric rings, so the glyph is two connected components, one inside the other,
    and the 'last' one found is the small inner ring. comps are (x, y, w, h) sorted by x. If the last
    component sits inside the one before it and that one is ring-sized and set apart from the text,
    it's a ◎. Returns ('◎', x of the outer ring) or None."""
    if len(comps) < 3:
        return None
    ix, iy, iw, ih = comps[-1]
    ox, oy, ow, oh = comps[-2]
    inside = ox <= ix and oy <= iy and ox + ow >= ix + iw and oy + oh >= iy + ih
    if not (inside and lo <= ow <= hi and lo <= oh <= hi and 0.78 <= ow / oh <= 1.28):
        return None
    rest = comps[:-2]
    if rest and ox - max(c[0] + c[2] for c in rest) < min_gap:
        return None
    return "◎", ox


def find_mark_gray(reg, lo=22, hi=38):
    """Shape-based ○ / ◎ detection (OCR confuses them with all sorts of characters, especially
    in a soft recording). reg is the max-channel image of one name line. The mark is the last glyph:
    a separate, roughly square, letter-height component with a hollow centre (○) or a dot in it (◎).
    Returns (mark or '', x where the mark starts or None)."""
    m = (reg < float(np.percentile(reg, 80)) * 0.76).astype(np.uint8)    # the ring is lighter than the text
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = sorted([tuple(st[i][:4]) for i in range(1, n) if st[i][4] > 12], key=lambda r: r[0])
    if len(comps) < 3:
        return "", None
    mk = ring_from_components(comps, lo, hi)
    if mk:
        return mk
    x, y, w, h = comps[-1]
    prev_right = max(c[0] + c[2] for c in comps[:-1])
    # frames are all normalised to 1180 px wide, so the ring is always about 23-30 px across
    if not (lo <= h <= hi and lo <= w <= hi and 0.78 <= w / h <= 1.28 and x - prev_right >= 8):
        return "", None
    cx0, cx1 = x + int(w * 0.32), x + int(w * 0.68)
    cy0, cy1 = y + int(h * 0.32), y + int(h * 0.68)
    inner = m[cy0:cy1, cx0:cx1]
    ring = m[y:y + h, x:x + w]
    if ring.size == 0 or ring.mean() < 0.12:
        return "", None                                         # too sparse to be a ring
    if inner.size and inner.mean() > 0.35:
        return "◎", x
    if inner.size and inner.mean() < 0.12:
        return "○", x
    return "", None


def find_mark(img, y0):
    return find_mark_gray(img[y0 + 12:y0 + 66, NAME_X0:NAME_X1].max(axis=2))


LIST_X0, LIST_X1, LIST_Y0, LIST_Y1 = 662, 1120, 805, 1585      # skill rows on the Complete Career Skills tab


def read_list_names(img):
    """Complete Career -> Skills tab: the names of the skills shown in the list, top to bottom.
    Returns [(name, mark, y)]. Section bars (Unique / Passive / ...) are white-on-green and rows
    cut off at the top or bottom of the panel are skipped; they show up whole in another frame."""
    panel = img[LIST_Y0:LIST_Y1, LIST_X0:LIST_X1].max(axis=2)
    rows = np.where((panel < 150).sum(axis=1) >= 5)[0]
    lines = []
    for r in rows:
        if lines and r - lines[-1][1] <= 4:
            lines[-1][1] = int(r)
        else:
            lines.append([int(r), int(r)])
    out = []
    for a, b in lines:
        if not 14 <= b - a <= 40 or a < 14 or b > (LIST_Y1 - LIST_Y0) - 12:
            continue
        crop = img[LIST_Y0 + a - 7:LIST_Y0 + b + 8, LIST_X0:LIST_X1]
        g = crop.max(axis=2)
        mark, mx = find_mark_gray(g, 18, 38)
        m = (g < max(60.0, float(np.percentile(g, 80)) * 0.6)).astype(np.uint8)
        if mx:
            m[:, max(0, mx - 6):] = 0
        txt = pytesseract.image_to_string(255 - cv2.resize(m * 255, None, fx=2, fy=2,
                                                           interpolation=cv2.INTER_CUBIC), config="--psm 7")
        name, omark = parse_name(txt)
        if len(name) >= 3:
            out.append((name, mark or ("×" if omark == "×" else ""), LIST_Y0 + a))
    return out


PSK_Y0, PSK_Y1 = 1330, 2075                     # the grid of owned skills on the Details popup's Skills tab
PSK_COLS = ((140, 486, 486, 582), (690, 1038, 1038, 1132))      # (text x0, x1, 'Lvl n' x0, x1) per column


def read_popup_skill_chips(img):
    """Details popup -> Skills tab: the owned skills, shown as a two-column grid of chips. Long names wrap
    onto two lines and the unique skill shows 'Lvl n' at the right. Returns [(name, mark, level or None)]."""
    out = []
    for tx0, tx1, lx0, lx1 in PSK_COLS:
        g = img[PSK_Y0:PSK_Y1, tx0:tx1].max(axis=2)
        rows = np.where((g < 150).sum(axis=1) >= 5)[0]
        lines = []
        for r in rows:
            if lines and r - lines[-1][1] <= 4:
                lines[-1][1] = int(r)
            else:
                lines.append([int(r), int(r)])
        lines = [(a, b) for a, b in lines if b - a >= 12]
        chips = []                                       # wrapped lines of one chip are close together
        for a, b in lines:
            if chips and a - chips[-1][-1][1] < 45:
                chips[-1].append((a, b))
            else:
                chips.append([(a, b)])
        for chip in chips:
            if chip[0][0] < 12 or chip[-1][1] > (PSK_Y1 - PSK_Y0) - 12:
                continue                                 # cut off by the panel edge: another frame shows it whole
            words, mark = [], ""
            for a, b in chip:
                crop = img[PSK_Y0 + a - 6:PSK_Y0 + b + 7, tx0:tx1]
                gg = crop.max(axis=2)
                mk, mx = find_mark_gray(gg, 18, 38)
                m = (gg < max(60.0, float(np.percentile(gg, 80)) * 0.6)).astype(np.uint8)
                if mx:
                    m[:, max(0, mx - 6):] = 0
                    mark = mk
                txt = pytesseract.image_to_string(255 - cv2.resize(m * 255, None, fx=2, fy=2,
                                                                  interpolation=cv2.INTER_CUBIC), config="--psm 7")
                words.append(txt.strip())
            name, omark = parse_name(" ".join(w for w in words if w))
            if len(name) < 3:
                continue
            level = None
            a0, b0 = chip[0]
            lv = img[PSK_Y0 + a0 - 10:PSK_Y0 + b0 + 10, lx0:lx1].max(axis=2)
            if (lv < 150).sum() >= 40:                   # something printed at the right of the chip: 'Lvl 5'
                lt = pytesseract.image_to_string(
                    255 - cv2.resize((lv < 150).astype(np.uint8) * 255, None, fx=3, fy=3,
                                     interpolation=cv2.INTER_CUBIC), config="--psm 7")
                ml = re.search(r"[Ll]\w{0,2}\s*([1-9])\s*$", lt.strip())
                level = int(ml.group(1)) if ml else None
            out.append((name, mark or ("×" if omark == "×" else ""), level))
    return out


def circle_kind(img, y0):
    mk, _ = find_mark(img, y0)
    return mk or "○"


def _badge_mask(badge, thr, scale):
    """Cream-coloured badge text on orange: the blue channel separates them far better than
    min(R,G,B) does when the recording is soft (text is ~cream, background has almost no blue)."""
    m = (badge[..., 2] > thr).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(m, (3, 3), 0)
    return 255 - m


def read_hint_pct(badge):
    """Read the hint discount from the orange badge ("Hint Lvl 3 / 30% OFF!"). Brightness and
    sharpness differ between recordings, so several blue-channel thresholds are tried; the
    percentage line and the 'Lvl N' line are read separately and must agree when both are read.
    Returns (percent or 0, ok)."""
    hsv = cv2.cvtColor(badge, cv2.COLOR_RGB2HSV)
    orange = (hsv[..., 0] >= 6) & (hsv[..., 0] <= 18) & (hsv[..., 1] > 130) & (hsv[..., 2] > 190)
    rows, cols = np.nonzero(orange)
    if len(rows) > 400:                                   # trim to the badge, then split its two text lines
        r0, r1 = int(np.percentile(rows, 1)), int(np.percentile(rows, 99))
        c0, c1 = int(np.percentile(cols, 1)), int(np.percentile(cols, 99))
        inset = max(2, (c1 - c0) // 14)
        badge = badge[r0 + 2:r1, c0 + inset:c1 - inset]
    h = badge.shape[0]
    mid = int(h * 0.50)
    votes = collections.Counter()
    for thr in (150, 120, 100, 175, 135):
        for scale in (4, 3):
            top = _badge_mask(badge[:mid + 1], thr, scale)
            bot = _badge_mask(badge[mid:], thr, scale)
            pct = lvl = None
            t2 = pytesseract.image_to_string(bot, config="--psm 7")
            mp = re.search(r"(\d{2})\s*[%°8]", t2) or re.search(r"(\d{2})\s*\w?\s*O[FE]", t2)
            if mp and int(mp.group(1)) in HINT_PCT_TO_LVL:
                pct = int(mp.group(1))
            t1 = pytesseract.image_to_string(top, config="--psm 7")
            if re.search(r"m\s*a\s*x", t1, re.I):
                lvl = 5
            else:
                ml = re.search(r"[Ll]\w{0,2}\s*([1-4])\s*$", t1.strip())
                if ml:
                    lvl = int(ml.group(1))
            if pct is None and lvl is None:
                t = pytesseract.image_to_string(_badge_mask(badge, thr, scale), config="--psm 6")
                mp = re.search(r"(\d{2})\s*[%°]", t)
                if mp and int(mp.group(1)) in HINT_PCT_TO_LVL:
                    pct = int(mp.group(1))
                if re.search(r"max", t, re.I):
                    pct = 40
            if lvl is not None and pct is None:
                pct = {v: k for k, v in HINT_PCT_TO_LVL.items()}[lvl]
                votes[pct] += 1                      # level line alone: weaker, one vote
            elif pct is not None and lvl is not None and HINT_PCT_TO_LVL[pct] == lvl:
                votes[pct] += 3                      # both lines agree: strong
            elif pct is not None and lvl is None:
                votes[pct] += 2
            elif pct is not None and lvl is not None:
                votes[pct] += 1                      # disagree: weak vote for the percentage
            if votes and votes.most_common(1)[0][1] >= 3:
                return votes.most_common(1)[0][0], True     # both lines agreed: done, no more passes
        if votes and votes.most_common(1)[0][1] >= 5:
            break
    if not votes:
        return 0, False
    return votes.most_common(1)[0][0], True


def ocr_name_line(img, y0, x1=NAME_X1):
    m = _name_mask(img, y0)[:, :max(1, x1 - NAME_X0)] * 255
    m = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return pytesseract.image_to_string(255 - m, config="--psm 7").strip()


def ocr_desc(img, y0):
    """The card's description text (used only to tell apart skills that share a name)."""
    reg = img[y0 + 72:y0 + 215, NAME_X0:790].max(axis=2)
    bg = float(np.percentile(reg, 80))
    m = (reg < max(60.0, bg * 0.6)).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return " ".join(pytesseract.image_to_string(255 - m, config="--psm 6").split())


def card_fields(img, y0, y1):
    shape_mark, mark_x = find_mark(img, y0)
    name_raw = ocr_name_line(img, y0, (NAME_X0 + mark_x - 6) if mark_x else NAME_X1)
    name, mark = parse_name(name_raw)
    if shape_mark:
        mark = shape_mark
    elif mark in ("○", "◎"):
        mark = ""               # OCR saw a circle that isn't one
    cimg = img[y0 + 95:y0 + 175, 880:1040]
    costs = [v for v in (ocr_cost(cimg), ocr_cost_mask(cimg)) if v.isdigit() and len(v) >= 2]

    badge = img[max(0, y0 - 12):y0 + 95, 840:1100]
    hsv = cv2.cvtColor(badge, cv2.COLOR_RGB2HSV)
    orange = ((hsv[..., 0] >= 6) & (hsv[..., 0] <= 16) &
              (hsv[..., 1] > 150) & (hsv[..., 2] > 200)).sum()
    pct, hint_ok = 0, True
    if orange > 1500:
        pct, hint_ok = read_hint_pct(badge)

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
        if not evo:                       # conditions not met yet: card still shows the "Evo ⓘ" marker
            words = ocr_dark_text(img[y1 - 70:y1 - 6, 60:260]).lower().split()
            evo = bool(words) and difflib.SequenceMatcher(None, words[0], "evo").ratio() >= 0.6
    desc = ""
    try:
        tab = id_table()
        snapped = snap_name(name, tab)
        if len(lookup_ids(f"{snapped} {mark}" if mark else snapped, tab)) > 1:
            desc = ocr_desc(img, y0)           # several skills share this name: the text decides which
    except Exception:
        desc = ""
    return dict(name=name, mark=mark, purple=purple, red=red_icon, costs=costs, pct=pct, hint_ok=hint_ok,
                obtained=bool(obtained), gold=bool(gold), evo=evo, desc=desc)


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
    if c.get("obtained"):
        return len(norm(c["name"])) >= 3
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


_TABLE = None


def id_table():
    global _TABLE
    if _TABLE is None:
        _TABLE = load_id_table()
    return _TABLE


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
    """Replace an OCR'd base name with the closest known skill name (fixes 'Firra' -> 'Firm',
    'Moxte' -> 'Moxie'). A looser match is accepted only when it is clearly the single best one."""
    bases = table[2]
    k = re.sub(r"[^a-z0-9]", "", name.lower())
    if k in bases:
        return bases[k]
    # A sparkle or icon over the card can add junk after a valid name ("Fast-Paced § [i [on"):
    # if the leading words are a known skill and what follows has no real word, keep the leading words.
    toks = name.split()
    for cut in range(len(toks) - 1, 0, -1):
        rest = " ".join(toks[cut:])
        if re.search(r"[A-Za-z]{4,}", rest):
            break
        kk = re.sub(r"[^a-z0-9]", "", " ".join(toks[:cut]).lower())
        if len(kk) >= 5 and kk in bases:
            return bases[kk]
    best = difflib.get_close_matches(k, list(bases), n=1, cutoff=0.88)
    if best:
        return bases[best[0]]
    two = difflib.get_close_matches(k, list(bases), n=2, cutoff=0.78)
    if two and len(k) >= 5:
        r0 = difflib.SequenceMatcher(None, k, two[0]).ratio()
        r1 = difflib.SequenceMatcher(None, k, two[1]).ratio() if len(two) > 1 else 0.0
        if r0 >= 0.78 and r0 - r1 >= 0.1:
            return bases[two[0]]
    return name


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


_INFO = None


def load_skill_info():
    """skill id (str) -> {n: name, d: description, u: 'Uma (Version)' for a unique skill,
    e: 'Uma (Version)' for an evolved skill}. Built from the GameTora archive."""
    global _INFO
    if _INFO is None:
        try:
            with open(os.path.join(HERE, "skill_info.json"), encoding="utf-8") as f:
                _INFO = json.load(f)
        except (OSError, ValueError):
            _INFO = {}
    return _INFO


def identify_uma(acquired):
    """The first obtained skill is the Uma's unique skill, which names the Uma. The card ID
    is embedded in her evolved-skill IDs (evolved id // 1000)."""
    info = load_skill_info()
    for a in acquired:
        e = info.get(str(a["skillId"]))
        if e and e.get("u"):
            key = e["u"]
            cards = {int(i) // 1000 for i, v in info.items() if v.get("e") == key}
            card = next(iter(cards)) if len(cards) == 1 else None
            uid = a["skillId"]
            if card is None and key.endswith("(Original)") and 100001 <= uid <= 109999 and uid % 10 == 1:
                card = (1000 + (uid - 100000) // 10) * 100 + 1
            return {"name": key, "card_id": card, "unique_skill": a["name"], "unique_skill_id": uid}
    return None


_STOP = set("a an the of to in on and or when if with for is are at by than it you your will get as "
            "from that this other another runner runners while after before during his her their its be".split())
_INTENSITY = set("slightly moderately greatly very minimally somewhat considerably extremely "
                 "largely hugely massively barely".split())


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def _desc_features(desc):
    d = desc.lower()
    tags = set()
    m = re.match(r"^([a-z' /]+)・", d)                     # "Pace Chaser/Late Surger・..." style
    if m:
        tags |= {t.strip() for t in m.group(1).split("/")}
        d = d[m.end():]
    tags |= {t.strip() for t in re.findall(r"\(([^)]+)\)", d)}
    d = re.sub(r"\([^)]*\)", " ", d)
    words = {_stem(w) for w in re.findall(r"[a-z']+", d) if w not in _STOP and w not in _INTENSITY}
    return words, tags


def _desc_score(a, b):
    wa, ta = _desc_features(a)
    wb, tb = _desc_features(b)
    score = len(wa & wb) / max(1, len(wa | wb))
    if ta and tb:                                           # same style/distance tag, or not
        score += 0.35 if ta & tb else -0.5
    return score


def pair_evolutions(bases, candidates, threshold=0.12):
    """bases/candidates: lists of descriptions. Best-first one-to-one assignment; because it only
    pairs the Uma's own evolvable skills with the Uma's own evolved skills, elimination handles
    evolutions whose wording changes completely. Returns [(base index, candidate index, score)]."""
    scored = sorted(((_desc_score(b, c), bi, ci) for bi, b in enumerate(bases)
                     for ci, c in enumerate(candidates)), reverse=True)
    used_b, used_c, out = set(), set(), []
    for sc, bi, ci in scored:
        if sc < threshold or bi in used_b or ci in used_c:
            continue
        used_b.add(bi); used_c.add(ci)
        out.append((bi, ci, round(sc, 2)))
    return out


def finalize(groups, sp, add_tiers=False, stitched=False, add_evolved=True, extra_acquired=None):
    acquired, buyable, report, skipped = [], [], [], []
    id_table = load_id_table()
    exact_ids = id_table[0]
    missing_ids, ambiguous_ids = [], []
    evo_names = set()

    def resolve(full_name, notes, desc=""):
        ids = lookup_ids(full_name, id_table)
        if not ids:
            missing_ids.append(full_name)
            return None
        if len(ids) > 1 and desc:
            info_ = load_skill_info()
            scored = sorted(((_desc_score(desc, info_[str(i)]["d"]), i) for i in ids if str(i) in info_),
                            reverse=True)
            if scored and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.08):
                return scored[0][1]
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
        desc = max((x.get("desc", "") for x in o), key=len, default="")
        cost = vote([int(c) for x in o for c in x["costs"]])
        pct = vote([x["pct"] for x in o])
        notes = []
        if len(o) < 2 and not stitched: notes.append("seen in only one frame")
        if any(not x.get("sure", True) for x in o): notes.append("readings disagreed - please check name and cost")
        if not obtained and cost is None: notes.append("cost unreadable")
        if len(set(x["name"] for x in o)) > 1: notes.append("name read differently across frames")
        if len({x["mark"] for x in o}) > 1: notes.append("○/◎/× mark read differently across frames")
        if purple and vote([x["mark"] for x in o]) not in ("×", None): notes.append("purple card but OCR mark is not ×")
        if len({x["pct"] for x in o}) > 1: notes.append("hint badge read differently")
        if any(not x["hint_ok"] for x in o): notes.append("hint badge text unclear")
        if obtained:
            sid = resolve(full_name, notes, desc)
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
        sid = resolve(full_name, notes, desc)
        entry = {"skillId": sid if sid is not None else -(i + 1), "name": full_name,
                 "baseCost": base, "discountedCost": cost,
                 "hintLevel": HINT_PCT_TO_LVL.get(pct, 0),
                 "discountPercent": pct, "rarity": 2 if gold else 1}
        buyable.append(entry)
        if evo:
            evo_names.add(full_name)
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
    # Evolved skills: the first obtained skill is the Uma's unique skill, which tells us which Uma
    # this is; her evolved skills come from her innate gold skills, i.e. the cards marked Evo.
    # Skills read from the Complete Career > Skills tab count too, so a skill that the learn list happens
    # not to show as 'Obtained' (or that was misread there) is still picked up. Matched by skill ID.
    for nm in extra_acquired or []:
        sid_x = resolve(nm, [], "")
        if sid_x is not None and all(a["skillId"] != sid_x for a in acquired):
            acquired.append({"skillId": sid_x, "name": nm, "currentLevel": 1, "source": "complete career skills tab"})
            report.append({"name": nm, "status": "acquired", "notes": ["from the Complete Career Skills tab"]})
    # A tiered skill whose ○/◎ mark couldn't be read: once you own the ○ version the list offers the ◎ one
    # (and the other way round), so if exactly one tier isn't already owned, that's the one on screen.
    have = {a["skillId"] for a in acquired}
    for e in buyable:
        if e["skillId"] >= 0 or " " not in e["name"] or e["name"][-1] in "○◎×":
            continue
        opts = [(m, lookup_ids(f"{e['name']} {m}", id_table)) for m in ("◎", "○")]
        free = [(m, ids[0]) for m, ids in opts if ids and ids[0] not in have]
        if len(free) == 1 and any(ids for _, ids in opts):
            base_name = e["name"]
            e["skillId"], e["name"] = free[0][1], f"{base_name} {free[0][0]}"
            if base_name in missing_ids:
                missing_ids.remove(base_name)
            for r_ in report:
                if r_.get("name") == base_name:
                    r_["name"] = e["name"]
                    r_.setdefault("notes", []).append(
                        f"mark not readable; taken as {free[0][0]} because the other tier is already owned")
    uma = identify_uma(acquired)
    # A unique skill that belongs to a *different* Uma is an inherited one. The game gives those
    # IDs 9xxxxx (unique 110681 -> inherited 910681; checked against a real career dump).
    if uma:
        info_ = load_skill_info()
        for a in acquired:
            e = info_.get(str(a["skillId"]))
            if e and e.get("u") and e["u"] != uma["name"] and 100000 <= a["skillId"] < 200000:
                a["skillId"] = 900000 + a["skillId"] % 100000
                a["inherited_unique"] = True
    evolutions, unmatched = [], []
    if add_evolved and uma and evo_names:
        info = load_skill_info()
        cands = [(int(i), v["n"], v["d"]) for i, v in info.items()
                 if v.get("e") == uma["name"] and "obsolete" not in v["n"].lower()]
        bases = [(k, b) for k, b in enumerate(buyable)
                 if b["name"] in evo_names and b["skillId"] > 0 and str(b["skillId"]) in info]
        pairs = pair_evolutions([info[str(b["skillId"])]["d"] for _, b in bases],
                                [c[2] for c in cands])
        matched = {bi for bi, _, _ in pairs}
        unmatched = [b["name"] for bi, (_, b) in enumerate(bases) if bi not in matched]
        for bi, ci, sc in sorted(pairs, key=lambda p: -bases[p[0]][0]):     # insert back to front
            k, b = bases[bi]
            eid, ename, _ = cands[ci]
            buyable.insert(k + 1, {**b, "skillId": eid, "name": ename, "rarity": 2, "evolvedFrom": b["name"]})
            evolutions.append({"from": b["name"], "to": ename, "to_id": eid, "match_score": sc})
            report.append({"name": ename, "cost": b["discountedCost"], "hint_percent": b["discountPercent"],
                           "gold": True, "mark": "", "purple_x_card": False, "ready_to_evolve": False,
                           "frames_seen": 0, "evolved_from": b["name"], "notes": [],
                           "info": "evolved skill added (conditions assumed met); cost and hint level copied "
                                   "from the skill it evolves from"})
        evolutions.reverse()
    extras = sum(1 for r in report if r.get("tier_added_from") or r.get("evolved_from"))
    tiers_added = sum(1 for r in report if r.get("tier_added_from"))
    return ({"acquired_skills": acquired, "buyable_skills": buyable},
            {"skill_points": sp, "skills_found": len(report) - extras,
             "tiers_added": tiers_added,
             "uma": uma, "evolutions": evolutions, "evolution_unmatched": unmatched,
             "skills_with_real_id": len(report) - extras - len(missing_ids),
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



# ------------------------------------------------------------------ scroll alignment
# The list scrolls rigidly in the recording, so consecutive frames can be aligned exactly. We keep
# a sparse set of aligned frames (each knows how far the list had scrolled), work out where every
# card sits along the whole list, and then read each card from the single clearest frame that
# shows it complete. That works at any scroll speed, and reads are as clean as a still screenshot.
STITCH_FPS = 60
ACCEPT_PX = 260            # keep a frame once the list has moved this far since the last kept frame
Q = 4                      # coarse alignment runs on 1/Q-size thumbnails
ERR_MAX = 18.0             # mean abs gray difference above which an alignment is not trusted
PANEL_H = P_BOT - P_TOP
EDGE = 14                  # a card must be at least this far from the top panel edge to count as fully visible
PITCH = 303                # distance from one card to the next


def _gray(panel):
    return cv2.cvtColor(panel[:, 100:1050], cv2.COLOR_RGB2GRAY)


def _refine_shift(ref_g, cur_g, d0):
    """Integer shift d with cur[y] == ref[y - d], searched around d0 at full resolution."""
    best = (1e9, d0)
    for d in range(d0 - 4, d0 + 5):
        lo, hi = max(0, d), min(PANEL_H, PANEL_H + d)
        if hi - lo < 200:
            continue
        mid = (lo + hi) // 2
        s0, s1 = max(lo, mid - 150), min(hi, mid + 150)
        err = np.abs(ref_g[s0 - d:s1 - d].astype(np.int16) - cur_g[s0:s1].astype(np.int16)).mean()
        if err < best[0]:
            best = (float(err), d)
    return best[1], best[0]


def _global_shift(ref_q, cur_q):
    """Fallback search over every plausible shift on thumbnails (when phase correlation fails)."""
    hq = ref_q.shape[0]
    best = (1e9, 0)
    for dq in range(-(hq - 50), hq - 50):
        lo, hi = max(0, dq), min(hq, hq + dq)
        if hi - lo < 50:
            continue
        err = np.abs(ref_q[lo - dq:hi - dq] - cur_q[lo:hi]).mean()
        if err < best[0]:
            best = (err, dq)
    return best[1] * Q


def _complete_cards(panel):
    """(y0, y1) of cards fully inside a panel image, with room above for the badge/labels."""
    return [(y0, y1) for y0, y1 in segment_panel(panel)
            if y0 >= EDGE and y1 <= PANEL_H - 6 and (y1 - y0) >= CARD_MIN_H]


def segment_panel(panel):
    white = panel[:, 100:1080].min(axis=2) >= 244
    iscard = white.mean(axis=1) < 0.45
    segs, start = [], None
    for i, v in enumerate(iscard):
        if v and start is None:
            start = i
        if not v and start is not None:
            segs.append((start, i)); start = None
    if start is not None:
        segs.append((start, len(iscard)))
    return [s for s in segs if s[1] - s[0] > 150]


def align_frames(frames, progress=None, expected=None):
    """frames: iterable of full-coordinate RGB buffers. Returns (kept, stats); kept is a list of
    dicts {pos, png, sharp, cards} for the frames that were aligned and stored."""
    kept, win = [], None
    stats = {"frames": 0, "aligned": 0, "rejected": 0, "max_step": 0}
    ref = None
    last_d = 0
    buf = None

    def keep(panel, g, pos):
        ok, png = cv2.imencode(".png", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_PNG_COMPRESSION, 1])
        kept.append({"pos": pos, "png": png, "sharp": float(cv2.Laplacian(g, cv2.CV_32F).var()),
                     "cards": _complete_cards(panel)})

    for n, buf in enumerate(frames):
        stats["frames"] += 1
        panel = buf[P_TOP:P_BOT]
        g = _gray(panel)
        q = cv2.resize(g, (g.shape[1] // Q, g.shape[0] // Q), interpolation=cv2.INTER_AREA).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow((q.shape[1], q.shape[0]), cv2.CV_32F)
        if progress and expected and n % 5 == 0:
            progress(min(n + 1, expected) / expected, f"Reading frame {min(n + 1, expected)} of about {expected}")
        if ref is None:
            keep(panel, g, 0)
            ref = {"g": g.copy(), "q": q, "pos": 0}
            continue
        (dx, dy), resp = cv2.phaseCorrelate(ref["q"], q, win)
        d = int(round(dy * Q))
        if abs(d) < ACCEPT_PX:
            last_d = d
            continue
        last_d = 0
        d, err = _refine_shift(ref["g"], g, d)
        if err > ERR_MAX:
            d2 = _global_shift(ref["q"], q)
            d2, err2 = _refine_shift(ref["g"], g, d2)
            if err2 < err:
                d, err = d2, err2
        if err > ERR_MAX:
            stats["rejected"] += 1
            continue
        pos = ref["pos"] - d                     # content moving up == scrolling down
        stats["max_step"] = max(stats["max_step"], abs(d))
        keep(panel, g, pos)
        ref = {"g": g.copy(), "q": q, "pos": pos}
        stats["aligned"] += 1
    if ref is not None and buf is not None and abs(last_d) >= 3:
        # the list came to rest before moving ACCEPT_PX: `buf` still holds the final frame
        panel = buf[P_TOP:P_BOT]
        g = _gray(panel)
        d, err = _refine_shift(ref["g"], g, last_d)
        if err <= ERR_MAX and d != 0:
            keep(panel, g, ref["pos"] - d)
            stats["aligned"] += 1
    if not kept:
        raise ValueError("Couldn't read the video (or it isn't the expected phone layout).")
    return kept, stats


def read_aligned(kept, progress=None):
    """Find each card's place along the list, then OCR it from its clearest frame."""
    # every sighting of a complete card: global position, frame, local position
    sightings = []
    for fi, f in enumerate(kept):
        for y0, y1 in f["cards"]:
            sightings.append((f["pos"] + y0, fi, y0, y1))
    sightings.sort()
    clusters, cur = [], []
    for sg in sightings:
        if cur and sg[0] - cur[-1][0] > 14:
            clusters.append(cur); cur = []
        cur.append(sg)
    if cur:
        clusters.append(cur)

    def choose(cluster):
        """Frames ranked best-first: card well away from the edges, then sharpest."""
        def score(sg):
            _, fi, y0, y1 = sg
            margin = min(y0, PANEL_H - y1)
            return (min(margin, 200) // 40, kept[fi]["sharp"])
        return sorted(cluster, key=score, reverse=True)

    cache = {}

    def frame_img(fi):
        if fi not in cache:
            cache[fi] = cv2.cvtColor(cv2.imdecode(kept[fi]["png"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return cache[fi]

    def read_one(cluster):
        ranked = choose(cluster)
        reads = []
        for _, fi, y0, y1 in ranked[:3]:
            img = np.zeros((PANEL_H, REF_W, 3), np.uint8)
            img[:] = cv2.cvtColor(cv2.imdecode(kept[fi]["png"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            reads.append(card_fields(img, y0, y1))
            if _confident(reads[0]) and len(reads) == 1:
                break
            if collections.Counter(_key(r) for r in reads).most_common(1)[0][1] >= 2:
                break
        counts = collections.Counter(_key(r) for r in reads)
        top = counts.most_common(1)[0][0]
        best = dict(next(r for r in reads if _key(r) == top))
        best["sure"] = _confident(best) or counts[top] >= 2
        return best, cluster[0][0]

    groups, ys = [], []
    pool = ThreadPoolExecutor(WORKERS)
    try:
        for k, (c, gy) in enumerate(pool.map(read_one, clusters)):
            if progress:
                progress(k + 1, len(clusters))
            if len(norm(c["name"])) < 3:
                continue
            # Every cluster is a different spot in the list, so it is a different card. Only merge
            # with the previous card when it sits at (almost) the same spot, i.e. the same card
            # seen again after a small alignment drift. Matching by name alone wrongly merged
            # look-alike skills such as 'Standard Distance' and 'Non-Standard Distance'.
            g = groups[-1] if groups and abs(gy - ys[-1]) < PITCH * 0.5 else None
            if g is None:
                g = {"key": norm(c["name"]), "obs": []}
                groups.append(g)
                ys.append(gy)
            g["obs"].append(c)
    finally:
        pool.shutdown(wait=False)
    # cards that are missing between two neighbours (list scrolled too fast to see them)
    missing = sum(max(0, round((b - a) / PITCH) - 1) for a, b in zip(ys, ys[1:]) if b - a > PITCH * 1.4)
    return groups, {"cards": len(clusters), "suspected_missing_cards": int(missing)}


def video_frame_count(video):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_frames", "-of", "csv=p=0", video],
                             capture_output=True, text=True, timeout=20)
        return int(out.stdout.strip().split(",")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def video_duration(video):
    """Length of the video in seconds (None if ffprobe can't tell)."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", video], capture_output=True, text=True, timeout=20)
        return float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def analyze_video(video, fps=2, max_frames=400, progress=None, add_tiers=False, method="stitch",
                  add_evolved=True):
    """Video file -> (skill_tree dict, report dict, skill points).
    method "stitch" (default) joins the scrolling frames into one long image and reads every
    card from it; "sample" is the older approach of OCR-ing sampled frames at `fps`.
    progress(fraction 0..1, message) is called along the way, if given."""
    def report_progress(frac, msg):
        if progress:
            progress(min(max(frac, 0.0), 1.0), msg)

    if method == "stitch":
        dur = video_duration(video)
        if dur and dur > 240:
            raise ValueError("That video is longer than 4 minutes. Record just the skill list.")
        expected = video_frame_count(video) or (math.ceil(dur * 30) if dur else None)
        sp = None

        def frames():
            nonlocal sp
            for i, img in enumerate(iter_frames(video, None)):
                if sp is None and i < 4:
                    sp = read_skill_points(img)
                yield img

        report_progress(0.0, "Reading the video…")
        kept, stats = align_frames(frames(), lambda f, m: report_progress(0.6 * f, m), expected)
        report_progress(0.6, "Reading the skills…")
        groups, info = read_aligned(
            kept, lambda k, n: report_progress(0.6 + 0.37 * k / max(n, 1), f"Reading skill {k} of {n}"))
        if len(groups) >= 3:
            report_progress(0.97, "Matching skills and building the JSON…")
            tree, rep = finalize(groups, sp, add_tiers, stitched=True, add_evolved=add_evolved)
            rep["stitch"] = {**stats, **info}
            report_progress(1.0, "Done")
            return tree, rep, sp
        # nothing usable came out of stitching (unexpected layout?): fall back to sampling
        report_progress(0.0, "Trying the frame-sampling method…")

    sp = None
    dur = video_duration(video)
    expected = min(max_frames, max(1, math.ceil(dur * float(fps)))) if dur else None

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
                         "scrolling through the whole list.")
    tree, rep = finalize(groups, sp, add_tiers, add_evolved=add_evolved)
    report_progress(1.0, "Done")
    return tree, rep, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--out", default=".")
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--method", choices=["stitch", "sample"], default="stitch")
    ap.add_argument("--no-evolved", action="store_true", help="don't add evolved skills")
    ap.add_argument("--add-tiers", action="store_true",
                    help="also list the ◎ tier of every ○ skill (same hint level)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tree, rep, sp = analyze_video(a.video, a.fps, add_tiers=a.add_tiers, method=a.method,
                                  add_evolved=not a.no_evolved)
    json.dump(tree, open(os.path.join(a.out, "skill_tree.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(rep, open(os.path.join(a.out, "skill_report.json"), "w"), indent=2, ensure_ascii=False)
    print(f"skill points: {sp}  skills: {rep['skills_found']}  tiers added: {rep['tiers_added']}  "
          f"with real ID: {rep['skills_with_real_id']}  skipped debuffs: {len(rep['skipped_debuffs'])}  "
          f"needs review: {len(rep['needs_review'])}")


if __name__ == "__main__":
    main()
