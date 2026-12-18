#!/usr/bin/env python3
"""
Build a career_data.json from a screen recording of the end of an Uma Musume career.

The layout follows what umadump (memory reader) writes for an active career: an API-shaped
`single_mode_load_common.chara_info` block. A video only shows part of that data, so only the
fields that can be read from the screen are filled in; everything else is left out (never
guessed). Extra things a video can give that memory dumps don't (the readable name, growth
rates, per-skill costs, confidence notes) live under the separate top-level key `video_extras`.

Screens it understands (it finds them by itself, in any order):
  * Complete Career  (Attributes tab)   fans, aptitudes
  * Umamusume Details popup             stats and their caps, aptitudes, growth rates,
                                        potential level, stars, name
  * Skill learning list (scrolled)      skill points, every skill's cost and hint level,
                                        obtained skills, which Uma it is

Usage:  python career_video_to_json.py recording.mp4 [--out DIR]
Needs:  ffmpeg, tesseract, and  pip install opencv-python-headless pytesseract numpy
"""
SCRIPT_VERSION = "2026-12-18-career-f"

import argparse, collections, copy, difflib, hashlib, time, heapq, importlib.util, json, math, os, re, subprocess, sys

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import cv2, numpy as np, pytesseract

HERE = os.path.dirname(os.path.abspath(__file__))
W, H_REF = 1180, 2556            # every frame is scaled to this (the layout was calibrated on it)


# ------------------------------------------------------------------ the skill-list module
_S = None


def skills_module():
    """skill_video_to_json.py, loaded from disk keyed by its content hash (never a stale copy)."""
    global _S
    if _S is None:
        path = os.path.join(HERE, "skill_video_to_json.py")
        with open(path, "rb") as f:
            digest = hashlib.md5(f.read()).hexdigest()
        spec = importlib.util.spec_from_file_location("skill_video_to_json_" + digest[:10], path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _S = mod
    return _S


# ------------------------------------------------------------------ frame reading
def probe(video):
    """(width, height, duration) of the first video stream."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height:format=duration", "-of", "json", video],
                             capture_output=True, text=True, timeout=30).stdout
        j = json.loads(out)
        st = j["streams"][0]
        return int(st["width"]), int(st["height"]), float(j.get("format", {}).get("duration") or 0) or None
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return None, None, None


def iter_full_frames(video):
    """Every frame of the video, scaled to W x H_REF, as an RGB array. One decode pass, no files."""
    S = skills_module()
    cmd = (["ffmpeg", "-v", "error", "-threads", "0", "-i", video] + S._passthrough_flags() +
           ["-vf", f"scale={W}:{H_REF}:flags=fast_bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = W * H_REF * 3
    try:
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                chunk = raw
                while len(chunk) < size:                       # pipes can return short reads
                    more = proc.stdout.read(size - len(chunk))
                    if not more:
                        break
                    chunk += more
                if len(chunk) < size:
                    break
                raw = chunk
            yield np.frombuffer(raw, np.uint8).reshape(H_REF, W, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def _frac(hsv, h0, h1, s0, v0=0):
    return float(((hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] >= s0) & (hsv[..., 2] >= v0)).mean())


def _hsv(region):
    return cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_RGB2HSV)


def popup_tab(im):
    """Which tab of the Details popup is open: 'conditions' (green on the left) or 'skills' (green on the right)."""
    left = _frac(_hsv(im[1250:1296:2, 60:560:2]), 30, 55, 150)
    right = _frac(_hsv(im[1250:1296:2, 620:1120:2]), 30, 55, 150)
    return "skills" if right > 0.6 and right > left else "conditions"


def classify(im):
    """Which screen is this frame? 'popup' (Umamusume Details), 'cc' (Complete Career, Attributes
    tab), 'cc_skills' (Complete Career, Skills tab), 'learn' (skill list, nothing on top of it) or 'other' (transitions, Control Center...)."""
    if _frac(_hsv(im[270:340:2, 150:1050:2]), 30, 55, 150) > 0.6:           # green popup header
        return "popup"
    if _frac(_hsv(im[735:790:2, 580:840:2]), 30, 55, 150) > 0.7:            # green Attributes tab
        return "cc"
    if _frac(_hsv(im[745:795:2, 880:1130:2]), 30, 55, 150) > 0.7:            # green Skills tab (Complete Career)
        return "cc_skills"
    tag = _hsv(im[850:900:2, 500:650:2]).reshape(-1, 3).mean(0)             # green 'Skill Points' tag
    confirm = _frac(_hsv(im[2100:2150:2, 380:800:2]), 30, 60, 120)          # undimmed Confirm button
    if 44 <= tag[0] <= 90 and tag[1] > 70 and tag[2] > 150 and confirm > 0.8:   # hue varies with the phone's colour handling
        return "learn"
    return "other"


# ------------------------------------------------------------------ OCR helpers
def _dark_mask(img, thr=150, scale=3):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    m = (g < thr).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return 255 - m


def _otsu(img, scale=3):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _ocr(img_bin, cfg):
    return pytesseract.image_to_string(img_bin, config=cfg).strip()


DIGITS = "--psm 7 -c tessedit_char_whitelist=0123456789"


def _int(txt, lo=0, hi=10 ** 9):
    d = re.sub(r"\D", "", txt or "")
    return int(d) if d and lo <= int(d) <= hi else None


# ------------------------------------------------------------------ aptitude letters
GRADE_VALUE = {"G": 1, "F": 2, "E": 3, "D": 4, "C": 5, "B": 6, "A": 7, "S": 8}
APTITUDE_FIELDS = {
    "turf": "proper_ground_turf", "dirt": "proper_ground_dirt",
    "sprint": "proper_distance_short", "mile": "proper_distance_mile",
    "medium": "proper_distance_middle", "long": "proper_distance_long",
    "front": "proper_running_style_nige", "pace": "proper_running_style_senko",
    "late": "proper_running_style_sashi", "end": "proper_running_style_oikomi",
}
# centre of each letter, per screen (frame is 1180 wide)
APT_POPUP = {"turf": (445, 917), "dirt": (652, 917),
             "sprint": (445, 982), "mile": (652, 982), "medium": (860, 982), "long": (1068, 982),
             "front": (445, 1047), "pace": (652, 1047), "late": (860, 1047), "end": (1068, 1047)}
APT_CC = {"turf": (917, 1265), "dirt": (1100, 1265),
          "sprint": (917, 1340), "mile": (1100, 1340), "medium": (917, 1395), "long": (1100, 1395),
          "front": (917, 1482), "pace": (1100, 1482), "late": (917, 1537), "end": (1100, 1537)}


def grade_of_glyph(win):
    """Letter grade (S..G) of an aptitude glyph, from its colour (and, for the two purple-blue
    grades, its shape). Returns (grade or None, confidence note)."""
    h, w = win.shape[:2]
    border = np.concatenate([win[0], win[-1], win[:, 0], win[:, -1]]).astype(int)
    bg = np.median(border, axis=0)
    diff = np.abs(win.astype(int) - bg).max(axis=2)
    mask = diff > 55
    if mask.sum() < 90:
        return None, "no glyph found"
    hsv = _hsv(win)
    sat = float(np.median(hsv[..., 1][mask]))
    if sat < 45:
        return "G", ""
    pix = hsv[..., 0][mask & (hsv[..., 1] > 70)]
    if not len(pix):
        return None, "colourless glyph"
    hue = float(np.median(pix))
    if hue <= 15 or hue >= 176:   # orange (A); red-ish wraps around
        return "A", ""
    if hue <= 32:
        return "S", ""
    if 40 <= hue <= 85:
        return "C", ""
    if 90 <= hue <= 112:
        return "D", ""
    if 113 <= hue <= 160:                      # E and F are both violet: tell them apart by shape
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        gh, gw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)
        bottom = mask[y0 + int(gh * 0.82):y1 + 1, x0:x1 + 1].mean(axis=0)
        wide = float((bottom > 0.5).mean())    # E has a full bottom bar, F only its stem
        return ("E" if wide > 0.6 else "F"), "E/F told apart by shape" if 128 <= hue <= 160 else ""
    if 161 <= hue <= 175:
        return "B", ""
    return None, f"unrecognised hue {hue:.0f}"


def read_aptitudes(img, centres, half=27):
    out, notes = {}, {}
    for key, (cx, cy) in centres.items():
        win = img[cy - half:cy + half, cx - half:cx + half]
        g, note = grade_of_glyph(win)
        out[key] = g
        if note:
            notes[key] = note
    return out, notes


# ------------------------------------------------------------------ the details popup
STAT_NAMES = ["speed", "stamina", "power", "guts", "wiz"]
STAT_COLS = [40, 260, 480, 700, 920]
GROWTH_COLS = [70, 283, 495, 705, 920]


# Condition (chara_effect) IDs. Only the ones confirmed against a real career dump are listed;
# names seen in a video that are not here are reported instead of guessed.
CONDITION_IDS = {"practice perfect ○": 10}
try:        # add more without touching code: put  {"fast learner": <id>}  in condition_ids.json
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "condition_ids.json"), encoding="utf-8") as _f:
        CONDITION_IDS.update({str(k).lower().strip(): int(v) for k, v in json.load(_f).items()
                              if not str(k).startswith("_")})
except (OSError, ValueError):
    pass


def _banner_header(img, a, b):
    """Name printed in the header (top part) of one orange condition banner, with its ○/◎ if it has one."""
    h = b - a
    band = img[a + 4:a + max(40, int(h * 0.42)), 100:1080]
    m = (band[..., 2] > 135).astype(np.uint8)              # cream text on orange: the blue channel separates them
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = sorted([tuple(int(v) for v in st[i][:4]) for i in range(1, n)
                    if st[i][4] > 12 and st[i][3] >= 10],   # thin lines (the divider under the name) aren't glyphs
                   key=lambda c: c[0])
    mark, cut = "", band.shape[1]
    nest = skills_module().ring_from_components(comps, 18, 40, 6)       # ◎ = two concentric rings
    if nest:
        mark, cut = "◎", nest[1] - 4
    elif len(comps) > 3:
        x, y, w, hh = comps[-1]
        gap = x - max(c[0] + c[2] for c in comps[:-1])
        if 0.75 <= w / max(hh, 1) <= 1.3 and hh >= 20 and gap >= 8:
            cut = x - 4
            inner = m[y + int(hh * .32):y + int(hh * .68), x + int(w * .32):x + int(w * .68)]
            mark = "◎" if inner.size and inner.mean() > 0.35 else "○"
    t = _ocr(255 - cv2.resize(m[:, :cut] * 255, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), "--psm 7")
    t = re.sub(r"[^A-Za-z' ]", "", t).strip()
    t = re.sub(r"^(?:[A-Za-z]{1,2}\s+)+(?=[A-Za-z]{3,})", "", t)      # stray specks read as 1-2 letter words
    return f"{t} {mark}".strip() if len(t) >= 4 else None


def read_conditions(img):
    """Every orange condition banner visible under the popup's Conditions tab, top to bottom -> names."""
    hsv = _hsv(img)
    o = (hsv[..., 0] >= 6) & (hsv[..., 0] <= 20) & (hsv[..., 1] > 130) & (hsv[..., 2] > 180)
    rows = np.where(o[1200:2100, 60:74].mean(axis=1) > 0.8)[0] + 1200   # the banners' left padding: no text in it
    segs = []
    for r in rows:
        if segs and r - segs[-1][1] <= 8:
            segs[-1][1] = int(r)
        else:
            segs.append([int(r), int(r)])
    names = []
    for a, b in segs:
        if b - a >= 100:                                    # a whole banner, not a stray orange patch
            nm = _banner_header(img, a, b)
            if nm:
                names.append(nm)
    return names


def read_potential(img):
    """Potential Lvl: the single dark digit just right of the 'Potential Lvl' pill. Found as its own blob
    (digit-sized, dark) instead of OCR-ing a fixed window, which was off by a few pixels from run to run."""
    reg = img[555:645, 893:975]
    m = (reg.max(axis=2) < 135).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if 22 <= h <= 46 and 8 <= w <= 34 and a > 60 and (best is None or a > best[4]):
            best = (x, y, w, h, a)
    if best is None:
        return None
    x, y, w, h, _ = best
    pad = 6
    crop = m[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] * 255
    crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
    crop = 255 - cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return _int(_ocr(crop, "--psm 10 -c tessedit_char_whitelist=12345"), 1, 5)


def read_popup(img):
    """One 'Umamusume Details' frame -> dict of everything readable (None where it isn't)."""
    r = {"stats": {}, "max": {}, "growth": {}}
    for name, x0 in zip(STAT_NAMES, STAT_COLS):
        r["stats"][name] = _int(_ocr(_otsu(img[776:826, x0 + 80:x0 + 218]), DIGITS), 1, 2500)
        mx = _ocr(_otsu(img[826:860, x0 + 85:x0 + 218]), "--psm 7 -c tessedit_char_whitelist=0123456789/")
        r["max"][name] = _int(mx.split("/")[-1] if "/" in mx else mx, 100, 2500)
        # A stat at its cap shows a gold "MAX" badge instead of the number; the value is the cap.
        hsv = _hsv(img[776:826, x0 + 80:x0 + 218])
        gold = ((hsv[..., 0] >= 12) & (hsv[..., 0] <= 30) & (hsv[..., 1] > 70) & (hsv[..., 2] > 170)).mean()
        if gold > 0.15:
            r["stats"][name] = r["max"][name]
    for name, x0 in zip(STAT_NAMES, GROWTH_COLS):
        txt = _ocr(_dark_mask(img[1135:1200, x0:x0 + 210]), "--psm 7 -c tessedit_char_whitelist=0123456789+%")
        m = re.search(r"(\d{1,2})\s*%", txt)
        r["growth"][name] = int(m.group(1)) if m else None
    r["aptitudes"], r["aptitude_notes"] = read_aptitudes(img, APT_POPUP)
    r["potential"] = read_potential(img)
    r["title"] = _ocr(_dark_mask(img[458:508, 650:920]), "--psm 7").strip("[] |>")
    r["name"] = _ocr(_dark_mask(img[512:568, 620:960]), "--psm 7")
    hsv = _hsv(img[655:690, 110:335])
    stars = 0
    for cx in (30, 70, 108, 148, 195):
        s = hsv[:, cx - 14:cx + 14]
        stars += int(((s[..., 0] >= 15) & (s[..., 0] <= 32) & (s[..., 1] > 110) & (s[..., 2] > 180)).mean() > 0.25)
    r["stars"] = stars
    r["conditions"] = read_conditions(img)
    return r


def _vote(values):
    values = [v for v in values if v not in (None, "")]
    if not values:
        return None, 0, 0
    c = collections.Counter(values).most_common(1)[0]
    return c[0], c[1], len(values)


def merge_popups(reads):
    """Majority vote over several popup frames (the popup fades in and has sparkles on it)."""
    out = {"stats": {}, "max": {}, "growth": {}, "aptitudes": {}}
    notes, agree = [], {}
    for grp in ("stats", "max", "growth", "aptitudes"):
        keys = reads[0][grp].keys()
        for k in keys:
            v, top, n = _vote([r[grp].get(k) for r in reads])
            out[grp][k] = v
            agree[f"{grp}.{k}"] = (top, n)
            if v is None:
                notes.append(f"{grp} {k}: could not be read")
            elif n >= 3 and top / n < 0.6:
                notes.append(f"{grp} {k}: frames disagreed ({top} of {n} agree) - please check")
    for k in ("potential", "stars"):
        out[k], top, n = _vote([r[k] for r in reads])
        if out[k] is None:
            notes.append(f"{k}: could not be read")
    for k in ("title", "name"):
        out[k], _, _ = _vote([r[k] for r in reads])
    for name in STAT_NAMES:                                    # sanity: a stat can't pass its cap
        v, m = out["stats"].get(name), out["max"].get(name)
        if v and m and v > m:
            notes.append(f"{name}: {v} is above its cap {m} - please check")
    return out, notes


# ------------------------------------------------------------------ the Complete Career screen
CC_STAT_Y = {"speed": 915, "stamina": 977, "power": 1037, "guts": 1097, "wiz": 1157}   # row centres


def read_cc_stats(img):
    """The five stat numbers on the Complete Career (Attributes) screen. A stat at its cap shows the
    number here too, so this screen alone gives every current stat (caps need the Details popup)."""
    out = {}
    for name, cy in CC_STAT_Y.items():
        out[name] = _int(_ocr(_otsu(img[cy - 27:cy + 27, 915:1040]), DIGITS), 1, 2500)
    return out


def read_cc_skill_points(img):
    """'Skill Pts 2798' on the Skills button of the Complete Career screen (works on both tabs)."""
    g = img[2118:2166, 215:480].max(axis=2)
    m = (g < 150).astype(np.uint8) * 255
    t = pytesseract.image_to_string(255 - cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
                                    config="--psm 7")
    mm = re.search(r"[Pp]ts\W*(\d[\d,.]*)", t) or re.search(r"(\d[\d,.]*)\s*p", t)
    return _int(re.sub(r"\D", "", mm.group(1)), 0, 99999) if mm else None


def read_cc_fans(img):
    """Fan count at the top of the Complete Career screen (the same on the Attributes and Skills tabs)."""
    return _int(_ocr(_otsu(img[648:695, 820:1000]), "--psm 7 -c tessedit_char_whitelist=0123456789,"), 0, 10 ** 10)


def read_cc(img):
    stats = read_cc_stats(img)
    fans = read_cc_fans(img)
    apt, notes = read_aptitudes(img, APT_CC, half=26)
    return {"fans": fans, "aptitudes": apt, "aptitude_notes": notes, "stats": stats, "sp": read_cc_skill_points(img)}


# ------------------------------------------------------------------ one pass over the video
def scan(video, progress=None):
    """Decode the video once. Skill-list frames go to the scroll aligner as they are found;
    popup and Complete Career frames are kept for reading. Returns a dict of everything found."""
    S = skills_module()
    w, h, dur = probe(video)
    if w and h and abs((h / w) - (H_REF / W)) > 0.18 * (H_REF / W):
        raise ValueError(f"This video is {w}x{h}; I expect a portrait phone recording (about 1180x2556 shape).")
    if dur and dur > 240:
        raise ValueError("That video is longer than 4 minutes. Record just the career-end screens.")
    expected = S.video_frame_count(video) or (math.ceil(dur * 30) if dur else None)
    t_scan = time.time()
    found = {"counts": collections.Counter(), "cc": [], "popup": [], "ccs": [], "psk": [], "sp": None}
    popup_heap, cond_heap, cc_seen, learn_seen = [], [], 0, 0
    ccs_prev = ccs_kept = psk_prev = psk_kept = None
    buf = np.zeros((S.FRAME_Y0 + S.FRAME_H, W, 3), np.uint8)

    def learn_frames():
        nonlocal cc_seen, learn_seen, ccs_prev, ccs_kept, psk_prev, psk_kept
        for n, im in enumerate(iter_full_frames(video)):
            if progress and expected and n % 5 == 0:
                progress(SCAN_SHARE * min(n + 1, expected) / expected,
                         f"Reading the video… {int(100 * min(n + 1, expected) / expected)}%")
            kind = classify(im)
            found["counts"][kind] += 1
            if kind == "learn":
                buf[S.FRAME_Y0:] = im[S.FRAME_Y0:S.FRAME_Y0 + S.FRAME_H]
                if found["sp"] is None and learn_seen < 12:
                    found["sp"] = S.read_skill_points(buf)
                learn_seen += 1
                yield buf
            elif kind == "cc":
                if cc_seen % 12 == 0 and len(found["cc"]) < 5:
                    found["cc"].append(im.copy())
                cc_seen += 1
            elif kind == "cc_skills":
                # the list scrolls: keep a frame whenever it is standing still and shows something new
                small = cv2.cvtColor(im[805:1585:4, 662:1120:4], cv2.COLOR_RGB2GRAY).astype(np.int16)
                still = ccs_prev is not None and float(np.abs(small - ccs_prev).mean()) < 2.0
                if still and (ccs_kept is None or float(np.abs(small - ccs_kept).mean()) > 5.0) \
                        and len(found["ccs"]) < 30:
                    found["ccs"].append(im.copy())
                    ccs_kept = small
                ccs_prev = small
            elif kind == "popup":
                # keep the sharpest frames: the popup fades in, so early frames are washed out
                score = float(cv2.cvtColor(im[770:860:3, 40:1140:3], cv2.COLOR_RGB2GRAY).std())
                item = (score, n, im.copy())
                if len(popup_heap) < 5:
                    heapq.heappush(popup_heap, item)
                elif score > popup_heap[0][0]:
                    heapq.heapreplace(popup_heap, item)
                if popup_tab(im) == "conditions":          # conditions only show on that tab: keep its best frames
                    if len(cond_heap) < 4:
                        heapq.heappush(cond_heap, item)
                    elif score > cond_heap[0][0]:
                        heapq.heapreplace(cond_heap, item)
                else:                                      # Skills tab: keep still frames that show something new
                    small = cv2.cvtColor(im[1330:2075:4, 30:1150:4], cv2.COLOR_RGB2GRAY).astype(np.int16)
                    still = psk_prev is not None and float(np.abs(small - psk_prev).mean()) < 2.0
                    if still and (psk_kept is None or float(np.abs(small - psk_kept).mean()) > 4.0) \
                            and len(found["psk"]) < 30:
                        found["psk"].append(im.copy())
                        psk_kept = small
                    psk_prev = small

    try:
        kept, stats = S.align_frames(learn_frames())
    except ValueError:                                  # no skill list in the video
        kept, stats = [], {"frames": sum(found["counts"].values())}
    merged = {x[1]: x for x in popup_heap + cond_heap}          # sharpest overall, plus the sharpest Conditions-tab frames
    found["popup"] = [x[2] for x in sorted(merged.values(), key=lambda t: t[1])]
    found["kept"], found["stats"] = kept, stats
    found["scan_seconds"], found["scan_frames"] = time.time() - t_scan, sum(found["counts"].values())
    return found


# ------------------------------------------------------------------ building the JSON
def hint_skill_id(skill_id):
    """A hint for another Uma's unique skill is an inherited-unique hint: its ID is 9xxxxx
    (Angling and Scheming 100201 -> 900201, group 90020; matches a real career dump)."""
    e = skills_module().load_skill_info().get(str(skill_id))
    if e and e.get("u") and 100000 <= skill_id < 200000:
        return 900000 + skill_id % 100000
    return skill_id


def group_id_of(skill_id):
    """A skill's hint group is its ID without the last digit (○/◎ tiers and the evolved gold
    version of a skill share it); the tier inside the group is the rarity (2 = gold, 1 = normal)."""
    return skill_id // 10


def base_uma_name(full):
    return re.sub(r"\s*\([^)]*\)\s*$", "", full or "").strip()


VIDEO_READABLE = {"card_id", "fans", "skill_point", "speed", "stamina", "power", "guts", "wiz", "max_speed",
                  "max_stamina", "max_power", "max_guts", "max_wiz", "rarity", "talent_level",
                  "skill_array", "skill_tips_array", "chara_effect_id_array"} | set(APTITUDE_FIELDS.values())
FILLER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "filler_template.json")
LIST_FIELDS = ("nickname_id_array", "disable_skill_id_array", "route_race_id_array", "guest_outing_info_array",
               "skill_upgrade_info_array", "evaluation_info_array", "training_level_info_array",
               "support_card_array", "chara_effect_id_array")


def apply_filler(chara, extras):
    """Make the output the same shape as a real umadump career turn. A video can't show the deck, parents,
    race history and so on, but sites that import the file reject anything that isn't a complete turn, so
    every field the video didn't provide is copied from filler_template.json (a real dump, by default).
    Whatever the video did read always wins. Returns (career, names of chara_info fields that are filler)."""
    try:
        with open(FILLER_PATH, encoding="utf-8") as f:
            tmpl = json.load(f)
        base = tmpl["single_mode_load_common"]
        tchara = base["chara_info"]
    except (OSError, ValueError, KeyError):
        for k in LIST_FIELDS:                       # no template shipped: at least keep the lists valid
            chara.setdefault(k, [])
        return {"single_mode_load_common": {"chara_info": chara}, "video_extras": extras}, []
    filled = []
    for k, v in tchara.items():
        if k not in chara:
            chara[k] = copy.deepcopy(v)
            filled.append(k)
    chara_ordered = {k: chara[k] for k in tchara if k in chara}
    chara_ordered.update({k: v for k, v in chara.items() if k not in chara_ordered})
    common = copy.deepcopy(base)
    common["chara_info"] = chara_ordered
    career = {"single_mode_load_common": common}
    if "venus_data_set" in tmpl:
        career["venus_data_set"] = copy.deepcopy(tmpl["venus_data_set"])
    career["video_extras"] = extras                  # kept for the app; export_career() leaves it out of the file
    return career, filled


def export_career(career):
    """The JSON that goes into the file: exactly the game's own keys, nothing added."""
    return {k: v for k, v in career.items() if k != "video_extras"}


def read_cc_skill_names(frames, S):
    """Acquired skills from the Complete Career > Skills tab frames -> (full names, names without an ID).
    A name is accepted when it matches a known skill exactly in one frame or in two or more frames
    (rows are blurry while scrolling, so a single fuzzy read isn't trusted)."""
    table = S.id_table()
    seen = collections.OrderedDict()          # full name -> [frames seen, exact read seen]
    junk = collections.Counter()
    for im in frames:
        for name, mark, _y in S.read_list_names(im):
            key = re.sub(r"[^a-z0-9]", "", name.lower())
            exact = key in table[2]
            full = S.snap_name(name, table)
            full = f"{full} {mark}".strip()
            if S.lookup_ids(full, table):
                rec = seen.setdefault(full, [0, False])
                rec[0] += 1
                rec[1] = rec[1] or exact
            else:
                junk[full] += 1
    names = [n for n, (cnt, exact) in seen.items() if exact or cnt >= 2]
    unmatched = [n for n, c in junk.items() if c >= 2 and len(n) >= 4]
    return names, unmatched


SCAN_SHARE = 0.25          # the video scan is about a quarter of the total time
# Rough seconds of work per item (measured on one machine); the real speed is calibrated from the scan.
W_POPUP, W_CC, W_CCS, W_SKILL, W_FINISH = 1.6, 0.6, 0.5, 0.42, 3.0


def read_popup_skill_names(frames, S):
    """Owned skills from the Details popup's Skills tab -> (full names, {name: level}, names without an ID).
    Same rule as the Complete Career list: accepted when an exact match is seen once or any match twice."""
    table = S.id_table()
    seen = collections.OrderedDict()
    levels, junk = {}, collections.Counter()
    for im in frames:
        for name, mark, level in S.read_popup_skill_chips(im):
            key = re.sub(r"[^a-z0-9]", "", name.lower())
            exact = key in table[2]
            full = f"{S.snap_name(name, table)} {mark}".strip()
            if S.lookup_ids(full, table):
                rec = seen.setdefault(full, [0, False])
                rec[0] += 1
                rec[1] = rec[1] or exact
                if level:
                    levels[full] = level
            else:
                junk[full] += 1
    names = [n for n, (cnt, exact) in seen.items() if exact or cnt >= 2]
    return names, {n: v for n, v in levels.items() if n in names}, [n for n, c in junk.items() if c >= 2 and len(n) >= 4]


def build_career(found, progress=None, add_evolved=True):
    S = skills_module()
    rep = {"screens_found": dict(found["counts"]), "warnings": [], "notes": []}
    popup = cc = None
    # Progress is weighted by how long each step really takes, so the bar moves steadily and the
    # time left is worked out from the work that remains (not from how long the first part took).
    speed = min(4.0, max(0.4, (found.get("scan_seconds", 13.0) / max(found.get("scan_frames", 350), 1)) / 0.036))
    n_pop, n_cc, n_ccs = len(found["popup"]), len(found["cc"]), len(found.get("ccs", []))
    n_psk = len(found.get("psk", []))
    plan = {"total": n_pop * W_POPUP + n_cc * W_CC + (n_ccs + n_psk) * W_CCS
                     + max(1, round(len(found["kept"]) * 1.12)) * W_SKILL + W_FINISH, "done": 0.0}

    def tick(msg, add=0.0):
        plan["done"] += add
        if progress:
            frac = SCAN_SHARE + (1 - SCAN_SHARE) * min(plan["done"] / plan["total"], 0.99)
            progress(frac, msg, max(0.0, plan["total"] - plan["done"]) * speed)

    tick("Reading the screens…")
    if found["popup"]:
        reads = []
        for i, im in enumerate(found["popup"]):
            reads.append(read_popup(im))
            tick(f"Reading the Details popup ({i + 1} of {n_pop})", W_POPUP)
        popup, pn = merge_popups(reads)
        rep["notes"] += [f"popup: {n}" for n in pn]
        rep["popup_frames_read"] = len(reads)
    else:
        rep["warnings"].append("No 'Umamusume Details' popup in the video, so stat caps, growth rates, "
                               "stars and potential level are missing. Tap Details during the recording.")
    if found["cc"]:
        ccs = []
        for i, im in enumerate(found["cc"]):
            ccs.append(read_cc(im))
            tick(f"Reading the Complete Career screen ({i + 1} of {n_cc})", W_CC)
        fans, _, _ = _vote([c["fans"] for c in ccs])
        apt = {k: _vote([c["aptitudes"].get(k) for c in ccs])[0] for k in APTITUDE_FIELDS}
        cc = {"fans": fans, "aptitudes": apt, "sp": _vote([c.get("sp") for c in ccs])[0],
              "stats": {k: _vote([c["stats"].get(k) for c in ccs])[0] for k in STAT_NAMES}}
        if fans is None:
            rep["warnings"].append("Couldn't read the fan count from the Complete Career screen.")
    # the Skills tab of the same screen also shows fans and skill points: use it when the Attributes tab is missing
    if found.get("ccs") and (not cc or cc.get("fans") is None or cc.get("sp") is None):
        f2 = _vote([read_cc_fans(im) for im in found["ccs"]])[0]
        p2 = _vote([read_cc_skill_points(im) for im in found["ccs"]])[0]
        cc = cc or {"fans": None, "aptitudes": {}, "stats": {}, "sp": None}
        if cc.get("fans") is None:
            cc["fans"] = f2
        if cc.get("sp") is None:
            cc["sp"] = p2
    if not found["cc"] and not found["popup"]:
        rep["warnings"].append("Neither the Complete Career Attributes tab nor the Details popup is in the video, "
                               "so the current stats and aptitudes are missing.")
    if cc is None or cc.get("fans") is None:
        rep["warnings"].append("Fans are only shown on the Complete Career screen, which isn't in this video, "
                               "so the fan count is a placeholder.")

    # aptitudes: popup is cleaner; use the Complete Career screen as the check or the fallback
    apt = {}
    for k in APTITUDE_FIELDS:
        a = popup["aptitudes"].get(k) if popup else None
        b = cc["aptitudes"].get(k) if cc else None
        if a and b and a != b:
            rep["notes"].append(f"aptitude {k}: popup says {a}, Complete Career screen says {b}; used the popup")
        apt[k] = a or b
    if any(v is None for v in apt.values()):
        rep["warnings"].append("Some aptitudes couldn't be read: " +
                               ", ".join(k for k, v in apt.items() if v is None))

    # skills
    tree, srep, sp = {"acquired_skills": [], "buyable_skills": []}, None, found["sp"]
    if sp is None and cc and cc.get("sp") is not None:
        sp = cc["sp"]                                   # Skill Pts on the Complete Career screen
    cc_names, cc_unmatched = read_cc_skill_names(found.get("ccs", []), S)
    tick("Reading the Skills tab", n_ccs * W_CCS)
    psk_names, psk_levels, psk_unmatched = read_popup_skill_names(found.get("psk", []), S)
    tick("Reading the Details popup's Skills tab", n_psk * W_CCS)
    if found.get("psk"):
        rep["details_skills_tab"] = {"frames_read": n_psk, "skills": psk_names, "levels": psk_levels,
                                     "unmatched": psk_unmatched}
        rep["warnings"] += [f"The Details popup's Skills tab shows '{n}' but I couldn't match it to a skill ID; "
                            "it was left out of skill_array." for n in psk_unmatched]
    owned_names = list(dict.fromkeys(psk_names + cc_names))     # owned skills seen on either screen
    if found.get("ccs"):
        rep["cc_skills_tab"] = {"frames_read": len(found["ccs"]), "skills": cc_names, "unmatched": cc_unmatched}
        rep["warnings"] += [f"Skills tab shows '{n}' but I couldn't match it to a skill ID; it was left out of "
                            "skill_array." for n in cc_unmatched]
    kept = found["kept"]
    if kept:
        base = plan["done"]

        def skill_progress(k, n):
            plan["total"] = base + n * W_SKILL + W_FINISH      # now the real number of skills is known
            plan["done"] = base + k * W_SKILL
            tick(f"Reading skill {k} of {n}")

        groups, info = S.read_aligned(kept, skill_progress)
        tick("Putting the results together…")
        if len(groups) >= 1:
            tree, srep = S.finalize(groups, sp, False, stitched=True, add_evolved=add_evolved,
                                    extra_acquired=owned_names)
            srep["stitch"] = {**found["stats"], **info}
            if info.get("suspected_missing_cards"):
                rep["warnings"].append(f"The skill list scrolled too fast in places: about "
                                       f"{info['suspected_missing_cards']} skill(s) may be missing.")
    if srep is None and owned_names:                       # no learn list in the video: the Skills tab alone
        tree, srep = S.finalize([], sp, False, stitched=True, add_evolved=False, extra_acquired=owned_names)
        rep["warnings"].append("No skill-learning list in the video, so hint levels and costs are missing "
                               "(acquired skills were read from the Skills tab).")
    if srep is None:
        rep["warnings"].append("No skill list found in the video, so skills and skill points are missing.")
    elif not (found.get("ccs") or found.get("psk")):
        rep["warnings"].append("No Skills tab (Complete Career screen or Details popup) in the video, so skill_array "
                               "comes only from the 'Obtained' cards in the learn list. Open a Skills tab.")
    if sp is None and kept:
        rep["warnings"].append("Couldn't read the skill points.")

    # ---- chara_info, in the field names and encodings umadump uses
    chara = {}
    uma = srep["uma"] if srep else None
    if uma and uma.get("card_id"):
        chara["card_id"] = uma["card_id"]
    # current stats: the Complete Career screen is stable and sharp, so it is the main source; the
    # Details popup fades in and is often shown briefly, so it is the fallback (and the only source of caps)
    for name in STAT_NAMES:
        a = cc["stats"].get(name) if cc else None
        b = popup["stats"].get(name) if popup else None
        if a is not None and b is not None and a != b:
            rep["notes"].append(f"stat {name}: Complete Career screen says {a}, popup says {b}; used {a}")
        if (a if a is not None else b) is not None:
            chara[name] = a if a is not None else b
    if popup:
        for name in STAT_NAMES:
            if popup["max"].get(name) is not None:
                chara["max_" + name] = popup["max"][name]
    conds = []
    if found["popup"]:
        per_frame = [[c.lower() for c in r.get("conditions", [])] for r in reads]
        n_with = sum(1 for p_ in per_frame if p_)
        counts = collections.Counter(c for p_ in per_frame for c in set(p_))
        order = []
        for p_ in per_frame:                        # keep the on-screen order
            for c in p_:
                if c not in order:
                    order.append(c)
        conds = [c for c in order if counts[c] >= max(1, math.ceil(n_with * 0.4))]
        chara["chara_effect_id_array"] = [CONDITION_IDS[c] for c in conds if c in CONDITION_IDS]
        unknown = [c for c in conds if c not in CONDITION_IDS]
        if unknown:
            rep["warnings"].append("Conditions on the Details popup whose game ID isn't known yet (left out of "
                                   "chara_effect_id_array): " + ", ".join(unknown) +
                                   ". Add them to condition_ids.json once you know their IDs.")
    if cc and cc["fans"] is not None:
        chara["fans"] = cc["fans"]
    if popup and popup.get("stars"):
        chara["rarity"] = popup["stars"]
    if popup and popup.get("potential"):
        chara["talent_level"] = popup["potential"]
    for k, field in APTITUDE_FIELDS.items():
        if apt.get(k):
            chara[field] = GRADE_VALUE[apt[k]]
    if sp is not None:
        chara["skill_point"] = sp
    own_unique = uma.get("unique_skill_id") if uma else None
    chara["skill_array"] = []
    for a in tree["acquired_skills"]:
        if a["skillId"] <= 0:
            continue
        level = a["currentLevel"]
        shown = psk_levels.get(a.get("name"))
        if shown:
            level = shown                              # 'Lvl n' printed on the Details popup's Skills tab
        elif own_unique and a["skillId"] == own_unique and chara.get("talent_level"):
            level = chara["talent_level"]          # unique skill level follows Potential Lvl (seen: 5 and 5)
        if own_unique and a["skillId"] == own_unique and not shown and not chara.get("talent_level"):
            rep["notes"].append("unique skill level left at 1: it follows Potential Lvl, which needs the Details popup")
        chara["skill_array"].append({"skill_id": a["skillId"], "level": level})
    chara["skill_array"].sort(key=lambda a: a["skill_id"])
    tips, seen = [], set()
    for b in tree["buyable_skills"]:
        if b["skillId"] <= 0 or b.get("evolvedFrom") or not b["hintLevel"]:
            continue
        key = (group_id_of(hint_skill_id(b["skillId"])), b["rarity"])
        if key not in seen:
            seen.add(key)
            tips.append({"group_id": key[0], "rarity": key[1], "level": b["hintLevel"]})
    chara["skill_tips_array"] = sorted(tips, key=lambda t: (t["group_id"], t["rarity"]))

    unknown = [a["name"] for a in tree["acquired_skills"] if a["skillId"] <= 0]
    if unknown:
        rep["warnings"].append("Obtained skills without a known ID (left out of skill_array): " + ", ".join(unknown))

    extras = {
        "conditions_seen": conds,
        "source": "video",
        "script_version": SCRIPT_VERSION,
        "uma": {"name": base_uma_name(uma["name"]) if uma else (popup or {}).get("name"),
                "outfit_title": (popup or {}).get("title"),
                "version": re.search(r"\(([^)]*)\)\s*$", uma["name"]).group(1) if uma and "(" in uma["name"] else None,
                "unique_skill": uma["unique_skill"] if uma else None},
        "growth_rate_percent": (popup or {}).get("growth"),
        "stars_shown": (popup or {}).get("stars"),
        "potential_level_shown": (popup or {}).get("potential"),
        "skill_tree": tree,
        "evolutions": srep["evolutions"] if srep else [],
        "needs_review": srep["needs_review"] if srep else [],
    }
    # name on screen vs the Uma her unique skill points to
    if popup and popup.get("name") and uma:
        a, b = re.sub(r"[^a-z]", "", popup["name"].lower()), re.sub(r"[^a-z]", "", base_uma_name(uma["name"]).lower())
        # the name is printed over a busy picture, so allow stray letters: only warn when it's really different
        close = difflib.SequenceMatcher(None, a, b).ratio() >= 0.6 or (len(b) >= 5 and b[:5] in a)
        if a and b and a != b and not (a in b or b in a) and not close:
            rep["warnings"].append(f"The name on screen ({popup['name']}) doesn't match the Uma her unique "
                                   f"skill belongs to ({base_uma_name(uma['name'])}); card_id may be wrong.")
    career, filled = apply_filler(chara, extras)
    rep["filled_from_template"] = filled
    readable = [k for k in filled if k in VIDEO_READABLE]
    if readable:
        rep["warnings"].append("These fields are normally read from the video but weren't this time, so they hold "
                               "PLACEHOLDER values from filler_template.json, not your data: " + ", ".join(readable))
    if filled:
        rep["notes"].append(f"{len(filled)} fields the video can't show were filled from filler_template.json "
                            "(placeholders, not data from this run); see the 'filled' list in the report")
    rep["skills"] = srep
    hidden = [a["name"] for a in tree["acquired_skills"]]
    rep["not_collected"] = {
        "never_on_these_screens": [
            "turn, scenario_id, route_id, state (career progress)",
            "support_card_array and succession_trained_chara_id_1/2 (deck and parents)",
            "default_max_* (stat caps before bonuses), vital/max_vital, motivation",
            "race_history, win_saddle_id_array, training levels, nickname/effect arrays, skill_upgrade_info_array",
        ],
        "hint_levels_of_obtained_skills": hidden,    # an Obtained card has no hint badge, so skill_tips_array lacks them
        "inferred_not_read": [
            "skill_array level of the Uma's own unique skill = Potential Lvl (matched one real dump)",
            "inherited unique skills use ID 9xxxxx (unique 110681 -> 910681; matched one real dump)",
            "rarity = stars on the card, talent_level = Potential Lvl, group_id = skill_id // 10",
        ],
    }
    return career, rep


def analyze_video(video, progress=None, add_evolved=True):
    """Video file -> (career_data dict, report dict)."""
    def report(frac, msg, eta=None):
        if progress:
            if eta is None:
                progress(min(max(frac, 0.0), 1.0), msg)
            else:
                progress(min(max(frac, 0.0), 1.0), msg, eta)

    report(0.0, "Reading the video…")
    found = scan(video, report)
    if not any(found["counts"].get(k) for k in ("cc", "cc_skills", "popup", "learn")):
        raise ValueError("None of the expected screens were found. Record the Complete Career screen, "
                         "the Umamusume Details popup and the skill-learning list.")
    career, rep = build_career(found, report, add_evolved)
    report(1.0, "Done")
    return career, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default=".")
    ap.add_argument("--no-evolved", action="store_true", help="don't add evolved skills")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    career, rep = analyze_video(a.video, add_evolved=not a.no_evolved)
    with open(os.path.join(a.out, "career_data.json"), "w", encoding="utf-8") as f:
        json.dump(export_career(career), f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.out, "career_extras.json"), "w", encoding="utf-8") as f:
        json.dump(career["video_extras"], f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.out, "career_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    ci = career["single_mode_load_common"]["chara_info"]
    print(f"card {ci.get('card_id')}  fans {ci.get('fans')}  sp {ci.get('skill_point')}  "
          f"skills {len(career['video_extras']['skill_tree']['buyable_skills'])}  "
          f"warnings {len(rep['warnings'])}")
    for w_ in rep["warnings"]:
        print(" -", w_)


if __name__ == "__main__":
    main()
