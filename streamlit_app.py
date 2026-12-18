"""Streamlit app: upload a screen recording of the end of a career, get career_data.json."""
import io
import json
import os
import tempfile
import threading
import time
import uuid
import zipfile

import streamlit as st
import streamlit.components.v1 as components

import hashlib
import importlib.util
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT_PATH = os.path.join(HERE, "career_video_to_json.py")


@st.cache_resource
def _load_tool(digest):
    """Load career_video_to_json.py straight from disk, keyed by its content hash, so an
    old copy that's still cached in memory can never be used after the file is updated."""
    spec = importlib.util.spec_from_file_location("career_video_to_json_" + digest[:10], SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_tool():
    if not os.path.exists(SCRIPT_PATH):
        return None, None
    with open(SCRIPT_PATH, "rb") as f:
        data = f.read()
    digest = hashlib.md5(data).hexdigest()
    return _load_tool(digest), (digest, len(data), data.decode("utf-8", "replace"))


S, _SRC = get_tool()

GRADES = {1: "G", 2: "F", 3: "E", 4: "D", 5: "C", 6: "B", 7: "A", 8: "S"}


def run_analysis(path, progress=None, add_evolved=True):
    return S.analyze_video(path, progress, add_evolved)


def share_button(text, filename):
    """iOS share sheet ('Save to Files'). Avoids the stuck file preview that
    the plain download button can trigger in a home-screen web app."""
    payload = json.dumps(text).replace("</", "<\\/")
    components.html(f"""
<button id="b" style="width:100%;padding:12px;font-size:16px;border-radius:8px;
  border:1px solid #888;background:#ff4b4b;color:#fff">Save to Files (share sheet)</button>
<div id="m" style="font:14px sans-serif;margin-top:8px;color:#888"></div>
<script>
const text = {payload};
document.getElementById('b').onclick = async () => {{
  const m = document.getElementById('m');
  try {{
    const f = new File([text], {json.dumps(filename)}, {{type: 'application/json'}});
    if (navigator.canShare && navigator.canShare({{files: [f]}})) {{
      await navigator.share({{files: [f]}});
    }} else {{
      m.textContent = "This browser can't share files. Use the download button below.";
    }}
  }} catch (e) {{
    if (e.name !== 'AbortError') m.textContent = "Couldn't open the share sheet: " + e.message;
  }}
}};
</script>""", height=90)


APP_VERSION = "2026-12-18-career-f"
COMPATIBLE_SCRIPTS = {"2026-12-18-career-f"}      # career_video_to_json.py versions this app works with
JOB_TTL = 3 * 3600                          # finished jobs are kept this long (seconds)


# ---------------------------------------------------------------- background jobs
@st.cache_resource
def get_jobs():
    """Shared by every session and every rerun: job id -> job dict."""
    return {}


def start_job(path, name, add_evolved=True):
    """Run the analysis in a server-side thread so it keeps going if the browser tab is
    backgrounded or the connection drops. The page just re-attaches to the job later."""
    jobs = get_jobs()
    now = time.time()
    for k, j in list(jobs.items()):
        if j["status"] != "running" and now - j["started"] > JOB_TTL:
            jobs.pop(k, None)
    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "name": name, "status": "running", "frac": 0.0,
           "msg": "Starting…", "started": now, "finished": None, "deadline": None,
           "error": None, "career": None, "rep": None}
    jobs[job_id] = job

    def on_progress(frac, msg, eta=None):
        job["frac"], job["msg"] = max(job["frac"], frac), msg          # the bar never goes backwards
        if eta is not None:
            # Time left counts down: a new estimate is only taken if it is sooner, or if the old one
            # was missed by a wide margin (so a bad early guess can't leave it stuck at zero).
            deadline, now_ = time.time() + eta, time.time()
            old = job.get("deadline")
            if old is None or deadline < old or deadline - old > 8:
                job["deadline"] = deadline

    def work():
        try:
            career, rep = run_analysis(path, on_progress, add_evolved)
            job.update(career=career, rep=rep, status="done", frac=1.0)
        except ValueError as e:
            job.update(status="error", error=str(e))
        except Exception as e:                       # keep the app alive whatever goes wrong
            job.update(status="error", error=f"Unexpected error: {e}")
        finally:
            job["finished"] = time.time()
            try:
                os.unlink(path)
            except OSError:
                pass

    threading.Thread(target=work, daemon=True).start()
    return job_id


# ---------------------------------------------------------------- page pieces
def render_results(career, rep):
    ci = career["single_mode_load_common"]["chara_info"]
    ex = career["video_extras"]
    tree = ex["skill_tree"]
    uma = ex.get("uma") or {}
    title = (f"[{uma['outfit_title']}] " if uma.get("outfit_title") else "") + (uma.get("name") or "Unknown Uma")
    fans = ci.get("fans")
    st.success(f"{title} · fans {fans:,}" if isinstance(fans, int) else f"{title} · fans not read")
    st.write(f"Skill points: {ci.get('skill_point', 'not read')} · "
             f"{len(tree['buyable_skills'])} buyable skills · {len(tree['acquired_skills'])} obtained")
    for w in rep.get("warnings", []):
        st.warning(w)
    if rep.get("notes"):
        st.info("Worth a quick check:\n\n" + "\n".join(f"- {n}" for n in rep["notes"]))
    if ci.get("card_id"):
        st.caption(f"card_id {ci['card_id']} (from her unique skill {uma.get('unique_skill')})")

    names = ["speed", "stamina", "power", "guts", "wiz"]
    if any(n in ci for n in names):
        st.subheader("Stats")
        growth = ex.get("growth_rate_percent") or {}
        st.dataframe([{"Stat": n.capitalize() if n != "wiz" else "Wit", "Value": ci.get(n),
                       "Cap": ci.get("max_" + n), "Growth %": growth.get(n)} for n in names],
                     use_container_width=True, hide_index=True)
    apt_rows = [("Turf", "proper_ground_turf"), ("Dirt", "proper_ground_dirt"),
                ("Sprint", "proper_distance_short"), ("Mile", "proper_distance_mile"),
                ("Medium", "proper_distance_middle"), ("Long", "proper_distance_long"),
                ("Front", "proper_running_style_nige"), ("Pace", "proper_running_style_senko"),
                ("Late", "proper_running_style_sashi"), ("End", "proper_running_style_oikomi")]
    if any(k in ci for _, k in apt_rows):
        st.subheader("Aptitudes")
        st.dataframe([{"Aptitude": n, "Grade": GRADES.get(ci.get(k), "?"), "Value": ci.get(k)}
                      for n, k in apt_rows], use_container_width=True, hide_index=True)
    srep = rep.get("skills") or {}
    if srep.get("evolutions"):
        st.info("Evolved skills added (conditions assumed met, cost and hint copied from the base skill):\n\n"
                + "\n".join(f"- {e['from']} → {e['to']}" for e in srep["evolutions"]))
    if srep.get("evolution_unmatched"):
        st.warning("Marked Evo, but I couldn't pair an evolved skill for: "
                   + ", ".join(srep["evolution_unmatched"]))
    if srep.get("skipped_debuffs"):
        st.info("Skipped debuff skills: " + ", ".join(srep["skipped_debuffs"]) + ".")
    nc = rep.get("not_collected")
    if nc:
        with st.expander("What a video can't give (and what was inferred)"):
            st.write("**Not on these screens, so left out of the JSON:**\n\n"
                     + "\n".join(f"- {x}" for x in nc["never_on_these_screens"]))
            if nc["hint_levels_of_obtained_skills"]:
                st.write("**Hint levels hidden because the skill is already obtained** (the card shows "
                         "'Obtained' instead of a hint badge): " + ", ".join(nc["hint_levels_of_obtained_skills"]))
            fl = rep.get("filled_from_template")
            if fl:
                st.write("**Filled with placeholder values copied from filler_template.json (a previous dump), "
                         "not read from this video** (the site needs a complete career turn): " + ", ".join(fl))
            st.write("**Inferred, not read from the screen:**\n\n"
                     + "\n".join(f"- {x}" for x in nc["inferred_not_read"]))
    if srep.get("ambiguous_ids"):
        st.warning("These names match more than one game skill, so I picked the lowest ID — "
                   "double-check them: " + ", ".join(f"{a['name']} ({a['chosen']})" for a in srep["ambiguous_ids"]))
    if srep.get("missing_ids"):
        st.info(f"{len(srep['missing_ids'])} skills don't have a game ID yet (they keep a placeholder "
                "negative ID and are left out of skill_array / skill_tips_array): "
                + ", ".join(srep["missing_ids"]))
    if srep.get("needs_review"):
        st.warning("Skills worth a quick check:\n\n" + "\n".join(
            f"- {r['name']}: {', '.join(r['notes'])}" for r in srep["needs_review"]))
    if tree["buyable_skills"]:
        st.subheader("Skills")
        st.dataframe([{"Skill": b["name"], "Cost shown": b["discountedCost"],
                       "Base cost": b["baseCost"], "Hint % off": b["discountPercent"],
                       "Tier": "gold" if b["rarity"] == 2 else "normal"}
                      for b in tree["buyable_skills"]], use_container_width=True, hide_index=True)

    career_txt = json.dumps(get_tool()[0].export_career(career), indent=2, ensure_ascii=False)
    rep_txt = json.dumps(rep, indent=2, ensure_ascii=False, default=str)
    tree_txt = json.dumps(tree, indent=2, ensure_ascii=False)
    st.caption("On iPhone, tap this, then choose Save to Files:")
    share_button(career_txt, "career_data.json")
    # octet-stream makes iPhone Safari download the file instead of opening a viewer
    st.download_button("Download career_data.json", career_txt,
                       file_name="career_data.json", mime="application/octet-stream")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("career_data.json", career_txt)
        z.writestr("career_report.json", rep_txt)
        z.writestr("skill_tree.json", tree_txt)
        z.writestr("career_extras.json", json.dumps(career["video_extras"], indent=2, ensure_ascii=False))
    st.download_button("Download all as a .zip (if the file won't save)", buf.getvalue(),
                       file_name="uma_career_files.zip", mime="application/zip")
    with st.expander("Or copy the JSON text"):
        st.code(career_txt, language="json")


def render_job(job):
    if job["status"] == "running":
        frac = job["frac"]
        eta = ""
        if job.get("deadline"):
            left = job["deadline"] - time.time()
            eta = f" · about {int(left) + 1}s left" if left > 1 else " · finishing up…"
        st.progress(min(max(frac, 0.0), 1.0), text=job["msg"] + eta)
        st.caption("It keeps running on the server, so you can switch apps. "
                   "Come back to this page to see the result.")
        time.sleep(1)
        st.rerun()
    elif job["status"] == "error":
        st.error(job["error"])
    else:
        took = int((job["finished"] or time.time()) - job["started"])
        st.caption(f"{job['name']} · finished in {took}s")
        render_results(job["career"], job["rep"])
    if job["status"] != "running":
        try:
            row = st.container(horizontal=True, wrap=False)
            new_video = row.button("Start a new video")
            delete_job = row.button("Delete this job")
        except TypeError:
            c1, c2 = st.columns(2)
            new_video, delete_job = c1.button("Start a new video"), c2.button("Delete this job")
        if new_video:
            st.query_params.clear()
            st.rerun()
        if delete_job:
            get_jobs().pop(job["id"], None)
            st.query_params.clear()
            st.rerun()


UPLOAD_BAR_JS = """
<script>
(function () {
  try {
    var P = window.parent;
    if (!P || P.__umaUploadBar) return;
    P.__umaUploadBar = true;
    var D = P.document, bar = null;
    function el() {
      if (bar && D.body.contains(bar)) return bar;
      bar = D.createElement('div');
      bar.setAttribute('style', 'position:fixed;left:0;right:0;top:0;z-index:2147483647;display:none;' +
        'padding:calc(env(safe-area-inset-top, 0px) + 10px) 14px 10px;background:#1f2937;color:#fff;' +
        'font:14px -apple-system,system-ui,sans-serif;box-shadow:0 2px 8px rgba(0,0,0,.4)');
      bar.innerHTML = '<div class="t"></div><div style="height:8px;border-radius:4px;background:#4b5563;' +
        'margin-top:6px;overflow:hidden"><div class="f" style="height:100%;width:0;background:#ff4b4b;' +
        'transition:width .2s"></div></div>';
      D.body.appendChild(bar);
      return bar;
    }
    function mb(n) { return (n / 1048576).toFixed(1); }
    var open = P.XMLHttpRequest.prototype.open, send = P.XMLHttpRequest.prototype.send;
    P.XMLHttpRequest.prototype.open = function (m, u) {
      this.__umaUrl = String(u || '');
      return open.apply(this, arguments);
    };
    P.XMLHttpRequest.prototype.send = function () {
      try {
        if (/upload_file/.test(this.__umaUrl || '') && this.upload) {
          var b = el(), t0 = Date.now(), x = this;
          b.style.display = 'block';
          b.querySelector('.t').textContent = 'Uploading video…';
          b.querySelector('.f').style.width = '0';
          x.upload.addEventListener('progress', function (e) {
            if (!e.lengthComputable) return;
            var pct = Math.min(100, Math.round(100 * e.loaded / e.total));
            var secs = (Date.now() - t0) / 1000, rate = secs > 0.5 ? e.loaded / secs : 0;
            var left = rate ? Math.ceil((e.total - e.loaded) / rate) : null;
            b.querySelector('.t').textContent = 'Uploading video… ' + pct + '%  (' + mb(e.loaded) + ' of ' +
              mb(e.total) + ' MB' + (left !== null && pct < 100 ? ', about ' + left + 's left' : '') + ')';
            b.querySelector('.f').style.width = pct + '%';
          });
          x.addEventListener('loadend', function () {
            var ok = x.status >= 200 && x.status < 300;
            b.querySelector('.t').textContent = ok ? 'Upload finished. You can switch apps once the job starts.'
                                                    : 'Upload failed. Try again.';
            b.querySelector('.f').style.width = ok ? '100%' : '0';
            setTimeout(function () { b.style.display = 'none'; }, ok ? 2500 : 6000);
          });
        }
      } catch (e) {}
      return send.apply(this, arguments);
    };
  } catch (e) {}
})();
</script>
"""


def render_new_job_form():
    try:
        components.html(UPLOAD_BAR_JS, height=0)        # only adds a progress bar; harmless if it can't run
    except Exception:
        pass
    up = st.file_uploader("Screen recording", type=["mp4", "mov", "m4v"])
    add_evolved = st.checkbox("Add evolved skills (for skills marked Evo, assuming evolution conditions are met)",
                              value=True)
    st.caption("Record these in one video, in any order: the Complete Career screen (Attributes tab, then "
               "the Skills tab, scrolled slowly with a pause on each page), the Details popup (tap Details, then "
               "leave it open for a second, then open its Skills tab too (scroll it if it has many skills); "
               "this popup alone gives stats, caps, conditions and owned skills when you skip the Complete Career "
               "screen), and the skill-learning list scrolled from top to bottom.")
    st.caption("Scroll at whatever speed is comfortable, as long as the list never jumps.")
    st.caption("Wait for the upload bar at the top of the screen to finish before switching apps "
               "(the upload has to finish first).")
    if up is not None and st.button("Make career_data.json", type="primary"):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getbuffer())
            path = f.name
        st.query_params["job"] = start_job(path, up.name, add_evolved)
        st.rerun()


def render_recent_jobs():
    """Fallback for when the browser reopens the app at its start page (no job in the URL)."""
    all_jobs = sorted(get_jobs().values(), key=lambda j: j["started"], reverse=True)
    jobs = all_jobs[:5]
    if not jobs:
        return
    st.divider()
    st.caption("Recent jobs on this server:")
    for j in jobs:
        age = int((time.time() - j["started"]) / 60)
        label = {"running": "running", "done": "done", "error": "failed"}[j["status"]]
        if j["status"] == "running":                       # a running job can't be stopped, so no ✕
            if st.button(f"{j['name']} — {label}, {age} min ago", key="open_" + j["id"], use_container_width=True):
                st.query_params["job"] = j["id"]
                st.rerun()
            continue
        try:        # one row that stays one row on a phone (columns would stack the ✕ under the name)
            row = st.container(horizontal=True, wrap=False, vertical_alignment="center")
            opener = row.button(f"{j['name']} — {label}, {age} min ago", key="open_" + j["id"], width="stretch")
            deleter = row.button("✕", key="del_" + j["id"], help="Delete this job", width="content")
        except TypeError:                                    # older Streamlit without horizontal containers
            c_open, c_del = st.columns([5, 1])
            opener = c_open.button(f"{j['name']} — {label}, {age} min ago", key="open_" + j["id"],
                                   use_container_width=True)
            deleter = c_del.button("✕", key="del_" + j["id"], help="Delete this job", use_container_width=True)
        if opener:
            st.query_params["job"] = j["id"]
            st.rerun()
        if deleter:
            get_jobs().pop(j["id"], None)
            st.rerun()
    if any(j["status"] != "running" for j in all_jobs) and st.button("Clear all finished jobs"):
        for j in all_jobs:
            if j["status"] != "running":
                get_jobs().pop(j["id"], None)
        st.rerun()


def main():
    st.set_page_config(page_title="Uma career video to JSON", page_icon="🐎")
    st.title("Uma career video → career_data.json")
    st.write("Upload a screen recording of the end of a career. Stats, aptitudes, fans, skill points "
             "and every skill's cost and hint level are read from the screen and written in the same "
             "layout umadump uses for an active career.")
    if (S is None or getattr(S, "SCRIPT_VERSION", None) not in COMPATIBLE_SCRIPTS
            or not hasattr(S, "analyze_video") or not hasattr(S, "skills_module")):
        found = None
        if _SRC:
            m = re.search(r'SCRIPT_VERSION\s*=\s*"([^"]+)"', _SRC[2])
            found = m.group(1) if m else "none (old file)"
        st.error(f"career_video_to_json.py doesn't match this streamlit_app.py "
                 f"(app version {APP_VERSION} needs script version "
                 f"{', '.join(sorted(COMPATIBLE_SCRIPTS))}; found {found}). "
                 "Check the diagnostics below.")
        with st.expander("Diagnostics", expanded=True):
            st.write({
                "looking for": SCRIPT_PATH,
                "file found": S is not None,
                "script version inside file": found,
                "file size (bytes)": _SRC[1] if _SRC else None,
                "files in app folder": sorted(os.listdir(HERE))[:60],
            })
        st.stop()
    if not os.path.exists(os.path.join(HERE, "skill_video_to_json.py")):
        st.error("skill_video_to_json.py wasn't found next to the app. It reads the skill list, so "
                 "upload it to the same folder as streamlit_app.py.")
        st.stop()
    if not os.path.exists(os.path.join(HERE, "skill_info.json")):
        st.warning("skill_info.json wasn't found next to the app, so the Uma can't be identified and "
                   "evolved skills won't be added. Upload skill_info.json to the same folder.")
    n_ids, ids_path = S.skills_module().id_table_status()
    if ids_path is None:
        st.error("skill_ids.json wasn't found next to the app, so skills will get placeholder "
                 "(negative) IDs. Upload skill_ids.json to the same folder as streamlit_app.py.")
    else:
        st.caption(f"Skill ID table loaded: {n_ids} skill names. Version {APP_VERSION}.")

    job_id = st.query_params.get("job")
    job = get_jobs().get(job_id) if job_id else None
    if job is not None:
        render_job(job)
        return
    if job_id:
        st.warning("That job isn't on the server any more (it expired or the app restarted). "
                   "Upload the video again.")
    render_new_job_form()
    render_recent_jobs()


main()
