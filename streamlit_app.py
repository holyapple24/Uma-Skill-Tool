"""Streamlit app: upload a skill-list screen recording, get skill_tree.json."""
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
SCRIPT_PATH = os.path.join(HERE, "skill_video_to_json.py")


@st.cache_resource
def _load_tool(digest):
    """Load skill_video_to_json.py straight from disk, keyed by its content hash, so an
    old copy that's still cached in memory can never be used after the file is updated."""
    spec = importlib.util.spec_from_file_location("skill_video_to_json_" + digest[:10], SCRIPT_PATH)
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

MAX_FRAMES = 400


def run_analysis(path, fps, progress=None, add_tiers=False, add_evolved=True):
    return S.analyze_video(path, fps, MAX_FRAMES, progress, add_tiers, "stitch", add_evolved)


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


APP_VERSION = "2026-12-14-a"
COMPATIBLE_SCRIPTS = {"2026-12-14-a"}      # skill_video_to_json.py versions this app works with
JOB_TTL = 3 * 3600                          # finished jobs are kept this long (seconds)


# ---------------------------------------------------------------- background jobs
@st.cache_resource
def get_jobs():
    """Shared by every session and every rerun: job id -> job dict."""
    return {}


def start_job(path, name, fps, add_tiers, add_evolved=True):
    """Run the analysis in a server-side thread so it keeps going if the browser tab is
    backgrounded or the connection drops. The page just re-attaches to the job later."""
    jobs = get_jobs()
    now = time.time()
    for k, j in list(jobs.items()):
        if j["status"] != "running" and now - j["started"] > JOB_TTL:
            jobs.pop(k, None)
    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "name": name, "status": "running", "frac": 0.0,
           "msg": "Starting…", "started": now, "finished": None,
           "error": None, "tree": None, "rep": None, "sp": None}
    jobs[job_id] = job

    def on_progress(frac, msg):
        job["frac"], job["msg"] = frac, msg

    def work():
        try:
            tree, rep, sp = run_analysis(path, fps, on_progress, add_tiers, add_evolved)
            job.update(tree=tree, rep=rep, sp=sp, status="done", frac=1.0)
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
def render_results(tree, rep, sp):
    st.success(f"Skill points: {sp if sp is not None else 'not read'} · "
               f"{len(tree['buyable_skills'])} buyable skills · "
               f"{len(tree['acquired_skills'])} obtained")
    sti = rep.get("stitch") or {}
    if sti.get("suspected_missing_cards"):
        st.warning(f"The scroll may have been too fast or jumped: about {sti['suspected_missing_cards']} "
                   "skill(s) may be missing. Record again a little slower and compare.")
    uma = rep.get("uma")
    if uma:
        st.info(f"Uma: **{uma['name']}** (from her unique skill {uma['unique_skill']}"
                + (f"; card {uma['card_id']}" if uma.get("card_id") else "") + ")")
    if rep.get("evolutions"):
        st.info("Evolved skills added (conditions assumed met, cost and hint copied from the base skill):\n\n"
                + "\n".join(f"- {e['from']} → {e['to']}" for e in rep["evolutions"]))
    if rep.get("evolution_unmatched"):
        st.warning("Marked Evo, but I couldn't pair an evolved skill for: "
                   + ", ".join(rep["evolution_unmatched"]))
    extra = []
    if rep.get("tiers_added"):
        extra.append(f"Added {rep['tiers_added']} ◎ tier entries (same hint level as their ○ skill).")
    if rep.get("skipped_debuffs"):
        extra.append("Skipped debuff skills: " + ", ".join(rep["skipped_debuffs"]) + ".")
    if extra:
        st.info("  \n".join(extra))
    if rep.get("ambiguous_ids"):
        st.warning("These names match more than one game skill, so I picked the lowest ID — "
                   "double-check them in the optimizer: "
                   + ", ".join(f"{a['name']} ({a['chosen']})" for a in rep["ambiguous_ids"]))
    if rep.get("missing_ids"):
        st.info(f"{rep['skills_with_real_id']} skills have real game IDs. "
                f"{len(rep['missing_ids'])} don't yet (they import by name): "
                + ", ".join(rep["missing_ids"]))
    if rep["needs_review"]:
        st.warning("Worth a quick check:\n\n" + "\n".join(
            f"- {r['name']}: {', '.join(r['notes'])}" for r in rep["needs_review"]))
    st.dataframe([{"Skill": b["name"], "Cost shown": b["discountedCost"],
                   "Base cost": b["baseCost"], "Hint % off": b["discountPercent"],
                   "Tier": "gold" if b["rarity"] == 2 else "normal"}
                  for b in tree["buyable_skills"]], use_container_width=True)
    tree_txt = json.dumps(tree, indent=2, ensure_ascii=False)
    rep_txt = json.dumps(rep, indent=2, ensure_ascii=False)
    st.caption("On iPhone, tap this, then choose Save to Files:")
    share_button(tree_txt, "skill_tree.json")
    # octet-stream makes iPhone Safari download the file instead of opening a viewer
    st.download_button("Download skill_tree.json", tree_txt,
                       file_name="skill_tree.json", mime="application/octet-stream")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("skill_tree.json", tree_txt)
        z.writestr("skill_report.json", rep_txt)
    st.download_button("Download both as a .zip (if the file won't save)", buf.getvalue(),
                       file_name="uma_skill_files.zip", mime="application/zip")
    with st.expander("Or copy the JSON text"):
        st.code(tree_txt, language="json")


def render_job(job):
    if job["status"] == "running":
        frac = job["frac"]
        eta = ""
        if 0.1 < frac < 0.97:
            eta = f" · about {int((time.time() - job['started']) * (1 - frac) / frac) + 1}s left"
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
        render_results(job["tree"], job["rep"], job["sp"])
    if job["status"] != "running" and st.button("Start a new video"):
        st.query_params.clear()
        st.rerun()


def render_new_job_form():
    up = st.file_uploader("Screen recording", type=["mp4", "mov", "m4v"])
    add_evolved = st.checkbox("Add evolved skills (for skills marked Evo, assuming evolution conditions are met)",
                              value=True)
    add_tiers = st.checkbox("Also add the ◎ tier of each ○ skill (same hint level)", value=False)
    fps = 2        # only used by the fallback sampler; the normal method reads every frame
    st.caption("Scroll at whatever speed is comfortable, as long as the list never jumps.")
    st.caption("Wait until the progress bar appears before switching apps (the upload has to "
               "finish first).")
    if up is not None and st.button("Make skill_tree.json", type="primary"):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getbuffer())
            path = f.name
        st.query_params["job"] = start_job(path, up.name, fps, add_tiers, add_evolved)
        st.rerun()


def render_recent_jobs():
    """Fallback for when the browser reopens the app at its start page (no job in the URL)."""
    jobs = sorted(get_jobs().values(), key=lambda j: j["started"], reverse=True)[:5]
    if not jobs:
        return
    st.divider()
    st.caption("Recent jobs on this server:")
    for j in jobs:
        age = int((time.time() - j["started"]) / 60)
        label = {"running": "running", "done": "done", "error": "failed"}[j["status"]]
        if st.button(f"{j['name']} — {label}, {age} min ago", key="open_" + j["id"]):
            st.query_params["job"] = j["id"]
            st.rerun()


def main():
    st.set_page_config(page_title="Uma skill video to JSON", page_icon="🐎")
    st.title("Uma skill video → skill_tree.json")
    st.write("Upload a screen recording of the skill-learning list, scrolled slowly "
             "from top to bottom. Costs and hint levels are read from the screen.")
    if (S is None or getattr(S, "SCRIPT_VERSION", None) not in COMPATIBLE_SCRIPTS
            or not hasattr(S, "analyze_video") or not hasattr(S, "id_table_status")):
        found = None
        if _SRC:
            m = re.search(r'SCRIPT_VERSION\s*=\s*"([^"]+)"', _SRC[2])
            found = m.group(1) if m else "none (old file)"
        st.error(f"skill_video_to_json.py doesn't match this streamlit_app.py "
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
    if not os.path.exists(os.path.join(HERE, "skill_info.json")):
        st.warning("skill_info.json wasn't found next to the app, so the Uma can't be identified and "
                   "evolved skills won't be added. Upload skill_info.json to the same folder.")
    n_ids, ids_path = S.id_table_status()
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
