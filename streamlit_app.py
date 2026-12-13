"""Streamlit app: upload a skill-list screen recording, get skill_tree.json."""
import io
import json
import os
import tempfile
import time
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


def run_analysis(path, fps, progress=None, add_tiers=False):
    return S.analyze_video(path, fps, MAX_FRAMES, progress, add_tiers)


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


APP_VERSION = "2026-12-13-d"


def main():
    st.set_page_config(page_title="Uma skill video to JSON", page_icon="🐎")
    st.title("Uma skill video → skill_tree.json")
    st.write("Upload a screen recording of the skill-learning list, scrolled slowly "
             "from top to bottom. Costs and hint levels are read from the screen.")
    if (S is None or getattr(S, "SCRIPT_VERSION", None) != APP_VERSION
            or not hasattr(S, "analyze_video") or not hasattr(S, "id_table_status")):
        found = None
        if _SRC:
            m = re.search(r'SCRIPT_VERSION\s*=\s*"([^"]+)"', _SRC[2])
            found = m.group(1) if m else "none (old file)"
        st.error(f"skill_video_to_json.py doesn't match this streamlit_app.py "
                 f"(app version {APP_VERSION}, script version {found}). "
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
    n_ids, ids_path = S.id_table_status()
    if ids_path is None:
        st.error("skill_ids.json wasn't found next to the app, so skills will get placeholder "
                 "(negative) IDs. Upload skill_ids.json to the same folder as streamlit_app.py.")
    else:
        st.caption(f"Skill ID table loaded: {n_ids} skill names. Version {APP_VERSION}.")
    up = st.file_uploader("Screen recording", type=["mp4", "mov", "m4v"])
    add_tiers = st.checkbox("Also add the ◎ tier of each ○ skill (same hint level)", value=False)
    fps = st.select_slider("Frames per second to read", options=[1, 2, 3, 4], value=2)
    if up is not None and st.button("Make skill_tree.json", type="primary"):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getbuffer())
            path = f.name
        bar = st.progress(0.0, text="Starting…")
        t0 = time.time()

        def on_progress(frac, msg):
            eta = ""
            if 0.1 < frac < 0.97:
                eta = f" · about {int((time.time() - t0) * (1 - frac) / frac) + 1}s left"
            bar.progress(min(max(frac, 0.0), 1.0), text=msg + eta)

        try:
            tree, rep, sp = run_analysis(path, fps, on_progress, add_tiers)
            bar.progress(1.0, text=f"Done in {int(time.time() - t0)}s")
        except ValueError as e:
            st.error(str(e))
            return
        finally:
            os.unlink(path)

        st.success(f"Skill points: {sp if sp is not None else 'not read'} · "
                   f"{len(tree['buyable_skills'])} buyable skills · "
                   f"{len(tree['acquired_skills'])} obtained")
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

main()
