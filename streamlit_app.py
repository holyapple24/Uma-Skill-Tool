"""Streamlit app: upload a skill-list screen recording, get skill_tree.json."""
import io
import json
import os
import tempfile
import zipfile

import streamlit as st
import streamlit.components.v1 as components

import skill_video_to_json as S

MAX_FRAMES = 400


def run_analysis(path, fps):
    return S.analyze_video(path, fps, MAX_FRAMES)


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


APP_VERSION = "2026-12-13-b"


def main():
    st.set_page_config(page_title="Uma skill video to JSON", page_icon="🐎")
    st.title("Uma skill video → skill_tree.json")
    st.write("Upload a screen recording of the skill-learning list, scrolled slowly "
             "from top to bottom. Costs and hint levels are read from the screen.")
    if (getattr(S, "SCRIPT_VERSION", None) != APP_VERSION
            or not hasattr(S, "analyze_video") or not hasattr(S, "id_table_status")):
        st.error("skill_video_to_json.py in your repo is out of date (it doesn't match this "
                 f"streamlit_app.py, version {APP_VERSION}). Replace it with the newest "
                 "skill_video_to_json.py, commit, and reboot the app.")
        st.stop()
    n_ids, ids_path = S.id_table_status()
    if ids_path is None:
        st.error("skill_ids.json wasn't found next to the app, so skills will get placeholder "
                 "(negative) IDs. Upload skill_ids.json to the same folder as streamlit_app.py.")
    else:
        st.caption(f"Skill ID table loaded: {n_ids} skill names. Version {APP_VERSION}.")
    up = st.file_uploader("Screen recording", type=["mp4", "mov", "m4v"])
    fps = st.select_slider("Frames per second to read", options=[1, 2, 3, 4], value=2)
    if up is not None and st.button("Make skill_tree.json", type="primary"):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getbuffer())
            path = f.name
        try:
            with st.spinner("Reading the video… this can take a minute or two."):
                tree, rep, sp = run_analysis(path, fps)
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
