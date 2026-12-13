"""Streamlit app: upload a skill-list screen recording, get skill_tree.json."""
import json
import os
import tempfile

import streamlit as st

import skill_video_to_json as S

MAX_FRAMES = 400


def run_analysis(path, fps):
    with tempfile.TemporaryDirectory() as tmp:
        frames = S.extract_frames(path, float(fps), tmp)[:MAX_FRAMES]
        if not frames:
            raise ValueError("Couldn't read any frames from that video.")
        sp = S.read_skill_points(frames)
        groups = S.build(frames)
    if not groups:
        raise ValueError("No skill cards found. Record the skill-learning screen, "
                         "scrolling slowly through the whole list.")
    tree, rep = S.finalize(groups, sp)
    return tree, rep, sp


def main():
    st.set_page_config(page_title="Uma skill video to JSON", page_icon="🐎")
    st.title("Uma skill video → skill_tree.json")
    st.write("Upload a screen recording of the skill-learning list, scrolled slowly "
             "from top to bottom. Costs and hint levels are read from the screen.")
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
        if rep["needs_review"]:
            st.warning("Worth a quick check:\n\n" + "\n".join(
                f"- {r['name']}: {', '.join(r['notes'])}" for r in rep["needs_review"]))
        st.dataframe([{"Skill": b["name"], "Cost shown": b["discountedCost"],
                       "Base cost": b["baseCost"], "Hint % off": b["discountPercent"],
                       "Tier": "gold" if b["rarity"] == 2 else "normal"}
                      for b in tree["buyable_skills"]], use_container_width=True)
        st.download_button("Download skill_tree.json",
                           json.dumps(tree, indent=2, ensure_ascii=False),
                           file_name="skill_tree.json", mime="application/json")
        st.download_button("Download skill_report.json",
                           json.dumps(rep, indent=2, ensure_ascii=False),
                           file_name="skill_report.json", mime="application/json")


main()
