# Uma career video → career_data.json

Upload a screen recording of the end of a career; get a `career_data.json` laid out like
umadump's active-career data (`single_mode_load_common.chara_info`).

## Record
One video (portrait iPhone recording, same shape as 1180×2556), any order:
1. **Complete Career** screen, Attributes tab (fans, aptitudes)
2. Tap **Details** and leave the popup open ~1 second (exact stats + caps, growth rates, potential level, stars)
3. **Skills / Learn** list, scrolled top to bottom (skill points, costs, hint levels, obtained skills)

Anything missing is reported as a warning and left out of the JSON, never guessed.

## Files
- `streamlit_app.py` – the web app (upload → job → download)
- `career_video_to_json.py` – finds each screen in the video and reads it (also a CLI: `python career_video_to_json.py video.mp4 --out out/`)
- `skill_video_to_json.py` – the skill-list stitcher/reader from the original tool (used by the above)
- `skill_ids.json`, `skill_info.json`, `build_skill_ids.py` – unchanged

## Output
`single_mode_load_common.chara_info` uses umadump's field names and encodings:
`card_id`, `speed/stamina/power/guts/wiz`, `max_*`, `fans`, `rarity`, `talent_level`,
`proper_*` (1=G … 8=S), `skill_point`, `skill_array` `[{skill_id, level}]`,
`skill_tips_array` `[{group_id, rarity, level}]` (hint levels).

`video_extras` holds what a memory dump doesn't: readable Uma name/outfit, growth rates,
and `skill_tree` (the old `skill_tree.json`: every buyable skill with cost, hint %, tier).

Notes
- `rarity` = stars shown on the card, `talent_level` = "Potential Lvl". `group_id` = skill id // 10.
  Both mappings are inferred, not verified against a memory dump.
- Not recoverable from video, so absent: `turn`, `scenario_id`, `support_card_array`, `default_max_*`, race history, etc.
