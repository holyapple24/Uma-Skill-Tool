# Uma career video → career_data.json

Upload a screen recording of the end of a career; get a `career_data.json` laid out like
umadump's active-career data (`single_mode_load_common.chara_info`).

## Record
One video (portrait iPhone recording, same shape as 1180×2556), any order:
1. **Complete Career** screen: Attributes tab (fans, the five current stats, aptitudes), then the **Skills** tab
   (the skills you already have -> `skill_array`; scroll slowly and pause on each page if there are more than fit)
2. Tap **Details** and leave the popup open ~1 second (stat caps, growth rates, potential level, stars, and every active condition). Optional for current stats: they are read from the Complete Career screen if you skip it or go fast
3. **Skills / Learn** list, scrolled top to bottom (skill points, costs, hint levels, obtained skills)

Anything missing is reported as a warning and left out of the JSON, never guessed.

## Files
- `streamlit_app.py` – the web app (upload → job → download)
- `career_video_to_json.py` – finds each screen in the video and reads it (also a CLI: `python career_video_to_json.py video.mp4 --out out/`)
- `skill_video_to_json.py` – the skill-list stitcher/reader from the original tool (used by the above)
- `check_against_dump.py` – `python check_against_dump.py career_data.json real_dump.json` compares a result with a real umadump career dump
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

## Checked against a real career
A recording of a finished career (480x1040 screen recording) was compared with the umadump JSON of the same run:
all 25 scalar fields matched (stats, caps, fans, stars, potential, all 10 aptitudes, skill points, card_id),
`skill_array` matched exactly (5/5), and 52 of 56 `skill_tips_array` entries matched with no wrong levels.
The 4 missing hints are skills that were already obtained: their card shows "Obtained" instead of a hint badge,
so the hint level isn't on screen.

Things the video code does that are inferred (they matched that one dump, but aren't verified more widely):
- an inherited unique skill's ID is `900000 + (unique id % 100000)` (110681 -> 910681), also for its hint group
- the Uma's own unique skill's `level` in `skill_array` equals Potential Lvl
- a stat at its cap shows a gold MAX badge in the popup; the value is taken from the cap shown under it

## Recent changes (career-b)
- Skill list is recognised on recordings whose "Skill Points" tag renders lime rather than teal.
- Hint badges ("Hint Lvl 3 / 30% OFF!") are read line by line from the badge's own bounding box, using the blue channel.
- ○/◎ marks are found by shape (they were being misread by OCR); name OCR adapts to grey "Obtained" cards.
- Skill names tolerate a one-letter OCR slip when the match is unambiguous (Moxte -> Moxie).
- The app lists what a video can't provide and what was inferred.
- Current stats come from the Complete Career screen (the Details popup is only needed for caps, growth, stars, potential).
- Skills that share a name (e.g. Firm Resolve) are told apart by their description text.
- Junk after a valid skill name (e.g. a sparkle over an Obtained card) no longer makes the skill lose its ID.
- Conditions: the first condition on the Details popup's Conditions tab is read and mapped to `chara_effect_id_array`.
  Known IDs live in `condition_ids.json` (currently only `practice perfect ○` = 10, taken from a real dump). To add one,
  put e.g. `"fast learner": <id>` in that file; the ID is the number in `chara_effect_id_array` of a dump that has it.
- `skill_array` also comes from the Complete Career Skills tab (names matched to IDs, unioned with the learn list's
  'Obtained' cards). Skill Pts and fans are read from that screen too when the Attributes tab isn't recorded.
- All active conditions on the popup are read, not just the first. IDs known so far are in `condition_ids.json`
  (Fast Learner still needs its ID from a dump).
- Any field normally read from the video that couldn't be read this time is named in a warning as a PLACEHOLDER.
- The Medium Straightaways/Corners ◎ case: ◎ is two concentric rings and is now detected; if a mark still can't be read, a
  tier whose ○/◎ partner you already own is taken as the other one.
- The progress bar follows the real work (video, popup, Complete Career, skills) and the time left counts down.
- The upload shows its own progress bar at the top of the screen (best effort: it hooks into Streamlit's upload request).
- Recent jobs can be deleted one by one (✕) or all at once; running jobs can't be stopped or deleted.
- The Details popup alone is enough for current stats, caps, growth, aptitudes, conditions and owned skills: its Skills tab is
  read like the Complete Career one (wrapped names and the unique skill's "Lvl n" included, which sets that skill's level).
  Only the fan count needs the Complete Career screen; without it fans is a placeholder (and the report says so).

