#!/usr/bin/env python3
"""Compare a career_data.json from this tool with a real umadump career dump.

Usage:  python check_against_dump.py career_data.json real_dump.json

Prints which chara_info fields match, which differ, and how skill_array / skill_tips_array line
up. Fields a video can never provide (turn, support cards, ...) are listed as 'not in video'.
"""
import json, sys

def chara(path):
    j = json.load(open(path, encoding="utf-8"))
    return j["single_mode_load_common"]["chara_info"]

got, ref = chara(sys.argv[1]), chara(sys.argv[2])
scalars = [k for k, v in ref.items() if not isinstance(v, (list, dict))]
same = [k for k in scalars if k in got and got[k] == ref[k]]
diff = [k for k in scalars if k in got and got[k] != ref[k]]
absent = [k for k in ref if k not in got]
print(f"scalar fields: {len(same)} match, {len(diff)} differ, {len([k for k in scalars if k not in got])} not in video")
for k in diff:
    print(f"  DIFFERS {k}: video {got[k]!r}  dump {ref[k]!r}")
sa_g = {(a['skill_id']): a['level'] for a in got.get('skill_array', [])}
sa_r = {(a['skill_id']): a['level'] for a in ref.get('skill_array', [])}
print(f"skill_array: {len(set(sa_g) & set(sa_r))}/{len(sa_r)} skills found;",
      "missing", sorted(set(sa_r) - set(sa_g)), "extra", sorted(set(sa_g) - set(sa_r)),
      "wrong level", [k for k in sa_g if k in sa_r and sa_g[k] != sa_r[k]])
t_g = {(t['group_id'], t['rarity']): t['level'] for t in got.get('skill_tips_array', [])}
t_r = {(t['group_id'], t['rarity']): t['level'] for t in ref.get('skill_tips_array', [])}
print(f"skill_tips_array: {sum(1 for k in t_g if t_r.get(k) == t_g[k])}/{len(t_r)} exact;",
      "missing", sorted(set(t_r) - set(t_g)), "extra", sorted(set(t_g) - set(t_r)),
      "wrong level", [(k, t_g[k], t_r[k]) for k in t_g if k in t_r and t_g[k] != t_r[k]])
print("top-level fields of chara_info the video can't provide:", ", ".join(absent))
