#!/usr/bin/env python3
"""Build skill_ids.json from a Safari .webarchive of https://gametora.com/umamusume/skills
(with "Show skill IDs" ticked, and "Show upcoming skills" if you want those too).

Usage:  python build_skill_ids.py Skill_List.webarchive [skill_ids.json]
Needs:  pip install beautifulsoup4
"""
import collections, json, plistlib, re, sys
from bs4 import BeautifulSoup

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else "skill_ids.json"
page = plistlib.load(open(src, "rb"))["WebMainResource"]["WebResourceData"].decode("utf-8", "replace")
soup = BeautifulSoup(page, "html.parser")
ids = collections.defaultdict(set)
rows = soup.select('div[class*="skills_table_row"]')
for r in rows:
    n = r.select_one('[class*="skills_table_jpname"]')
    d = r.select_one('[class*="skills_table_desc"]')
    if not n or not d:
        continue
    text = "".join(d.find_all(string=True, recursive=False)).strip()
    m = re.search(r"\((\d+)\)\s*$", text)
    if m:
        ids[n.get_text(strip=True)].add(int(m.group(1)))
out = {k: (sorted(v)[0] if len(v) == 1 else sorted(v)) for k, v in sorted(ids.items())}
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(f"{len(rows)} rows -> {sum(len(v) for v in ids.values())} skill IDs, {len(out)} names -> {dst}")
