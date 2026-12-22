"""Ежедневное обновление журнала матчей для v3.1.

Вход: файл CSV (строки из https://api-web.nhle.com/v1/score/<дата>, по одной на матч):
  id,gameDate,awayAbbrev,awayScore,homeAbbrev,homeScore,gameState,lastPeriodType,startTimeUTC[,awaySog,homeSog]
Матчи в состоянии OFF/FINAL дописываются в games.json (append-only по id, старые не меняются).
Матчи FUT/PRE с gameDate = --slate попадают в upcoming.json.

python3 merge.py score.csv --slate 2026-12-23
"""
import json, sys, csv, argparse, datetime as dt

MAP = {"TBL": "TB", "NJD": "NJ", "SJS": "SJ", "LAK": "LA"}
TEAMS = set("ANA BOS BUF CAR CBJ CGY CHI COL DAL DET EDM FLA LA MIN MTL NJ NSH NYI NYR OTT PHI PIT SEA SJ STL TB TOR UTA VAN VGK WPG WSH".split())
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--slate", required=True); ap.add_argument("--keep-upcoming", action="store_true")
A = ap.parse_args()

G = json.load(open("games.json"))
import os
SH = json.load(open("shots.json")) if os.path.exists("shots.json") else {}
added, up, skipped = [], [], []
for row in csv.reader(open(A.csv)):
    row = [x.strip() for x in row]
    if len(row) < 9 or not row[0].isdigit():
        continue
    gid, d, a, sa, h, sh, state, lpt, start = row[:9]
    sog = row[9:11] if len(row) >= 11 and row[9].isdigit() and row[10].isdigit() else None
    a, h = MAP.get(a, a), MAP.get(h, h)
    if a not in TEAMS or h not in TEAMS or gid[4:6] != "02":
        skipped.append(gid); continue
    if state in ("OFF", "FINAL"):
        if gid in G:
            continue
        sa, sh = int(sa), int(sh)
        t = {"REG": "R", "OT": "O", "SO": "S"}.get(lpt)
        assert t and sa != sh, ("bad result", row)
        G[gid] = [d, a, sa, h, sh, t]; added.append(gid)
    if state in ("OFF", "FINAL") and sog and gid not in SH:
        SH[gid] = [int(sog[0]), int(sog[1])]
    elif d == A.slate and state in ("FUT", "PRE"):
        up.append(dict(id=gid, a=a, h=h, start=start))
    else:
        skipped.append(f"{gid}:{state}")

# проверки: уникальность, нет матчей одной команды дважды в один день
seen = {}
for gid, (d, a, sa, h, sh, t) in G.items():
    for tm in (a, h):
        assert (tm, d) not in seen, ("duplicate team-day", tm, d, gid, seen[(tm, d)])
        seen[(tm, d)] = gid
json.dump(G, open("games.json", "w"), separators=(",", ":"))
json.dump(SH, open("shots.json", "w"), separators=(",", ":"))
if not A.keep_upcoming: json.dump(dict(date=A.slate, games=sorted(up, key=lambda x: (x["start"], x["id"]))), open("upcoming.json", "w"), ensure_ascii=False, indent=0)
print(f"added {len(added)} results {added}; games.json now {len(G)}; upcoming {len(up)} for {A.slate}; skipped {skipped}")
