"""Усталость/перелёты и «удача» (PDO): дают ли они то, чего модель ещё не знает?
Смотрим на остаток y − p (факт минус прогноз v3.1) по группам. Если группа систематически
выше/ниже нуля за пределами погрешности — фактор стоит добавить в модель."""
import json, math, collections, datetime as dt, numpy as np
from exp2 import G
C = {"ANA":(33.81,-117.88,-8),"BOS":(42.37,-71.06,-5),"BUF":(42.88,-78.88,-5),"CAR":(35.80,-78.72,-5),"CBJ":(39.97,-83.01,-5),
"CGY":(51.04,-114.05,-7),"CHI":(41.88,-87.67,-6),"COL":(39.75,-105.01,-7),"DAL":(32.79,-96.81,-6),"DET":(42.34,-83.06,-5),
"EDM":(53.55,-113.50,-7),"FLA":(26.16,-80.33,-5),"LA":(34.04,-118.27,-8),"MIN":(44.94,-93.10,-6),"MTL":(45.50,-73.57,-5),
"NJ":(40.73,-74.17,-5),"NSH":(36.16,-86.78,-6),"NYI":(40.72,-73.59,-5),"NYR":(40.75,-73.99,-5),"OTT":(45.30,-75.93,-5),
"PHI":(39.90,-75.17,-5),"PIT":(40.44,-79.99,-5),"SEA":(47.62,-122.35,-8),"SJ":(37.33,-121.90,-8),"STL":(38.63,-90.20,-6),
"TB":(27.94,-82.45,-5),"TOR":(43.64,-79.38,-5),"UTA":(40.77,-111.90,-7),"VAN":(49.28,-123.11,-8),"VGK":(36.10,-115.18,-8),
"WPG":(49.89,-97.14,-6),"WSH":(38.90,-77.02,-5)}
def km(a, b):
    (la1, lo1, _), (la2, lo2, _) = C[a], C[b]
    p = math.pi / 180; h = math.sin((la2-la1)*p/2)**2 + math.cos(la1*p)*math.cos(la2*p)*math.sin((lo2-lo1)*p/2)**2
    return 12742 * math.asin(math.sqrt(h))
R = json.load(open("exp2_rows.json")); T = json.load(open("exp2_report.json"))["test"]
pred = {r["id"]: 0.75 * r["p"] + 0.25 * r["pts"] for r in R["big"] + R["val"] + T}
GG = sorted(G, key=lambda g: (g["date"], g["id"]))
last = {}   # команда -> (дата, где играла)
feat = []
for g in GG:
    f = {}
    for s, t in (("a", g["a"]), ("h", g["h"])):
        L = last.get(t)
        if L and L[2] == g["season"]:
            rest = (g["date"] - L[0]).days; dist = km(L[1], g["h"]); tz = C[g["h"]][2] - C[L[1]][2]
        else:
            rest, dist, tz = 9, 0, 0
        f[s] = dict(rest=rest, dist=dist, tz=tz, b2b=rest == 1)
    for t in (g["a"], g["h"]): last[t] = (g["date"], g["h"], g["season"])
    if g["id"] in pred: feat.append((g, f, g["gh"] > g["ga"], pred[g["id"]]))
print("матчей с прогнозом:", len(feat))
def show(name, sel):
    if len(sel) < 25: print(f"  {name}: мало матчей ({len(sel)})"); return
    y = np.array([float(x[2]) for x in sel]); p = np.array([x[3] for x in sel]); d = y - p
    print(f"  {name}: {len(sel)} матчей, хозяева выиграли {y.mean():.1%}, модель ждала {p.mean():.1%}, разница {d.mean():+.1%} ± {1.96*d.std()/len(d)**.5:.1%}")
print("УСТАЛОСТЬ (разница — сверх того, что уже знает модель; + значит хозяевам лучше, чем ждали)")
show("гости второй день подряд, хозяева отдохнули", [x for x in feat if x[1]["a"]["b2b"] and not x[1]["h"]["b2b"]])
show("хозяева второй день подряд, гости отдохнули", [x for x in feat if x[1]["h"]["b2b"] and not x[1]["a"]["b2b"]])
show("оба второй день подряд", [x for x in feat if x[1]["h"]["b2b"] and x[1]["a"]["b2b"]])
show("гости b2b и перелёт > 1000 км", [x for x in feat if x[1]["a"]["b2b"] and x[1]["a"]["dist"] > 1000])
show("гости сменили 2+ часовых пояса с прошлого матча", [x for x in feat if abs(x[1]["a"]["tz"]) >= 2])
show("гости летели на восток через 2+ пояса", [x for x in feat if x[1]["a"]["tz"] >= 2])
show("гости летели на запад через 2+ пояса", [x for x in feat if x[1]["a"]["tz"] <= -2])
show("гости отдыхали 3+ дня, хозяева b2b", [x for x in feat if x[1]["a"]["rest"] >= 3 and x[1]["h"]["b2b"]])
# --- удача: PDO по последним 10 матчам (только текущий сезон: броски из журналов вратарей)
import csv
team_of = collections.defaultdict(set)
for t, i, *_ in csv.reader(open("gk/roster2026.csv")): team_of[i].add(t)
GI = {g["id"]: g for g in G}
sa = collections.Counter()  # (gid, team) -> броски по воротам команды
for line in open("gk/logs2026.txt"):
    pid, s = line.strip().split("|")
    for e in s.split():
        n, st, a, ga = map(int, e.split(":")); gid = "202602%04d" % n; g = GI.get(gid)
        if not g: continue
        side = [x for x in (g["a"], g["h"]) if x in team_of[pid]]
        if len(side) == 1: sa[(gid, side[0])] += a
hist = collections.defaultdict(list); lucky = []
for g in [g for g in GG if g["season"] == 2026]:
    if g["id"] in pred:
        pdo = {}
        for t in (g["a"], g["h"]):
            H = hist[t][-10:]
            if len(H) >= 8:
                sf = sum(x[0] for x in H); s_a = sum(x[1] for x in H); gf = sum(x[2] for x in H); ga = sum(x[3] for x in H)
                pdo[t] = (gf / sf + 1 - ga / s_a) * 1000 if sf and s_a else None
        if len(pdo) == 2 and None not in pdo.values():
            lucky.append((g, pdo[g["h"]] - pdo[g["a"]], g["gh"] > g["ga"], pred[g["id"]]))
    for t, o in ((g["a"], g["h"]), (g["h"], g["a"])):
        if (g["id"], t) in sa and (g["id"], o) in sa:
            gf = g["ga"] if t == g["a"] else g["gh"]; ga = g["gh"] if t == g["a"] else g["ga"]
            if g["t"] == "S": gf, ga = min(gf, ga), min(gf, ga)   # гол за буллиты не считаем
            hist[t].append((sa[(g["id"], o)], sa[(g["id"], t)], gf, ga))
print("\nУДАЧА (PDO = % реализации + % сейвов за последние 10 игр; 1000 — норма, выше — «везёт»)")
show("хозяевам везло сильнее (PDO хоз − гост > +30)", [(g, 0, y, p) for g, d, y, p in lucky if d > 30])
show("гостям везло сильнее (PDO хоз − гост < −30)", [(g, 0, y, p) for g, d, y, p in lucky if d < -30])
show("удача примерно равна", [(g, 0, y, p) for g, d, y, p in lucky if abs(d) <= 30])
