"""Эксперимент v3.2: стартовый вратарь.

Качество вратаря к дате матча = сглаженный % отражённых бросков ДО этого матча:
  (сейвы прошлого сезона + сейвы этого сезона до матча + K·лига) / (броски того же + K).
База команды = средневзвешенное (полупериод 30 дн.) качество её стартовых вратарей в прошлых матчах сезона
(это то, что уже «зашито» в оборону команды в модели голов).
Поправка: ожидаемые голы соперника × ((1 − q_вратаря) / (1 − q_базы))^k. k подбирается на валидации.
"""
import json, csv, math, datetime as dt, collections, sys, itertools
import numpy as np
from exp2 import G, fit, weights, lam, pts_pct, ptsmodel, met, ll60, conf_table, TEAMS, EPS
from model import outcome

GG = {g["id"]: g for g in G}
# --- журналы вратарей
team_of = collections.defaultdict(set)
for t, i, *_ in csv.reader(open("gk/roster2026.csv")):
    team_of[i].add(t)
logs = {}
for line in open("gk/logs2026.txt"):
    pid, s = line.strip().split("|")
    logs[pid] = [tuple(int(v) for v in e.split(":")) for e in s.split()]
start = {}            # (gid, team) -> pid
app = collections.defaultdict(list)   # pid -> [(date, sa, ga)]
for pid, es in logs.items():
    for n, s, sa, ga in es:
        gid = "202602%04d" % n
        g = GG.get(gid)
        if not g:
            continue
        side = [x for x in (g["a"], g["h"]) if x in team_of[pid]]
        if len(side) == 2:   # вратарь, сыгравший за обе команды (обмен): по второму вратарю соперника
            side = [x for x in side if not any(start.get((gid, x)) == p for p in logs if p != pid)]
            if len(side) != 1:
                side = side[:1]
        if s and side:
            start[(gid, side[0])] = pid
        app[pid].append((g["date"], sa, ga))
# двойная проверка для обменянного Доуса: в 291 и 418 за NJ стоял другой
for gid in ("2026020291", "2026020418"):
    start[(gid, "WPG")] = "8482076"
cur = sorted([g for g in G if g["season"] == 2026], key=lambda g: (g["date"], g["id"]))
# пропуски: самый частый стартер команды в 10 предыдущих матчах
miss = 0
for g in cur:
    for t in (g["a"], g["h"]):
        if (g["id"], t) not in start:
            prev = [start[(x["id"], t)] for x in cur if x["date"] < g["date"] and t in (x["a"], x["h"]) and (x["id"], t) in start][-10:]
            start[(g["id"], t)] = collections.Counter(prev).most_common(1)[0][0]; miss += 1
prior = collections.defaultdict(lambda: [0, 0])
for t, i, n, s, sa, ga in csv.reader(open("gk/prev2025.csv")):
    prior[i][0] += int(sa); prior[i][1] += int(ga)
LSA = sum(sa for v in app.values() for d, sa, ga in v); LGA = sum(ga for v in app.values() for d, sa, ga in v)
LSV = 1 - LGA / LSA


def q_goalie(pid, d, K=600):
    sa = prior[pid][0] + sum(x[1] for x in app[pid] if x[0] < d)
    ga = prior[pid][1] + sum(x[2] for x in app[pid] if x[0] < d)
    return (sa - ga + K * LSV) / (sa + K)


def q_base(team, d, hl=30):
    num = den = 0.0
    for x in cur:
        if x["date"] >= d:
            break
        if team in (x["a"], x["h"]):
            w = 0.5 ** ((d - x["date"]).days / hl)
            num += w * q_goalie(start[(x["id"], team)], x["date"]); den += w
    return num / den if den else LSV


def run(lo, hi, k=1.0, K=600, w_ens=0.75, P=dict(hl=30, alpha=0.06, c=0.15, hl_prev=60), dk=1.3):
    prevg = [g for g in G if g["season"] == 2025]
    pp, pg, _ = pts_pct(prevg)
    pri = {t: 0.5 + 0.5 * (pp[t] / (2 * pg[t]) - 0.5) for t in TEAMS}
    rows = []
    for d in sorted({g["date"] for g in cur if lo <= g["date"] <= hi}):
        cu = [g for g in cur if g["date"] < d]
        train = cu + prevg
        base = train if len(cu) < 100 else cu
        hw = sum(g["gh"] > g["ga"] for g in base) / len(base)
        ties = [g for g in base if g["t"] in ("O", "S")]
        q = (sum(g["gh"] > g["ga"] for g in ties) + 10) / (len(ties) + 20)
        m = fit(train, weights(train, d, P["hl"], P["c"], P["hl_prev"]), P["alpha"])
        for g in [g for g in cur if g["date"] == d]:
            lh, la = lam(m, g)
            qa, qh = q_goalie(start[(g["id"], g["a"])], d, K), q_goalie(start[(g["id"], g["h"])], d, K)
            ba, bh = q_base(g["a"], d), q_base(g["h"], d)
            ma = ((1 - qa) / (1 - ba)) ** k   # гости в воротах → меняются голы хозяев
            mh = ((1 - qh) / (1 - bh)) ** k
            o = outcome(lh * ma, la * mh, dk, q)
            o0 = outcome(lh, la, dk, q)
            p_pts = ptsmodel(cu, g, pri)
            y60 = 0 if g["rh"] > g["ra"] else (1 if g["rh"] == g["ra"] else 2)
            rows.append(dict(id=g["id"], date=str(d), a=g["a"], h=g["h"], yh=int(g["gh"] > g["ga"]), y60=y60,
                             p=o["ph"], p60=o["p60"], p0=o0["ph"], pts=p_pts, base=hw, ma=ma, mh=mh,
                             ens=w_ens * o["ph"] + (1 - w_ens) * p_pts, ens0=w_ens * o0["ph"] + (1 - w_ens) * p_pts,
                             tot=g["ga"] + g["gh"], etot=(lh * ma + la * mh)))
    return rows


if __name__ == "__main__":
    print("league sv", round(LSV, 4), "filled", miss)
    VAL = (dt.date(2026, 10, 1), dt.date(2026, 11, 30)); TEST = (dt.date(2026, 12, 1), dt.date(2026, 12, 21))
    res = []
    for k, K in itertools.product([0, 0.5, 1.0, 1.5], [300, 600, 1500]):
        if k == 0 and K != 600: continue
        r = run(*VAL, k=k, K=K)
        res.append((met(r, "ens")["ll"], ll60(r), met(r, "ens")["acc"], k, K)); print(res[-1], flush=True)
    res.sort(); _, _, _, k, K = res[0]
    print("best k", k, "K", K)
    t = run(*TEST, k=k, K=K)
    for key in ("ens0", "ens", "p0", "p"):
        print("TEST", key, {a: round(b, 4) for a, b in met(t, key).items()})
    v = run(*VAL, k=k, K=K)
    for name, rows in (("VAL", v), ("TEST", t), ("ALL", v + t)):
        for key in ("ens0", "ens"):
            c = [x for x in conf_table(rows, key) if x["th"] in (0.6, 0.65)]
            print(name, key, [(x["th"], x["n"], round(x.get("acc", 0), 3)) for x in c])
    # бутстреп разницы log loss на всём (val+test)
    A = v + t; y = np.array([r["yh"] for r in A])
    def ll(p): return -(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS))
    d = ll(np.array([r["ens"] for r in A])) - ll(np.array([r["ens0"] for r in A]))
    bs = [np.mean(np.random.default_rng(i).choice(d, len(d))) for i in range(2000)]
    print("ALL ll diff (с вратарём − без)", round(d.mean(), 4), "CI", np.percentile(bs, [2.5, 97.5]).round(4))
    big = [r for r in A if abs(math.log(r["ma"])) + abs(math.log(r["mh"])) > 0.1]
    yb = np.array([r["yh"] for r in big])
    print("матчи с заметной поправкой", len(big), "угадано без", np.mean((np.array([r["ens0"] for r in big]) >= .5) == (yb == 1)).round(3),
          "с", np.mean((np.array([r["ens"] for r in big]) >= .5) == (yb == 1)).round(3))
    json.dump(dict(k=k, K=K, grid=res), open("exp3_result.json", "w"))
