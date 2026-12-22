"""v3.3-кандидат: рейтинг по броскам. λ = λ_голы^(1−w) · λ_броски^w, где λ_броски = ожидаемые броски × средняя реализация лиги.
Броски — из журналов вратарей (сумма бросков по воротам команды в матче). Подбор w — на ноябре, тест — декабрь."""
import json, math, csv, collections, datetime as dt, itertools, numpy as np
from sklearn.linear_model import PoissonRegressor
from exp2 import G, fit, weights, lam, pts_pct, ptsmodel, met, ll60, conf_table, TEAMS, TI, EPS
from model import outcome
GI = {g["id"]: g for g in G}
team_of = collections.defaultdict(set)
for t, i, *_ in csv.reader(open("gk/roster2026.csv")): team_of[i].add(t)
SA = collections.Counter()
for line in open("gk/logs2026.txt"):
    pid, s = line.strip().split("|")
    for e in s.split():
        n, st, a, ga = map(int, e.split(":")); g = GI.get("202602%04d" % n)
        if not g: continue
        side = [x for x in (g["a"], g["h"]) if x in team_of[pid]]
        if pid == "8482076" and g["id"] in ("2026020291", "2026020418"): side = ["WPG"]
        if len(side) == 1: SA[(g["id"], side[0])] += a
cur = sorted([g for g in G if g["season"] == 2026], key=lambda g: (g["date"], g["id"]))
for g in cur:   # броски команды = броски по воротам соперника
    g["sh"] = SA.get((g["id"], g["a"])); g["sa_"] = SA.get((g["id"], g["h"]))   # sh: броски хозяев (по гостям), sa_: броски гостей
prevg = [g for g in G if g["season"] == 2025]
pp, pg, _ = pts_pct(prevg); PRI = {t: 0.5 + 0.5 * (pp[t] / (2 * pg[t]) - 0.5) for t in TEAMS}
B2B = 0.35

def fit_shots(train, d, hl, alpha):
    rows = [g for g in train if g.get("sh") and g.get("sa_")]
    n = len(rows); X = np.zeros((2 * n, 1 + 2 * len(TEAMS))); y = np.zeros(2 * n); w = np.zeros(2 * n)
    for i, g in enumerate(rows):
        wt = 0.5 ** ((d - g["date"]).days / hl)
        for j, (atk, dfn, s, home) in enumerate(((g["h"], g["a"], g["sh"], 1), (g["a"], g["h"], g["sa_"], 0))):
            r = 2 * i + j; X[r, 0] = home; X[r, 1 + TI[atk]] = 1; X[r, 1 + len(TEAMS) + TI[dfn]] = -1; y[r] = s; w[r] = wt
    conv = sum(g["rh"] + g["ra"] for g in rows) / sum(g["sh"] + g["sa_"] for g in rows)
    return PoissonRegressor(alpha=alpha, max_iter=1000).fit(X, y, sample_weight=w), conv

rest = {}
last = {}
for g in sorted(G, key=lambda g: (g["date"], g["id"])):
    for s, t in (("a", g["a"]), ("h", g["h"])):
        L = last.get(t); rest[(g["id"], s)] = (g["date"] - L[0]).days if L and L[1] == g["season"] else 9
    for t in (g["a"], g["h"]): last[t] = (g["date"], g["season"])

def run(lo, hi, w=0.0, hl_s=45, al_s=0.03, P=dict(hl=30, alpha=0.06, c=0.15, hl_prev=60), dk=1.3, W=0.75):
    out = []
    for d in sorted({g["date"] for g in cur if lo <= g["date"] <= hi}):
        cu = [g for g in cur if g["date"] < d]; train = cu + prevg
        base = train if len(cu) < 100 else cu
        ties = [g for g in base if g["t"] in ("O", "S")]; q = (sum(g["gh"] > g["ga"] for g in ties) + 10) / (len(ties) + 20)
        m = fit(train, weights(train, d, P["hl"], P["c"], P["hl_prev"]), P["alpha"])
        ms, conv = fit_shots(cu, d, hl_s, al_s) if w > 0 and len(cu) > 60 else (None, None)
        for g in [g for g in cur if g["date"] == d]:
            lh, la = lam(m, g)
            if ms is not None:
                sh, sa = lam(ms, g)
                lh = lh ** (1 - w) * (sh * conv) ** w; la = la ** (1 - w) * (sa * conv) ** w
            o = outcome(lh, la, dk, q)
            p = W * o["ph"] + (1 - W) * ptsmodel(cu, g, PRI)
            if rest[(g["id"], "a")] == 1 and rest[(g["id"], "h")] != 1:
                p = 1 / (1 + math.exp(-(math.log(p / (1 - p)) + B2B)))
            y60 = 0 if g["rh"] > g["ra"] else (1 if g["rh"] == g["ra"] else 2)
            out.append(dict(id=g["id"], date=str(d), yh=int(g["gh"] > g["ga"]), y60=y60, ens=p, p60=o["p60"], tot=g["ga"] + g["gh"], et=lh + la))
    return out

if __name__ == "__main__":
    print("матчей с бросками:", sum(1 for g in cur if g.get("sh") and g.get("sa_")), "из", len(cur))
    VAL = (dt.date(2026, 11, 1), dt.date(2026, 11, 30)); TEST = (dt.date(2026, 12, 1), dt.date(2026, 12, 21))
    res = []
    for w, hl_s in itertools.product([0, 0.25, 0.5, 0.75], [30, 60]):
        if w == 0 and hl_s == 60: continue
        r = run(*VAL, w=w, hl_s=hl_s)
        res.append((round(met(r, "ens")["ll"], 4), round(ll60(r), 4), round(met(r, "ens")["acc"], 3), w, hl_s)); print(res[-1], flush=True)
    best = min(res); w, hl_s = best[3], best[4]; print("лучшее:", best)
    t0 = run(*TEST, w=0); t1 = run(*TEST, w=w, hl_s=hl_s)
    v0 = run(*VAL, w=0); v1 = run(*VAL, w=w, hl_s=hl_s)
    for nm, a, b in (("НОЯБРЬ", v0, v1), ("ДЕКАБРЬ-ТЕСТ", t0, t1), ("ВМЕСТЕ", v0 + t0, v1 + t1)):
        print(nm, "без бросков", {k: round(x, 4) for k, x in met(a, "ens").items()}, "| с бросками", {k: round(x, 4) for k, x in met(b, "ens").items()})
        print("   🎯65%+", [(x["n"], round(x["acc"], 3)) for x in conf_table(a, "ens") if x["th"] == 0.65], "→", [(x["n"], round(x["acc"], 3)) for x in conf_table(b, "ens") if x["th"] == 0.65])
        print("   ошибка тотала MAE", round(np.mean([abs(r["tot"] - r["et"] - 0.25) for r in a]), 3), "→", round(np.mean([abs(r["tot"] - r["et"] - 0.25) for r in b]), 3))
    y = np.array([r["yh"] for r in t0 + v0])
    d = np.array([-(r1["yh"]*math.log(r1["ens"])+(1-r1["yh"])*math.log(1-r1["ens"])) + (r0["yh"]*math.log(r0["ens"])+(1-r0["yh"])*math.log(1-r0["ens"])) for r0, r1 in zip(v0 + t0, v1 + t1)])
    bs = [np.mean(np.random.default_rng(i).choice(d, len(d))) for i in range(2000)]
    print("log loss (с бросками − без) ноябрь+декабрь:", round(d.mean(), 4), "CI", np.percentile(bs, [2.5, 97.5]).round(4))
    json.dump(dict(w=w, hl_s=hl_s, grid=res), open("exp6_result.json", "w"))
