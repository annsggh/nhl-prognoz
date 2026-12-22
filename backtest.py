"""Walk-forward: прогноз каждого игрового дня строится только по матчам до него.
Валидация (подбор параметров): 1–30 ноября. Тест (не трогается при подборе): 1–21 декабря."""
import json, math, itertools, datetime as dt, sys
import numpy as np
from model import load, fit, lambdas, outcome, total_dist, ptsmodel

G = load()
VAL = (dt.date(2026, 11, 1), dt.date(2026, 11, 30))
TEST = (dt.date(2026, 12, 1), dt.date(2026, 12, 21))
EPS = 1e-12


def days(lo, hi):
    return sorted({g["date"] for g in G if lo <= g["date"] <= hi})


def run(period, hl, alpha, dk, use_rest=True):
    rows = []
    for d in days(*period):
        train = [g for g in G if g["date"] < d]
        hw = sum((g["gh"] > g["ga"]) for g in train) / len(train)
        ties = [g for g in train if g["t"] in ("O", "S")]
        q = (sum(g["gh"] > g["ga"] for g in ties) + 10) / (len(ties) + 20)
        reg = [g for g in train if g["t"] == "R"]
        base60 = np.array([sum(g["rh"] > g["ra"] for g in reg), len(ties), sum(g["ra"] > g["rh"] for g in reg)], float)
        base60 /= base60.sum()
        m = fit(train, d, hl, alpha, use_rest)
        for g in [g for g in G if g["date"] == d]:
            lh, la = lambdas(m, g)
            o = outcome(lh, la, dk, q)
            td = total_dist(o["M"])
            y60 = 0 if g["rh"] > g["ra"] else (1 if g["rh"] == g["ra"] else 2)
            rows.append(dict(id=g["id"], date=str(d), a=g["a"], h=g["h"], yh=int(g["gh"] > g["ga"]), y60=y60,
                             tot=g["ga"] + g["gh"], score=(g["gh"], g["ga"]),
                             p_new=o["ph"], p60=o["p60"], lh=lh, la=la, etot=float((np.arange(len(td)) * td).sum()),
                             mode=np.unravel_index(o["M"].argmax(), o["M"].shape),
                             p_old=ptsmodel(train, g), p_base=hw, p60_base=tuple(base60)))
    return rows


def metrics(rows, key):
    y = np.array([r["yh"] for r in rows]); p = np.array([r[key] for r in rows])
    acc = float(np.mean((p >= .5) == (y == 1)))
    brier = float(np.mean((p - y) ** 2))
    ll = float(-np.mean(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS)))
    return acc, brier, ll


def metrics60(rows, key):
    b = []; l = []
    for r in rows:
        p = np.array(r[key]); o = np.zeros(3); o[r["y60"]] = 1
        b.append(((p - o) ** 2).sum()); l.append(-math.log(p[r["y60"]] + EPS))
    return float(np.mean(b)), float(np.mean(l))


if __name__ == "__main__":
    grid = list(itertools.product([30, 60, 120], [0.03, 0.06, 0.1, 0.2, 0.4], [1.15, 1.3, 1.45, 1.6]))
    res = []
    for hl, al, dk in grid:
        r = run(VAL, hl, al, dk)
        res.append((metrics60(r, "p60")[1], metrics(r, "p_new")[2], hl, al, dk))
    res.sort()
    print("validation top-5 (logloss60, logloss2, half_life, alpha, draw_k):")
    for x in res[:5]: print(" ", [round(v, 4) if isinstance(v, float) else v for v in x])
    _, _, hl, al, dk = res[0]
    # абляция календаря на валидации с лучшими параметрами
    rn = run(VAL, hl, al, dk, use_rest=False)
    print("validation without rest feature: logloss60 %.4f logloss2 %.4f" % (metrics60(rn, "p60")[1], metrics(rn, "p_new")[2]))
    json.dump(dict(half_life=hl, alpha=al, draw_k=dk), open("params.json", "w"))
