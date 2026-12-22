"""Эксперимент v3.1: прошлый сезон как априорное знание, ансамбль, проверка «уверенных» прогнозов.

Правила: прогноз дня строится только по матчам ДО этого дня; коэффициенты не используются.
Подбор параметров — на валидации (1 окт – 30 ноя 2026), тест — 1–21 дек 2026 не трогается при подборе.
Отдельно: большой walk-forward по сезону 2025/26 (ноябрь – апрель) без априорных данных,
чтобы оценить точность по порогам уверенности на ~1100 матчах.
"""
import json, math, itertools, datetime as dt, sys, time
import numpy as np
from sklearn.linear_model import PoissonRegressor
from model import TEAMS, TI, outcome, load

# общий журнал: прошлый сезон + текущий
allg = json.load(open("prev_games.json")); allg.update(json.load(open("games.json")))
json.dump(allg, open("all_games.json", "w"))
G = load("all_games.json")
for g in G:
    g["season"] = 2025 if g["id"].startswith("2025") else 2026
PREV_END = max(g["date"] for g in G if g["season"] == 2025)
EPS = 1e-12


def weights(train, asof, hl, c, hl_prev):
    w = []
    for g in train:
        if g["season"] == 2026 or asof < dt.date(2026, 6, 1):
            w.append(0.5 ** ((asof - g["date"]).days / hl))
        else:  # прошлый сезон: доля c, затухание отсчитывается от конца того сезона
            w.append(c * 0.5 ** ((PREV_END - g["date"]).days / hl_prev))
    return np.array(w)


def fit(train, w, alpha):
    n = len(train); k = 1 + 2 * len(TEAMS)
    X = np.zeros((2 * n, k)); y = np.zeros(2 * n); ww = np.repeat(w, 2)
    for i, g in enumerate(train):
        for j, (atk, dfn, goals, home) in enumerate(((g["h"], g["a"], g["rh"], 1), (g["a"], g["h"], g["ra"], 0))):
            r = 2 * i + j
            X[r, 0] = home; X[r, 1 + TI[atk]] = 1; X[r, 1 + len(TEAMS) + TI[dfn]] = -1; y[r] = goals
    keep = ww > 1e-4
    return PoissonRegressor(alpha=alpha, max_iter=1000).fit(X[keep], y[keep], sample_weight=ww[keep])


def lam(m, g):
    def row(atk, dfn, home):
        x = np.zeros(m.coef_.shape[0]); x[0] = home; x[1 + TI[atk]] = 1; x[1 + len(TEAMS) + TI[dfn]] = -1
        return float(np.exp(m.intercept_ + x @ m.coef_))
    return row(g["h"], g["a"], 1), row(g["a"], g["h"], 0)


def pts_pct(games):
    pts = {t: 0 for t in TEAMS}; gp = {t: 0 for t in TEAMS}; hw = 0
    for x in games:
        win = x["h"] if x["gh"] > x["ga"] else x["a"]; los = x["a"] if win == x["h"] else x["h"]
        pts[win] += 2; pts[los] += 1 if x["t"] in ("O", "S") else 0; gp[win] += 1; gp[los] += 1
        hw += win == x["h"]
    return pts, gp, hw


def ptsmodel(cur, g, prior, K=20):
    pts, gp, hw = pts_pct(cur)
    s = {t: (pts[t] + 2 * K * prior[t]) / (2 * (gp[t] + K)) for t in TEAMS}
    sh, sa = s[g["h"]], s[g["a"]]
    p = sh * (1 - sa) / (sh * (1 - sa) + sa * (1 - sh))
    home = math.log((hw + 50) / (len(cur) - hw + 50))
    return 1 / (1 + math.exp(-(math.log(p / (1 - p)) + home)))


def run(season, lo, hi, hl=30, alpha=0.06, dk=1.3, c=0.0, hl_prev=120, shrink=0.5):
    """Walk-forward по дням [lo, hi] сезона season. c>0 — подмешивать прошлый сезон (только для 2026)."""
    prevg = [g for g in G if g["season"] == 2025]
    if season == 2026:
        pp, pg, _ = pts_pct(prevg)
        prior = {t: 0.5 + shrink * (pp[t] / (2 * pg[t]) - 0.5) for t in TEAMS}
    else:
        prior = {t: 0.5 for t in TEAMS}
    rows = []
    for d in sorted({g["date"] for g in G if g["season"] == season and lo <= g["date"] <= hi}):
        cur = [g for g in G if g["season"] == season and g["date"] < d]
        train = cur + (prevg if (season == 2026 and c > 0) else [])
        if len(train) < 40:
            continue
        base = train if len(cur) < 100 else cur
        hw = sum(g["gh"] > g["ga"] for g in base) / len(base)
        ties = [g for g in base if g["t"] in ("O", "S")]
        q = (sum(g["gh"] > g["ga"] for g in ties) + 10) / (len(ties) + 20)
        m = fit(train, weights(train, d, hl, c, hl_prev), alpha)
        for g in [g for g in G if g["date"] == d and g["season"] == season]:
            lh, la = lam(m, g)
            o = outcome(lh, la, dk, q)
            y60 = 0 if g["rh"] > g["ra"] else (1 if g["rh"] == g["ra"] else 2)
            rows.append(dict(id=g["id"], date=str(d), a=g["a"], h=g["h"], yh=int(g["gh"] > g["ga"]), y60=y60,
                             p=o["ph"], p60=o["p60"], pts=ptsmodel(cur, g, prior), base=hw))
    return rows


def met(rows, key):
    y = np.array([r["yh"] for r in rows]); p = np.array([r[key] for r in rows])
    return dict(n=len(rows), acc=float(np.mean((p >= .5) == (y == 1))), brier=float(np.mean((p - y) ** 2)),
                ll=float(-np.mean(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS))))


def ll60(rows):
    return float(np.mean([-math.log(r["p60"][r["y60"]] + EPS) for r in rows]))


def add_ens(rows, w):
    for r in rows:
        r["ens"] = w * r["p"] + (1 - w) * r["pts"]
    return rows


def conf_table(rows, key, ths=(0.55, 0.60, 0.62, 0.65, 0.68, 0.70, 0.75)):
    out = []
    for t in ths:
        sel = [r for r in rows if max(r[key], 1 - r[key]) >= t]
        if not sel:
            out.append(dict(th=t, n=0)); continue
        hit = [int((r[key] >= .5) == (r["yh"] == 1)) for r in sel]
        k = sum(hit); n = len(hit)
        # 95% интервал Уилсона
        z = 1.96; ph = k / n; den = 1 + z * z / n
        ctr = (ph + z * z / (2 * n)) / den; hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        out.append(dict(th=t, n=n, share=n / len(rows), acc=ph, lo=ctr - hw, hi=ctr + hw,
                        avg_p=float(np.mean([max(r[key], 1 - r[key]) for r in sel]))))
    return out


if __name__ == "__main__":
    VAL = (dt.date(2026, 10, 1), dt.date(2026, 11, 30))
    TEST = (dt.date(2026, 12, 1), dt.date(2026, 12, 21))
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "grid"
    if mode == "grid":
        res = []
        for hl, al, c, hp in itertools.product([30, 60], [0.03, 0.06, 0.1], [0.0, 0.15, 0.3, 0.6], [60, 180]):
            if c == 0 and hp == 180:
                continue
            r = run(2026, *VAL, hl=hl, alpha=al, c=c, hl_prev=hp)
            # сравниваем на одинаковом наборе: матчи с 1 ноября (где есть и модель без прошлого сезона)
            rn = [x for x in r if x["date"] >= "2026-11-01"]
            res.append(dict(hl=hl, alpha=al, c=c, hl_prev=hp, ll_nov=met(rn, "p")["ll"], ll60_nov=ll60(rn),
                            ll_all=met(r, "p")["ll"], n_all=len(r), acc_nov=met(rn, "p")["acc"]))
            print(res[-1], round(time.time() - t0), flush=True)
        json.dump(res, open("exp2_grid.json", "w"), indent=1)
