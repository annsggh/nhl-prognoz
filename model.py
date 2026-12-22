"""Независимая статистическая модель НХЛ (v3) и walk-forward проверка.

Модель голов: Пуассон, log(λ) = μ + дом + атака[команда] − оборона[соперник] + усталость.
Обучается только на матчах ДО даты прогноза, с временным затуханием и L2-регуляризацией.
Цель — голы основного времени (60 минут); коэффициенты букмекеров не используются.
"""
import json, math, datetime as dt
import numpy as np
from sklearn.linear_model import PoissonRegressor

TEAMS = ["ANA","BOS","BUF","CAR","CBJ","CGY","CHI","COL","DAL","DET","EDM","FLA","LA","MIN","MTL","NJ",
         "NSH","NYI","NYR","OTT","PHI","PIT","SEA","SJ","STL","TB","TOR","UTA","VAN","VGK","WPG","WSH"]
TI = {t: i for i, t in enumerate(TEAMS)}
MAXG = 12


def load(path="games.json"):
    G = json.load(open(path))
    out = []
    for gid, (d, a, ga, h, gh, t) in G.items():
        reg_a, reg_h = (min(ga, gh), min(ga, gh)) if t in ("O", "S") else (ga, gh)
        out.append(dict(id=gid, date=dt.date.fromisoformat(d), a=a, h=h, ga=ga, gh=gh, t=t, ra=reg_a, rh=reg_h))
    out.sort(key=lambda g: (g["date"], g["id"]))
    # дни отдыха: по завершённым матчам до этой даты
    last = {}
    for g in out:
        for side in ("a", "h"):
            tm = g[side]
            g["rest_" + side] = (g["date"] - last[tm]).days if tm in last else 9
        for side in ("a", "h"):
            last[g[side]] = g["date"]
    return out


def b2b(rest):
    return 1.0 if rest == 1 else 0.0


def fit(train, asof, half_life, alpha, use_rest=True):
    n = len(train)
    k = 1 + 2 * len(TEAMS) + (2 if use_rest else 0)
    X = np.zeros((2 * n, k)); y = np.zeros(2 * n); w = np.zeros(2 * n)
    for i, g in enumerate(train):
        wt = 0.5 ** ((asof - g["date"]).days / half_life)
        for j, (atk, dfn, goals, home, rs, ro) in enumerate((
                (g["h"], g["a"], g["rh"], 1, g["rest_h"], g["rest_a"]),
                (g["a"], g["h"], g["ra"], 0, g["rest_a"], g["rest_h"]))):
            r = 2 * i + j
            X[r, 0] = home
            X[r, 1 + TI[atk]] = 1
            X[r, 1 + len(TEAMS) + TI[dfn]] = -1
            if use_rest:
                X[r, -2] = b2b(rs); X[r, -1] = b2b(ro)
            y[r] = goals; w[r] = wt
    m = PoissonRegressor(alpha=alpha, max_iter=1000).fit(X, y, sample_weight=w)
    return m, use_rest


def lambdas(model, g):
    m, use_rest = model
    def row(atk, dfn, home, rs, ro):
        x = np.zeros(m.coef_.shape[0]); x[0] = home; x[1 + TI[atk]] = 1; x[1 + len(TEAMS) + TI[dfn]] = -1
        if use_rest: x[-2] = b2b(rs); x[-1] = b2b(ro)
        return float(np.exp(m.intercept_ + x @ m.coef_))
    return row(g["h"], g["a"], 1, g["rest_h"], g["rest_a"]), row(g["a"], g["h"], 0, g["rest_a"], g["rest_h"])


def pois(l):
    p = np.array([math.exp(-l) * l ** k / math.factorial(k) for k in range(MAXG + 1)])
    return p / p.sum()


def outcome(lh, la, draw_k=1.0, q_home_ot=0.5):
    M = np.outer(pois(lh), pois(la))  # [голы хозяев, голы гостей]
    M[np.diag_indices_from(M)] *= draw_k
    M /= M.sum()
    ph = np.tril(M, -1).sum(); pd = np.trace(M); pa = np.triu(M, 1).sum()
    final_h = ph + pd * q_home_ot
    return dict(p60=(ph, pd, pa), ph=final_h, M=M)


def total_dist(M):
    """Распределение финального тотала: при ничьей в 60 минут победителю ОТ/буллитов засчитывается +1."""
    n = M.shape[0]; d = np.zeros(2 * n + 2)
    for i in range(n):
        for j in range(n):
            d[i + j + (1 if i == j else 0)] += M[i, j]
    return d


def ptsmodel(train, g):
    """Простая «старая» модель: % очков с сглаживанием + log5 + домашний лёд из обучения."""
    pts = {t: 0 for t in TEAMS}; gp = {t: 0 for t in TEAMS}; hw = 0
    for x in train:
        win = x["h"] if x["gh"] > x["ga"] else x["a"]; los = x["a"] if win == x["h"] else x["h"]
        pts[win] += 2; pts[los] += 1 if x["t"] in ("O", "S") else 0; gp[win] += 1; gp[los] += 1
        hw += win == x["h"]
    s = {t: (pts[t] + 20) / (2 * (gp[t] + 20)) for t in TEAMS}
    sh, sa = s[g["h"]], s[g["a"]]
    p = sh * (1 - sa) / (sh * (1 - sa) + sa * (1 - sh))
    home = math.log((hw + 50) / (len(train) - hw + 50))
    return 1 / (1 + math.exp(-(math.log(p / (1 - p)) + home)))
