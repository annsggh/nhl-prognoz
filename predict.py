"""Прогноз v3 на предстоящие матчи + контекст для карточек + append-only журнал снимков.
Вход: games.json (завершённые матчи), upcoming.json, data.json (рынок, вратари, травмы — только справка).
Выход: v3.json (для страницы), snapshots.json (дописывается, старые записи не меняются)."""
import json, math, datetime as dt, sys, os
import numpy as np
from model import load, fit, lambdas, outcome, total_dist, TEAMS
import exp2
P31 = json.load(open("params31.json"))

MODEL_VERSION = "v3.3"
P = json.load(open("params.json"))
NOW = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
games = load()
up = json.load(open("upcoming.json"))
mkt = json.load(open("data.json")) if os.path.exists("data.json") else {}
mk_games = {(g["a"], g["h"]): g for g in mkt.get("games", [])}

asof = dt.date.fromisoformat(up["date"])
train = [g for g in games if g["date"] < asof]
# v3.1: модель учится на текущем сезоне + прошлый сезон с малым весом (априорное знание)
prevg = [g for g in exp2.G if g["season"] == 2025]
for _g in train: _g["season"] = 2026
train31 = train + prevg
m = (exp2.fit(train31, exp2.weights(train31, asof, P31["hl"], P31["c"], P31["hl_prev"]), P31["alpha"]), False)
_pp, _pg, _ = exp2.pts_pct(prevg)
PRIOR = {t: 0.5 + P31["shrink"] * (_pp[t] / (2 * _pg[t]) - 0.5) for t in TEAMS}
REP = json.load(open("exp2_report.json"))
# v3.3: рейтинг по броскам (броски из shots.json: {id: [броски гостей, броски хозяев]})
from sklearn.linear_model import PoissonRegressor
SHOTS = json.load(open("shots.json")) if os.path.exists("shots.json") else {}
def fit_shots(cur, d, hl):
    rows = [g for g in cur if g["id"] in SHOTS]
    n = len(rows); X = np.zeros((2 * n, 1 + 2 * len(TEAMS))); y = np.zeros(2 * n); w = np.zeros(2 * n)
    for i, g in enumerate(rows):
        sa_, sh = SHOTS[g["id"]]; wt = 0.5 ** ((d - g["date"]).days / hl)
        for j, (atk, dfn, s_, home) in enumerate(((g["h"], g["a"], sh, 1), (g["a"], g["h"], sa_, 0))):
            r = 2 * i + j; X[r, 0] = home; X[r, 1 + exp2.TI[atk]] = 1; X[r, 1 + len(TEAMS) + exp2.TI[dfn]] = -1; y[r] = s_; w[r] = wt
    conv = sum(g["rh"] + g["ra"] for g in rows) / sum(sum(SHOTS[g["id"]]) for g in rows)
    return PoissonRegressor(alpha=0.03, max_iter=1000).fit(X, y, sample_weight=w), conv, n
WS = P31.get("w_shots", 0)
ms, CONV, NSH = fit_shots(train, asof, P31.get("hl_shots", 30)) if WS else (None, None, 0)
if NSH < 60: ms = None
mr = fit(train, asof, P["half_life"], P["alpha"], use_rest=True)
ties = [g for g in train if g["t"] in ("O", "S")]
q = (sum(g["gh"] > g["ga"] for g in ties) + 10) / (len(ties) + 20)


def rec(lst, team):
    w = sum(1 for g in lst if (g["h"] == team) == (g["gh"] > g["ga"]))
    otl = sum(1 for g in lst if (g["h"] == team) != (g["gh"] > g["ga"]) and g["t"] in ("O", "S"))
    gf = sum(g["gh"] if g["h"] == team else g["ga"] for g in lst); ga = sum(g["ga"] if g["h"] == team else g["gh"] for g in lst)
    return dict(n=len(lst), w=w, l=len(lst) - w - otl, otl=otl, gf=gf, ga=ga)


def context(team, opp, side):
    tg = [g for g in train if team in (g["h"], g["a"])]
    venue = [g for g in tg if g[side] == team]
    last = sorted(tg, key=lambda g: g["date"])
    prev = last[-1]["date"] if last else None
    rest = (asof - prev).days if prev else None
    in4 = sum(1 for g in tg if (asof - g["date"]).days <= 3) + 1
    h2h = [dict(d=str(g["date"]), a=g["a"], h=g["h"], s=f'{g["ga"]}:{g["gh"]}', t=g["t"]) for g in last if opp in (g["h"], g["a"])]
    streak = ""
    for g in reversed(last):
        r = "В" if (g["h"] == team) == (g["gh"] > g["ga"]) else "П"
        if not streak or streak[-1] == r: streak += r
        else: break
    return dict(season=rec(tg, team), venue=rec(venue, team), l5=rec(last[-5:], team), l10=rec(last[-10:], team),
                l20=rec(last[-20:], team), rest=rest, b2b=rest == 1, in4=in4, h2h=h2h[-5:],
                streak=(streak[0] + str(len(streak))) if streak else "")


def final_scores(M):
    """Финальный счёт: ничья в 60 минут → победитель ОТ/буллитов получает +1 (хозяева с вероятностью q)."""
    d = {}
    n = M.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j:
                d[(i + 1, j)] = d.get((i + 1, j), 0) + M[i, j] * q
                d[(i, j + 1)] = d.get((i, j + 1), 0) + M[i, j] * (1 - q)
            else:
                d[(i, j)] = d.get((i, j), 0) + M[i, j]
    top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
    return [dict(h=k[0], a=k[1], p=float(v)) for k, v in top]


def pros_cons(g, ch, ca, p):
    H, A = g["h"], g["a"]; fav, dog = (H, A) if p >= .5 else (A, H)
    cf, cd = (ch, ca) if fav == H else (ca, ch)
    pro, con = [], []
    vf = cf["venue"]; vd = cd["venue"]
    if vf["n"] >= 6 and (vf["w"] / vf["n"]) >= .55: pro.append(f"{fav} {'дома' if fav == H else 'на выезде'} {vf['w']}-{vf['l']}-{vf['otl']}")
    if vd["n"] >= 6 and (vd["w"] / vd["n"]) >= .55: con.append(f"{dog} {'дома' if dog == H else 'на выезде'} {vd['w']}-{vd['l']}-{vd['otl']}")
    for t, c, lst in ((fav, cf, pro), (dog, cd, con)):
        if c["l10"]["n"] == 10 and c["l10"]["w"] >= 7: lst.append(f"{t}: побед в последних 10 — {c['l10']['w']}")
        if c["l10"]["n"] == 10 and (c["l10"]["gf"] - c["l10"]["ga"]) >= 8: lst.append(f"{t}: разница шайб +{c['l10']['gf'] - c['l10']['ga']} за 10 игр")
    for t, c, lst in ((fav, cf, con), (dog, cd, pro)):
        if c["b2b"]: lst.append(f"{t} играет второй день подряд")
        elif c["in4"] >= 3: lst.append(f"{t}: третий матч за 4 дня")
        if c["l10"]["n"] == 10 and c["l10"]["w"] <= 3: lst.append(f"{t}: побед в последних 10 — всего {c['l10']['w']}")
    return pro[:4], con[:4]


out = []
snaps = json.load(open("snapshots.json")) if os.path.exists("snapshots.json") else []
for u in up["games"]:
    g = dict(id=u["id"], date=asof, a=u["a"], h=u["h"])
    ch = context(u["h"], u["a"], "h"); ca = context(u["a"], u["h"], "a")
    g["rest_h"] = ch["rest"] or 9; g["rest_a"] = ca["rest"] or 9
    lh, la = lambdas(m, g)
    if ms is not None:
        sh_, sa_ = exp2.lam(ms, g)
        lh = lh ** (1 - WS) * (sh_ * CONV) ** WS; la = la ** (1 - WS) * (sa_ * CONV) ** WS
    o = outcome(lh, la, P["draw_k"], q)
    td = total_dist(o["M"])
    lhr, lar = lambdas(mr, g)
    pr = outcome(lhr, lar, P["draw_k"], q)["ph"]
    p_old = exp2.ptsmodel(train, g, PRIOR)
    ens = P31["w"] * o["ph"] + (1 - P31["w"]) * p_old
    # v3.2: усталость — гости играют второй день подряд, а хозяева отдыхали (подобрано на 2025/26, проверено на 2026/27)
    b2b_adj = P31.get("b2b_away", 0) if (ca["b2b"] and not ch["b2b"]) else 0.0
    if b2b_adj:
        ens = 1 / (1 + math.exp(-(math.log(ens / (1 - ens)) + b2b_adj)))
    conf = max(ens, 1 - ens)
    tier = "high" if conf >= P31["th_high"] else ("mid" if conf >= P31["th_mid"] else "low")
    mk = mk_games.get((u["a"], u["h"]), {})
    pro, con = pros_cons(g, ch, ca, o["ph"])
    row = dict(id=u["id"], a=u["a"], h=u["h"], start=u["start"],
               v3=dict(ph=round(ens, 4), ph_pois=round(o["ph"], 4), tier=tier, b2b=bool(b2b_adj), p60=[round(x, 4) for x in o["p60"]], lh=round(lh, 3), la=round(la, 3),
                       etot=round(float((np.arange(len(td)) * td).sum()), 2),
                       over={str(l): round(float(td[int(l) + 1:].sum()), 4) for l in (4.5, 5.5, 6.5, 7.5)},
                       scores=final_scores(o["M"])),
               shadow_rest=round(pr, 4), old_pts=round(p_old, 4),
               ctx=dict(h=ch, a=ca), pro=pro, con=con,
               market=dict(mk=mk.get("mk"), oa=mk.get("oa"), oh=mk.get("oh"), books=len(mk.get("odds", {})), tot=mk.get("tot")),
               lineup=dict(ga=mk.get("ga"), gh=mk.get("gh")),
               old_model_ph=mk.get("pm"))
    out.append(row)
    if not any(s["gameId"] == u["id"] and s["model"] == MODEL_VERSION for s in snaps):
        snaps.append(dict(gameId=u["id"], date=up["date"], a=u["a"], h=u["h"], model=MODEL_VERSION,
                          asOfUtc=NOW.isoformat().replace("+00:00", "Z"), trainGames=len(train), trainThrough=str(max(x["date"] for x in train)),
                          fs=[row["v3"]["scores"][0]["a"], row["v3"]["scores"][0]["h"]], ph=row["v3"]["ph"], ph_pois=row["v3"]["ph_pois"], tier=row["v3"]["tier"], p60=row["v3"]["p60"], lh=row["v3"]["lh"], la=row["v3"]["la"],
                          over55=row["v3"]["over"]["5.5"], over65=row["v3"]["over"]["6.5"],
                          shadow_rest_ph=row["shadow_rest"], old_pts_ph=row["old_pts"], old_model_ph=row["old_model_ph"],
                          market_ph=row["market"]["mk"], oa=row["market"]["oa"], oh=row["market"]["oh"], goalies=dict(a=(row["lineup"]["ga"] or {}).get("st"), h=(row["lineup"]["gh"] or {}).get("st"))))

# справочный лог рынка на момент первого прогноза (не участвует в расчёте): лучшие коэффициенты и вероятность рынка
OL = json.load(open("odds_log.json")) if os.path.exists("odds_log.json") else {}
for r in out:
    mk_ = r["market"]
    if r["id"] not in OL and mk_.get("oa") and mk_.get("oh"):
        OL[r["id"]] = dict(oa=mk_["oa"], oh=mk_["oh"], mk=mk_.get("mk"), at=NOW.isoformat().replace("+00:00", "Z"))
json.dump(OL, open("odds_log.json", "w"), separators=(",", ":"))
res = {g["id"]: dict(sa=g["ga"], sh=g["gh"], t=g["t"]) for g in games}
v3 = dict(model=MODEL_VERSION, asOfUtc=NOW.isoformat().replace("+00:00", "Z"), date=up["date"],
          trainGames=len(train), trainThrough=str(max(x["date"] for x in train)), params=dict(P, **P31), q_home_ot=round(q, 3),
          ratings=dict(mu=float(m[0].intercept_), home=float(m[0].coef_[0]),
                       att={t: round(float(m[0].coef_[1 + i]), 4) for i, t in enumerate(TEAMS)},
                       dfn={t: round(float(m[0].coef_[1 + len(TEAMS) + i]), 4) for i, t in enumerate(TEAMS)}),
          ctx_all={t: context(t, "", "h") for t in TEAMS}, ctx_away={t: context(t, "", "a")["venue"] for t in TEAMS},
          games=out, results=res, backtest=json.load(open("test_report.json")),
          v31=dict(conf=REP["conf"], metrics=REP["metrics"], th_high=P31["th_high"], th_mid=P31["th_mid"]))
json.dump(v3, open("v3.json", "w"), ensure_ascii=False, separators=(",", ":"))
json.dump(snaps, open("snapshots.json", "w"), ensure_ascii=False, indent=0)
print("ok", len(out), "games; snapshots", len(snaps))
for r in out:
    p = r["v3"]["ph"]; fav = r["h"] if p >= .5 else r["a"]
    print(f'{r["a"]} @ {r["h"]} | старт {r["start"]} | фаворит {fav} {max(p, 1-p):.1%} | уровень {r["v3"]["tier"]} | рынок за хозяев {r["market"]["mk"]}')
# живой журнал: последняя версия прогноза на каждый матч, у которого уже есть итог
last = {}
for s_ in snaps: last[s_["gameId"]] = s_
done = [(s_, res[s_["gameId"]]) for s_ in last.values() if s_["gameId"] in res]
def hits(lst): return sum((s_["ph"] >= .5) == (r_["sh"] > r_["sa"]) for s_, r_ in lst)
hi = [x for x in done if x[0].get("tier") == "high"]; md = [x for x in done if x[0].get("tier") == "mid"]
print(f"ЖУРНАЛ: всего с итогом {len(done)}, угадано {hits(done)}; уверенные 🎯 {hits(hi)} из {len(hi)}; хорошие ● {hits(md)} из {len(md)}")
