"""Периоды и спецбригады: добавляют ли что-то к v3.3? Остаточная логит-регрессия с offset = logit(p_v3.3).
Подбор β — 15 окт–30 ноя, проверка — 1–21 дек (не видела подбор)."""
import json, math, datetime as dt, collections, numpy as np, io, contextlib
import exp6
G = json.load(open("games.json")); per = {}
for line in open("gk/per.txt"):
    n, p, pp = line.strip().split("|"); gid = "202602" + n.zfill(4)[-4:]
    if gid not in G: continue
    d, a, ga, h, gh, t = G[gid]; P = [tuple(map(int, x.split("-"))) for x in p.split(",")]
    exp = (min(ga, gh),) * 2 if t == "S" else (ga, gh)
    if (sum(x[0] for x in P), sum(x[1] for x in P)) == exp:
        per[gid] = (P, tuple(map(int, pp.split("-"))))
rows = exp6.run(dt.date(2026, 10, 1), dt.date(2026, 12, 21), w=0.5, hl_s=30)
P33 = {r["id"]: r for r in rows}
hist = collections.defaultdict(list)   # team -> [(p1d,p2d,p3d, ppf, ppa)]
X = []
for gid in sorted(G, key=lambda k: (G[k][0], k)):
    d, a, ga, h, gh, t = G[gid]
    if gid in P33:
        f = {}
        for tm in (a, h):
            H = hist[tm][-20:]
            f[tm] = [np.mean([x[i] for x in H]) for i in range(5)] if len(H) >= 8 else None
        if f[a] and f[h]:
            r = P33[gid]
            X.append(dict(id=gid, d=d, y=r["yh"], p=r["ens"],
                          p3=f[h][2] - f[a][2], p1=f[h][0] - f[a][0],
                          st=(f[h][3] - f[h][4]) - (f[a][3] - f[a][4]),      # спецбригады: голы в большинстве минус пропущенные в меньшинстве
                          ppx=(f[h][3] + f[a][4]) - (f[a][3] + f[h][4])))    # большинство хозяев против меньшинства гостей и наоборот
    if gid in per:
        Pp, (ppa_, pph_) = per[gid]
        hist[a].append((Pp[0][0] - Pp[0][1], Pp[1][0] - Pp[1][1], Pp[2][0] - Pp[2][1], ppa_, pph_))
        hist[h].append((Pp[0][1] - Pp[0][0], Pp[1][1] - Pp[1][0], Pp[2][1] - Pp[2][0], pph_, ppa_))
print("матчей с признаками:", len(X))
lg = lambda p: math.log(p / (1 - p))
def fit(rows, keys, l2=1.0):
    Z = np.array([[r[k] for k in keys] for r in rows]); o = np.array([lg(r["p"]) for r in rows]); y = np.array([r["y"] for r in rows])
    b = np.zeros(len(keys))
    for _ in range(50):
        p = 1 / (1 + np.exp(-(o + Z @ b))); g = Z.T @ (p - y) + l2 * b; H = (Z.T * (p * (1 - p))) @ Z + l2 * np.eye(len(keys))
        b -= np.linalg.solve(H, g)
    return b
def ll(rows, keys, b):
    out = []
    for r in rows:
        p = 1 / (1 + math.exp(-(lg(r["p"]) + sum(bi * r[k] for bi, k in zip(b, keys)))))
        out.append(-(r["y"] * math.log(p) + (1 - r["y"]) * math.log(1 - p)))
    return np.array(out)
tr = [r for r in X if "2026-10-15" <= r["d"] <= "2026-11-30"]; te = [r for r in X if r["d"] >= "2026-12-01"]
base = ll(te, [], [])
print(f"обучение {len(tr)}, проверка {len(te)}; база v3.3 на проверке: log loss {base.mean():.4f}")
for keys in (["p3"], ["p1"], ["st"], ["ppx"], ["p3", "st"]):
    b = fit(tr, keys); d = ll(te, keys, b) - base
    bs = [np.mean(np.random.default_rng(i).choice(d, len(d))) for i in range(2000)]
    acc = np.mean([((1 / (1 + math.exp(-(lg(r['p']) + sum(bi * r[k] for bi, k in zip(b, keys)))))) >= .5) == r["y"] for r in te])
    print(f"  {'+'.join(keys):8s} β={np.round(b, 3)}  Δlog loss {d.mean():+.4f}  CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  угадано {acc:.1%} (база {np.mean([(r['p'] >= .5) == r['y'] for r in te]):.1%})")
