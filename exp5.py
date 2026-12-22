"""b2b-поправка: подбор на сезоне 2025/26, проверка на 2026/27 (окт–дек), которого подбор не видел."""
import json, math, numpy as np
exec(open("exp4.py").read().split('print("матчей с прогнозом:"')[0])
from exp2 import conf_table, met
lg = lambda p: math.log(p / (1 - p)); sg = lambda x: 1 / (1 + math.exp(-x))
rows = []
for g, f, y, p in feat:
    rows.append(dict(id=g["id"], s=g["season"], yh=int(y), p0=p, ab=f["a"]["b2b"], hb=f["h"]["b2b"]))
def apply(r, da, dh): return sg(lg(r["p0"]) + da * (r["ab"] and not r["hb"]) - dh * (r["hb"] and not r["ab"]))
tr = [r for r in rows if r["s"] == 2025]; te = [r for r in rows if r["s"] == 2026]
best = None
for da in np.arange(0, 0.61, 0.05):
    for dh in np.arange(0, 0.41, 0.05):
        ll = np.mean([-(r["yh"] * math.log(apply(r, da, dh)) + (1 - r["yh"]) * math.log(1 - apply(r, da, dh))) for r in tr])
        if best is None or ll < best[0]: best = (ll, round(da, 2), round(dh, 2))
print("подбор на 2025/26:", best)
_, da, dh = best
for r in te: r["p1"] = apply(r, da, dh); r["ens"] = r["p1"]
for key in ("p0", "p1"):
    print("ПРОВЕРКА 2026/27", key, {a: round(b, 4) for a, b in met(te, key).items()})
y = np.array([r["yh"] for r in te])
d = np.array([-(r["yh"]*math.log(r["p1"])+(1-r["yh"])*math.log(1-r["p1"])) + (r["yh"]*math.log(r["p0"])+(1-r["yh"])*math.log(1-r["p0"])) for r in te])
bs = [np.mean(np.random.default_rng(i).choice(d, len(d))) for i in range(2000)]
print("log loss разница (с b2b − без)", round(d.mean(), 4), "CI", np.percentile(bs, [2.5, 97.5]).round(4))
for key in ("p0", "p1"):
    print(key, [(x["th"], x["n"], round(x["acc"], 3)) for x in conf_table(te, key) if x["th"] in (0.6, 0.65, 0.68) and x["n"]])
sel = [r for r in te if r["ab"] and not r["hb"]]
print("матчи «гости b2b»:", len(sel), "угадано без", np.mean([(r["p0"] >= .5) == r["yh"] for r in sel]).round(3), "с", np.mean([(r["p1"] >= .5) == r["yh"] for r in sel]).round(3))
json.dump(dict(da=da, dh=dh), open("b2b.json", "w"))
