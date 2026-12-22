"""Однократный тест на нетронутом периоде 1–21 декабря с параметрами, выбранными на ноябре."""
import json, numpy as np
from backtest import run, metrics, metrics60, TEST, VAL

P = json.load(open("params.json"))
out = {}
for name, rest in (("v3", False), ("v3+отдых", True)):
    r = run(TEST, P["half_life"], P["alpha"], P["draw_k"], use_rest=rest)
    out[name] = r
r = out["v3"]
n = len(r)
print("test games:", n, r[0]["date"], "…", r[-1]["date"])
rep = {"n": n, "period": [r[0]["date"], r[-1]["date"]], "params": P, "models": {}}
for label, rows, key in (("База (частота побед хозяев)", r, "p_base"), ("Старая (очки + log5)", r, "p_old"),
                         ("Новая v3", r, "p_new"), ("v3 + отдых/back-to-back", out["v3+отдых"], "p_new")):
    a, b, l = metrics(rows, key)
    rep["models"][label] = dict(acc=a, brier=b, logloss=l)
    print(f"{label:32s} acc {a:.3f}  brier {b:.4f}  logloss {l:.4f}")
b60n, l60n = metrics60(r, "p60"); b60b, l60b = metrics60(r, "p60_base")
rep["m60"] = {"Новая v3": [b60n, l60n], "База": [b60b, l60b]}
print(f"60 минут: v3 brier {b60n:.4f} logloss {l60n:.4f} | база brier {b60b:.4f} logloss {l60b:.4f}")
mae = float(np.mean([abs(x["etot"] - x["tot"]) for x in r])); mae_b = float(np.mean([abs(6.1 - x["tot"]) for x in r]))
exact = float(np.mean([tuple(int(v) for v in x["mode"]) == ((min(x["score"]),) * 2 if x["y60"] == 1 else tuple(x["score"])) for x in r]))
rep.update(mae_total=mae, mae_total_base=mae_b, exact_score=exact)
print(f"MAE тотала: v3 {mae:.3f} | константа 6.1 {mae_b:.3f}; точный счёт основного времени (самый вероятный): {exact:.3f}")
# калибровка (вероятность фаворита)
cal = []
for lo, hi in ((.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, 1.01)):
    g = [x for x in r if lo <= max(x["p_new"], 1 - x["p_new"]) < hi]
    if g:
        exp = np.mean([max(x["p_new"], 1 - x["p_new"]) for x in g]); act = np.mean([(x["p_new"] >= .5) == (x["yh"] == 1) for x in g])
        cal.append([lo, hi, len(g), float(exp), float(act)]); print(f"  {lo:.2f}-{hi:.2f}: n={len(g):3d} обещано {exp:.3f} факт {act:.3f}")
rep["calibration"] = cal
# бутстрап-интервал для разницы log loss v3 − старая
rng = np.random.default_rng(0); y = np.array([x["yh"] for x in r])
def ll(p): return -(y * np.log(p) + (1 - y) * np.log(1 - p))
d = ll(np.array([x["p_new"] for x in r])) - ll(np.array([x["p_old"] for x in r]))
bs = [d[rng.integers(0, n, n)].mean() for _ in range(2000)]
rep["ll_diff_v3_minus_old"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
print("log loss v3 − старая: %.4f, 95%% интервал [%.4f, %.4f]" % tuple(rep["ll_diff_v3_minus_old"]))
json.dump(rep, open("test_report.json", "w"), ensure_ascii=False, indent=1)
json.dump([{k: (list(map(float, v)) if isinstance(v, tuple) else v) for k, v in x.items() if k not in ("mode", "score")} for x in r], open("test_rows.json", "w"), ensure_ascii=False, default=float)
