import json, datetime as dt
from exp2 import *
# 1) большой walk-forward по сезону 2025/26 (без априорных данных)
big = run(2025, dt.date(2025, 11, 1), dt.date(2026, 4, 16), hl=30, alpha=0.06)
for x in big: x["src"]="2025/26"
print("BIG n", len(big))
for k in ("p", "pts", "base"): print(k, {a: round(b, 4) for a, b in met(big, k).items()})
# вес ансамбля по большому сезону
for w in (0, .25, .5, .75, 1):
    add_ens(big, w); print("ens w", w, {a: round(b, 4) for a, b in met(big, "ens").items()})
# 2) текущий сезон с априорными данными, выбранные параметры
P = dict(hl=30, alpha=0.06, c=0.15, hl_prev=60)
val = run(2026, dt.date(2026, 10, 1), dt.date(2026, 11, 30), **P)
for w in (0, .25, .5, .75, 1):
    add_ens(val, w); print("VAL ens w", w, {a: round(b, 4) for a, b in met(val, "ens").items()})
json.dump(dict(big=big, val=val), open("exp2_rows.json", "w"), default=str)
