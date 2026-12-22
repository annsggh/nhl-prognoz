import json, datetime as dt
from exp2 import *
R = json.load(open("exp2_rows.json")); big, val = R["big"], R["val"]
P = dict(hl=30, alpha=0.06, c=0.15, hl_prev=60); W = 0.75
test = run(2026, dt.date(2026, 12, 1), dt.date(2026, 12, 21), **P)
old = run(2026, dt.date(2026, 12, 1), dt.date(2026, 12, 21), hl=30, alpha=0.06)  # v3.0 без прошлого сезона
for rows in (big, val, test, old): add_ens(rows, W)
print("TEST v3.0      ", {a: round(b, 4) for a, b in met(old, "p").items()}, "ll60", round(ll60(old), 4))
print("TEST v3.1 model", {a: round(b, 4) for a, b in met(test, "p").items()}, "ll60", round(ll60(test), 4))
print("TEST v3.1 ens  ", {a: round(b, 4) for a, b in met(test, "ens").items()})
print("TEST points+prior", {a: round(b, 4) for a, b in met(test, "pts").items()})
print("TEST base", {a: round(b, 4) for a, b in met(test, "base").items()})
def show(name, rows):
    print("\n", name, len(rows))
    for x in conf_table(rows, "ens"):
        if x["n"]: print("  >=%.2f n=%4d share=%.0f%% acc=%.1f%% CI[%.1f–%.1f] avgp=%.1f%%" % (x["th"], x["n"], 100*x["share"], 100*x["acc"], 100*x["lo"], 100*x["hi"], 100*x["avg_p"]))
show("BIG 2025/26 (Nov-Apr)", big); show("VAL Oct-Nov 2026", val); show("TEST Dec 2026", test)
allr = big + val + test; show("ALL", allr)
json.dump(dict(test=test, W=W, P=P, conf=dict(big=conf_table(big,"ens"), val=conf_table(val,"ens"), test=conf_table(test,"ens"), all=conf_table(allr,"ens")),
               metrics=dict(test_v30=met(old,"p"), test_v31=met(test,"p"), test_ens=met(test,"ens"), test_pts=met(test,"pts"), test_base=met(test,"base"),
                            big_p=met(big,"p"), big_ens=met(big,"ens"), big_pts=met(big,"pts"), big_base=met(big,"base"))),
          open("exp2_report.json", "w"), default=str, indent=1)
