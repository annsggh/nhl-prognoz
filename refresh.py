"""Утреннее обновление: проставляет в v3.json итоговые счета из games.json, ничего не пересчитывая.
Прогнозы и журнал snapshots.json не меняются."""
import json
G = json.load(open("games.json")); V = json.load(open("v3.json"))
before = len(V.get("results", {}))
V["results"] = {gid: dict(sa=g[2], sh=g[4], t=g[5]) for gid, g in G.items()}
json.dump(V, open("v3.json", "w"), ensure_ascii=False, separators=(",", ":"))
S = json.load(open("snapshots.json")); last = {}
for s in S: last[s["gameId"]] = s
done = [(s, V["results"][g]) for g, s in last.items() if g in V["results"]]
ok = lambda lst: sum((s["ph"] >= .5) == (r["sh"] > r["sa"]) for s, r in lst)
hi = [x for x in done if x[0].get("tier") == "high"]
print(f"results {before} -> {len(V['results'])}; ЖУРНАЛ: угадано {ok(done)} из {len(done)}; 🎯 {ok(hi)} из {len(hi)}")
for s, r in sorted(done, key=lambda x: x[0]["gameId"])[-15:]:
    fav = s["h"] if s["ph"] >= .5 else s["a"]
    print(s["date"], s["a"], r["sa"], ":", r["sh"], s["h"], {"R": "", "O": "ОТ", "S": "Б"}[r["t"]], "| прогноз", fav, f'{max(s["ph"], 1 - s["ph"]):.0%}', s.get("tier"), "✓" if (s["ph"] >= .5) == (r["sh"] > r["sa"]) else "✗")
