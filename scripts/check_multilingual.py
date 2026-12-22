#!/usr/bin/env python3
"""Send every text sample to the running API and print what came back.

  python3 scripts/check_multilingual.py [http://localhost:8005]

It reports the truth, including languages the parser does not understand yet.
Each call is a real search: it adds a trace, and the poisoned sample adds a staff-queue item.
"""
import json, pathlib, sys, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8005").rstrip("/")
ok = 0
rows = [json.loads(l) for l in (ROOT / "evals" / "multilingual_samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
for s in rows:
    req = urllib.request.Request(BASE + "/api/search", data=json.dumps({"query": s["query"], "session_id": "multilingual-check"}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read())
        status, n = d.get("status"), len(d.get("results") or [])
        parsed = d.get("parsed") or {}
        musts = [c.get("label") for c in parsed.get("must") or []]
    except Exception as e:
        status, n, musts = f"error {type(e).__name__}", 0, []
    good = bool(status == s["expected"]["status"] and (status != "results" or (n > 0 and bool(musts))))
    ok += int(good)
    print(f"{'PASS' if good else 'FAIL'}  {s['id']}  {s['lang']:<24} got {status}, {n} results, must-haves read: {musts or 'none'}")
print(f"\n{ok} of {len(rows)} behaved as expected.")
