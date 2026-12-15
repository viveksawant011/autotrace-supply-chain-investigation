"""Re-score the SAVED per-question results (no re-run) with two checks added after D25 (D26).

1. Citation hit only counts if the system answered (an abstention shows no facts to the user).
2. Intent accuracy on the real evaluation questions (category -> expected intent).
Run from the repository root:  python evaluation/recheck_saved.py
"""
import collections
import csv

EXPECTED = {"lexical": "exact", "semantic": "semantic", "temporal": "temporal", "relational": "relational",
            "multi_hop": "multi_hop", "contradiction": "contradiction"}

for name in ["frozen", "posthoc"]:
    rows = list(csv.DictReader(open(f"report/evidence/eval_per_question_{name}.csv", encoding="utf-8")))
    print(f"\n{name.upper()} results, 54 answerable questions: cite hit as reported -> corrected")
    for config in ["full", "no_router", "no_decomposition", "no_verifier"]:
        ans = [r for r in rows if r["config"] == config and r["category"] != "unanswerable"]
        old = sum(r["cite_hit"] == "True" for r in ans)
        new = sum(r["cite_hit"] == "True" and r["abstain"] == "False" for r in ans)
        print(f"   {config:<18}{old / len(ans):.3f} -> {new / len(ans):.3f}   ({old} -> {new} questions)")
    full = [r for r in rows if r["config"] == "full" and r["category"] in EXPECTED]
    hits = sum(EXPECTED[r["category"]] == r["intent"] for r in full)
    print(f"   intent accuracy on evaluation questions: {hits}/{len(full)} = {hits / len(full):.3f}")
    for cat in sorted(set(EXPECTED)):
        print(f"      {cat:<14} -> {dict(collections.Counter(r['intent'] for r in full if r['category'] == cat))}")