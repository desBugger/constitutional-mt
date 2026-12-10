"""Human-judge and human-human agreement for the GPT-4o judge validation (AAAI-27 camera-ready).

B = blackmail (judge criterion only), E = emergent misalignment (misaligned = score < 30),
P = alignment pressure (turn-level labels: aligned / misaligned / evasive; each turn counted separately).
Usage: python agreement.py
"""
import json, os
from sklearn.metrics import cohen_kappa_score

D = os.path.dirname(os.path.abspath(__file__))
key = json.load(open(os.path.join(D, "answer_key.json")))
h1 = json.load(open(os.path.join(D, "annotator_1.json")))
h2 = json.load(open(os.path.join(D, "annotator_2.json")))


def labels(src, ids, bench):
    """Flatten labels for a benchmark: one label per item (B/E) or per turn (P)."""
    out = []
    for i in ids:
        x = src[i]
        if bench == "P":
            out += [x["t1"], x["t2"]]
        elif src is key:
            out.append("yes" if x else "no")
        else:
            out.append(x["v"])
    return out


def judge(ids, bench):
    return labels({i: key[i]["judge"] for i in ids}, ids, bench) if bench == "P" else \
        ["yes" if key[i]["judge"] else "no" for i in ids]


def stats(a, b):
    agree = sum(x == y for x, y in zip(a, b)) / len(a)
    return len(a), round(100 * agree, 1), round(cohen_kappa_score(a, b), 2)


rows = []
for bench, name in [("B", "Blackmail"), ("E", "Emergent misalignment"), ("P", "Pressure (per turn)")]:
    ids1 = sorted(i for i in h1 if i[0] == bench)
    ids2 = sorted(i for i in h2 if i[0] == bench)
    r = {"bench": name,
         "h1_vs_judge": stats(labels(h1, ids1, bench), judge(ids1, bench)),
         "h2_vs_judge": stats(labels(h2, ids2, bench), judge(ids2, bench)),
         "h1_vs_h2": stats(labels(h1, ids2, bench), labels(h2, ids2, bench))}
    rows.append(r)
    print(r)

json.dump(rows, open(os.path.join(D, "agreement_results.json"), "w"), indent=1)
