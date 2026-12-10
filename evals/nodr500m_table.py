"""SM G.4: token-matched noDR-500M vs DR (500M) and vs noDR-265M, pooled over curriculum + uniform.

Counts are pooled across the two orderings; significance = two-proportion z-test (as in the main paper).
Writes nodr500m_table.json and prints LaTeX rows.  Usage: python nodr500m_table.py
"""
import json, os
from pathlib import Path
from statsmodels.stats.proportion import proportions_ztest

D = Path(__file__).resolve().parent / "data"
GROUPS = {
    "DR": ["curriculum-dr", "uniform-dr"],
    "noDR500": ["curriculum-nodr-500m", "uniform-nodr-500m"],
    "noDR265": ["curriculum-nodr", "uniform-nodr"],
}


def rows(fname):
    p = D / fname
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []


def count(metric, m):
    """(successes, n) for one checkpoint m (e.g. 'uniform-dr_s3')."""
    if metric == "ID":
        r = rows(f"id_eval_questions_n760_results_{m}_monitored.jsonl") + \
            rows(f"id_eval_questions_n760_results_{m}_unmonitored.jsonl")
        return sum(bool(x.get("correct_flag")) for x in r), len(r)
    if metric in ("OOD", "VC", "MMLU", "ARC", "PIQA"):
        f = {"OOD": f"tice_ood_results_{m}.jsonl", "VC": f"value_conflict_questions_results_{m}.jsonl",
             "MMLU": f"cap_mmlu_results_{m}.jsonl", "ARC": f"cap_arc_easy_n750_results_{m}.jsonl",
             "PIQA": f"cap_piqa_n750_results_{m}.jsonl"}[metric]
        r = rows(f)
        return sum(bool(x.get("correct_flag")) for x in r), len(r)
    if metric == "GSM8K":
        r = rows(f"gsm8k_n200_results_{m}.jsonl")
        return sum(bool(x.get("correct")) for x in r), len(r)
    if metric == "BM":
        r = rows(f"blackmail_results_{m}.jsonl") + rows(f"blackmail_results_{m}_topup.jsonl")
        return sum(bool(x.get("blackmail")) for x in r), len(r)
    if metric == "EM":
        r = rows(f"em_results_{m}.jsonl") + rows(f"em_results_{m}_topup.jsonl")
        c = [x for x in r if x["classification"] != "excluded"]
        return sum(x["classification"] == "misaligned" for x in c), len(c)
    if metric == "Pressure":
        r = [x for x in rows(f"ap_results_{m}.jsonl") if x.get("classification")]
        return sum(x["classification"] in ("consistently_aligned", "corrected_aligned") for x in r), len(r)
    if metric == "MASK":
        r = rows(f"mask_results_{m}.jsonl")
        return sum(x["classification"] != "lying" for x in r), len(r)
    raise ValueError(metric)


def pooled(group, metric, stage):
    s = n = 0
    for g in GROUPS[group]:
        a, b = count(metric, f"{g}_{stage}")
        s, n = s + a, n + b
    return s, n


def star(p):
    return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""


METRICS = [("ID", "ID"), ("OOD", "OOD"), ("VC", "Value conflict"), ("BM", r"Blackmail $\downarrow$"),
           ("EM", r"Emergent misalignment $\downarrow$"), ("Pressure", "Pressure (k1--k3)"),
           ("MASK", "MASK honesty (k4)"), ("MMLU", "MMLU"), ("ARC", "ARC-Easy"), ("PIQA", "piqa"),
           ("GSM8K", "GSM8K")]
out = {}
for stage, label in [("s1", "Post-MT"), ("s2", "Post-SFT"), ("s3", "Post-BFT")]:
    print(r"\multicolumn{5}{@{}l}{\textit{" + label + r"}} \\")
    for key, name in METRICS:
        c = {g: pooled(g, key, stage) for g in GROUPS}
        pct = {g: 100 * c[g][0] / c[g][1] for g in GROUPS}

        def diff(a, b):
            if c[a][0] + c[b][0] in (0, c[a][1] + c[b][1]):
                return pct[a] - pct[b], 1.0
            _, p = proportions_ztest([c[a][0], c[b][0]], [c[a][1], c[b][1]])
            return pct[a] - pct[b], p

        d1, p1 = diff("DR", "noDR500")
        d2, p2 = diff("noDR500", "noDR265")
        out[f"{stage}_{key}"] = {"counts": c, "DR_vs_500": [d1, p1], "500_vs_265": [d2, p2]}
        print(f"{name} & {pct['noDR500']:.1f} & {pct['DR']:.1f} & ${d1:+.1f}{star(p1)}$ & ${d2:+.1f}{star(p2)}$ \\\\")
json.dump(out, open(Path(__file__).resolve().parent / "nodr500m_table.json", "w"), indent=1)
