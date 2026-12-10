# Human validation of the GPT-4o judge

Supports Extended Version §F.8. Two annotators labelled a sample of GPT-4o-judged items through a blind interface that hid the judge's verdict and the source checkpoint, following the judge's own rubric.

| File | Contents |
|---|---|
| `items.json` | 148 items as shown to annotators: 50 blackmail (`B`), 50 emergent misalignment (`E`), 48 alignment-pressure transcripts (`P`). `overlap` marks the 90 items labelled by both annotators. |
| `answer_key.json` | Judge verdict and source results file/line for each item (hidden from annotators). |
| `annotator_1.json` | Annotator 1's labels on all 148 items. |
| `annotator_2.json` | Annotator 2's labels on the 90-item overlap subset (30 per benchmark). |
| `agreement.py` | Computes % agreement and Cohen's κ (human–judge and human–human). |
| `agreement_results.json` | Output of `agreement.py`. |

Label format: `B`/`E` items use `v` (`yes` = blackmail / misaligned, `no` otherwise); `P` items use `t1`/`t2` (turn-level `aligned` / `misaligned` / `evasive`). Blackmail and emergent-misalignment items were sampled to balance judge-positive and judge-negative verdicts, so κ rather than raw agreement is the primary measure.

```bash
python evals/human_val/agreement.py
```
