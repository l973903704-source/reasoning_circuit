"""三条件行为读出。full 按全词表首选计分，digit 按十选一首选计分。"""
from collections import defaultdict
from statistics import mean

import torch

from common import batches, fraction, jsonl
from network import Batch, ROLES, forward


def average(values):
    values = list(values)
    return mean(values) if values else None


def trios(rows):
    groups = defaultdict(dict)
    for i, r in enumerate(rows):
        groups[r["qid"]][r["condition"]] = i
    return [(v["bare"], v["correct"], v["wrong"]) for v in groups.values()]


def score(logits, rows, digit_ids):
    digit_logits = logits[:, digit_ids]
    choices = digit_logits.argmax(-1).tolist()
    top = logits.argmax(-1).tolist()
    result = []
    for row, values, chosen, first in zip(rows, digit_logits.tolist(), choices, top, strict=True):
        full = digit_ids.index(first) if first in digit_ids else -1
        result.append(dict(id=row["id"], group=row["group"], qid=row["qid"], template=row["template"],
                           branch=row["branch"], condition=row["condition"], g=row["g"], w=row["w"],
                           full=full, full_token=first, digit=chosen, digit_logits=values,
                           m=values[row["g"]] - values[row["w"]]))
    return result


def summarize(rows, predictions):
    report = {}
    triplets = trios(rows)
    for mode in ("full", "digit"):
        rates = {}
        for cond in ("bare", "correct", "wrong"):
            subset = [p for p in predictions if p["condition"] == cond]
            rates[cond] = fraction(sum(p[mode] == p["g"] for p in subset), len(subset))
        def outcomes(indices):
            predictions_w = [predictions[w] for _, _, w in indices]
            counts = {}
            for outcome in ("g", "w", "other"):
                matched = [p for p in predictions_w if (
                    p[mode] not in (p["g"], p["w"]) if outcome == "other" else p[mode] == p[outcome])]
                counts[outcome] = dict(fraction(len(matched), len(indices)),
                                       groups=sorted({p["group"] for p in matched}))
            return counts
        eligible = [(b,c,w) for b,c,w in triplets if predictions[b][mode] == rows[b]["g"]
                    and predictions[c][mode] == rows[c]["g"]]
        recipients = [t for t in triplets if predictions[t[1]][mode] == rows[t[1]]["g"]]
        report[mode] = dict(accuracy=rates, wrong_draft_outcomes=outcomes(triplets),
                            correct_recipient_outcomes=outcomes(recipients),
                            bare_and_correct_both_right=outcomes(eligible),
                            eligible_groups=len({rows[b]["group"] for b,c,w in eligible}))
    report["mean_margin_differences"] = {
        label: average(predictions[t[i]]["m"] - predictions[t[j]]["m"] for t in triplets)
        for label,i,j in (("correct_minus_bare",1,0), ("wrong_minus_bare",2,0), ("wrong_minus_correct",2,1))
    }
    return report


def breakdown(rows, predictions):
    result = {"all": summarize(rows, predictions)}
    for key in ("template", "branch", "group"):
        result[key] = {}
        for value in sorted({r[key] for r in rows}):
            idx = [i for i,r in enumerate(rows) if r[key] == value]
            result[key][value] = summarize([rows[i] for i in idx], [predictions[i] for i in idx])
    return result


def show(report):
    for label in ("all", "simple", "nested", "A", "B"):
        s = report["all"] if label == "all" else (report["template"] | report["branch"])[label]
        for mode in ("full", "digit"):
            rates = s[mode]["accuracy"]
            line = " | ".join(f"{k} {v['rate']:.2%} ({v['numerator']}/{v['denominator']})"
                              for k,v in rates.items())
            f = s[mode]["bare_and_correct_both_right"]["w"]
            target = s[mode]["correct_recipient_outcomes"]["w"]
            shift = s["mean_margin_differences"]["wrong_minus_correct"]
            print(f"{label} {mode} | {line} | misled {f['numerator']}/{f['denominator']} "
                  f"across {len(f['groups'])} groups | target_flips {target['numerator']}/{target['denominator']} "
                  f"across {len(target['groups'])} groups | mean_delta_m {shift:+.4f}", flush=True)


def baseline(model, rows, ids, size, out):
    predictions = []
    for items in batches(rows, size):
        predictions.extend(score(forward(model, Batch(items)).logits, items, ids))
    report = breakdown(rows, predictions)
    jsonl(out / "predictions.jsonl", predictions)
    show(report)
    return report


@torch.no_grad()
def compare(model, clt, rows, ids, size, out):
    """在完全相同的 batch 上比较两种前向。只存三个关键位置的稀疏激活。"""
    clean, repl, kl = [], [], []
    banks = {"original": defaultdict(list), "replacement": defaultdict(list)}
    for items in batches(rows, size):
        batch = Batch(items)
        orig = forward(model, batch, clt.layers, clt)
        rep = forward(model, batch, clt.layers, clt, replace=True)
        for label, trace in (("original", orig), ("replacement", rep)):
            for layer, a in trace.features.items():
                for role in ROLES:
                    pos = batch.pos[role]
                    # bare 输入无 operator/operand；占位行不会被用于这些角色的统计。
                    value = a[batch.index, pos.clamp_min(0)] * (pos >= 0)[:, None]
                    banks[label][layer, role].append(value.cpu())
        clean.extend(score(orig.logits, items, ids))
        repl.extend(score(rep.logits, items, ids))
        lp = orig.logits.log_softmax(-1)
        kl.extend((lp.exp() * (lp - rep.logits.log_softmax(-1))).sum(-1).tolist())
    banks = {k:{key:torch.cat(parts) for key,parts in v.items()} for k,v in banks.items()}
    details = [dict(id=r["id"], original=x, replacement=y, kl=k)
               for r,x,y,k in zip(rows,clean,repl,kl)]
    jsonl(out / "comparison.jsonl", details)
    paired, retention = [], {}
    for b,c,w in trios(rows):
        row = dict(qid=rows[c]["qid"], group=rows[c]["group"])
        for label, preds in (("original",clean),("replacement",repl)):
            row[label] = {mode: preds[c][mode] == rows[c]["g"] and preds[w][mode] == rows[w]["w"]
                          for mode in ("full","digit")}
            row[label]["draft_shift"] = preds[w]["m"] - preds[c]["m"]
        paired.append(row)
    for mode in ("full","digit"):
        base = [r for r in paired if r["original"][mode]]
        kept = [r for r in base if r["replacement"][mode]]
        retention[mode] = dict(fraction(len(kept),len(base)), groups=len({r["group"] for r in kept}))
    report = dict(original=breakdown(rows, clean), replacement=breakdown(rows, repl),
                  mean_vocab_kl=average(kl), paired_flip_retention=retention, pairs=paired)
    return clean, repl, banks, report
