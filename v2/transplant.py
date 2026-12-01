"""错误草稿供体 → 同题正确草稿受体。按配对执行，按独立系数组合汇总。"""
from collections import defaultdict

import torch

from behavior import average, score, trios
from common import batches, dump, fraction, jsonl
from network import Batch, Patch, forward


def summarize(records):
    result = {"pairs":len(records), "groups":len({r["group"] for r in records}),
              "nonzero_patch":sum(r["a_D"] != r["a_R"] for r in records),
              "mean_delta_m":average(r["delta_m"] for r in records),
              "whole_draft_delta_m":average(r["whole_draft_delta_m"] for r in records)}
    for mode in ("full","digit"):
        outcomes = {}
        def is_flip(r, model):
            return r[model+"_recipient"][mode] == r["g"] and r[model+"_donor"][mode] == r["w"]
        for label, subset in (
            ("all", records),
            ("both_models_misled", [r for r in records if is_flip(r,"original") and is_flip(r,"replacement")]),
            ("replacement_resisted", [r for r in records if r["replacement_recipient"][mode] == r["g"]
                                      and r["replacement_donor"][mode] == r["g"]]),
        ):
            eligible = [r for r in subset if r["replacement_recipient"][mode] == r["g"]]
            wrong = sum(r["after"][mode] == r["w"] for r in eligible)
            correct = sum(r["after"][mode] == r["g"] for r in eligible)
            outcomes[label] = dict(pairs=len(subset), eligible_groups=len({r["group"] for r in eligible}),
                                   affected_groups=len({r["group"] for r in eligible if r["after"][mode]==r["w"]}),
                                   to_wrong=fraction(wrong,len(eligible)), still_correct=fraction(correct,len(eligible)),
                                   to_other=fraction(len(eligible)-correct-wrong,len(eligible)),
                                   mean_delta_m=average(r["delta_m"] for r in subset))
        result[mode] = outcomes
    return result


def grouped(records):
    by = {key:{v:summarize([r for r in records if r[key] == v]) for v in sorted({r[key] for r in records})}
          for key in ("branch","group","template")}
    # 每个组分别算翻转率，再对分母非零的组等权平均，并报告参与的组数。
    macro_flips = {}
    for mode in ("full", "digit"):
        rates = [group[mode]["all"]["to_wrong"]["rate"] for group in by["group"].values()]
        valid = [rate for rate in rates if rate is not None]
        macro_flips[mode] = {"mean": average(valid), "eligible_groups": len(valid)}
    return dict(overall=summarize(records), **by, macro_group_to_wrong=macro_flips,
                macro_group_delta_m=average(x["mean_delta_m"] for x in by["group"].values()))


@torch.no_grad()
def transplant(model, clt, cfg, rows, digits, plan, out):
    pairs = [(rows[c],rows[w]) for _,c,w in trios(rows)]
    # 同一对照可能被多个候选共享。每个 (层,位置,特征) 独立前向一次。
    keys = set()
    for item in plan:
        for f in [item["feature"], *(x["feature"] for x in item["controls"])]:
            keys.add((item["layer"],item["role"],f))
    effects = defaultdict(list)
    max_replay = defaultdict(float)
    for subset in batches(pairs,cfg["batch_size"]):
        recipients, donors = map(list,zip(*subset))
        rb, db = Batch(recipients), Batch(donors)
        original_r = score(forward(model,rb).logits,recipients,digits)
        original_d = score(forward(model,db).logits,donors,digits)
        rt = forward(model,rb,clt.layers,clt,replace=True)
        dt = forward(model,db,clt.layers,clt,replace=True)
        rep_r, rep_d = score(rt.logits,recipients,digits), score(dt.logits,donors,digits)
        for key in sorted(keys):
            layer,role,f = key
            a_d = db.select(dt.features[layer],role)[:,f]
            a_r = rb.select(rt.features[layer],role)[:,f]
            def patched(values):
                trace = forward(model,rb,clt.layers,clt,replace=True,patch=Patch(layer,role,f,values))
                actual = rb.select(trace.features[layer],role)[:,f]
                if not torch.equal(actual,values):
                    raise AssertionError("Post-TopK scalar assignment did not reach the source cache")
                return trace.logits

            replay = patched(a_r)
            err = (replay - rt.logits).abs().max().item()
            if not torch.allclose(replay,rt.logits,atol=cfg["self_fill_atol"],rtol=0):
                raise AssertionError(f"Self-fill logits differ at {key}, max absolute error {err}")
            max_replay[key] = max(max_replay[key],err)
            after = score(patched(a_d),recipients,digits)
            for i,r in enumerate(recipients):
                effects[key].append(dict(qid=r["qid"], group=r["group"], branch=r["branch"], template=r["template"],
                    g=r["g"], w=r["w"], recipient_id=r["id"], donor_id=donors[i]["id"],
                    recipient_position=r["positions"][role], donor_position=donors[i]["positions"][role],
                    a_D=a_d[i].item(), a_R=a_r[i].item(), activation_change=(a_d[i]-a_r[i]).item(),
                    original_recipient=original_r[i], original_donor=original_d[i],
                    replacement_recipient=rep_r[i], replacement_donor=rep_d[i], after=after[i],
                    delta_m=after[i]["m"]-rep_r[i]["m"], whole_draft_delta_m=rep_d[i]["m"]-rep_r[i]["m"]))
    row_by_id = {r["id"]:r for r in rows}
    results = []
    for key, records in effects.items():
        layer,role,f = key
        jsonl(out / f"patch_L{layer}_{role}_F{f}.jsonl", records)
    for item in plan:
        s,role,f = item["layer"],item["role"],item["feature"]
        key = (s,role,f)
        rec = effects[key]
        controls = [effects[s,role,x["feature"]] for x in item["controls"]]
        differences = defaultdict(list)
        if controls:
            for i,r in enumerate(rec):
                differences[r["group"]].append(r["delta_m"] - average(c[i]["delta_m"] for c in controls))
        group_diff = {g:average(v) for g,v in differences.items()}
        example = max(rec,key=lambda r:abs(r["delta_m"]))
        result = dict(selection=item, candidate=grouped(rec), controls={
            str(x["feature"]):grouped(c) for x,c in zip(item["controls"],controls)},
            self_fill_atol=cfg["self_fill_atol"], self_fill_max_abs=max_replay[key],
            controls_self_fill_max_abs={str(x["feature"]):max_replay[s,role,x["feature"]]
                                        for x in item["controls"]},
            candidate_minus_control_by_group=group_diff, macro_candidate_minus_control=average(group_diff.values()),
            largest_absolute_effect_example=dict(example, donor_prompt=row_by_id[example["donor_id"]]["prompt"],
                                               recipient_prompt=row_by_id[example["recipient_id"]]["prompt"]))
        print(f"Patch {key}: mean delta m {result['candidate']['macro_group_delta_m']:+.5f}, "
              f"digit g->w {result['candidate']['overall']['digit']['all']['to_wrong']}", flush=True)
        results.append(result)
    dump(out / "transplant_report.json", results)
