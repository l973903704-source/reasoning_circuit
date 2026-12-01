"""用镜像对消除单纯的符号偏好，只在探索组选择候选和随机对照。"""
import random
from collections import defaultdict

import torch

from behavior import average, trios
from common import dump
from network import ROLES


def paired_data(rows):
    """每行对应一个 qid 的正确/错误草稿；每个系数组合有 A/B 各四套常数。"""
    triples = trios(rows)
    b,c,w = (torch.tensor(x) for x in zip(*triples))
    groups = defaultdict(list)
    for j, idx in enumerate(c.tolist()):
        groups[rows[idx]["group"]].append(j)
    return b,c,w,groups


def statistics(bank, pairs):
    _,c,w,groups = pairs
    result = {}
    for key, values in bank.items():
        clean, wrong = values[c], values[w]
        delta = wrong - clean
        # 同一组的四套常数都有 A/B 两侧，先在组内平均，避免把变体当独立样本。
        group_delta = torch.stack([delta[idx].mean(0) for idx in groups.values()])
        result[key] = dict(contrast=group_delta.mean(0), group_delta=group_delta,
                           active_correct=(clean > 0).float().mean(0),
                           active_wrong=(wrong > 0).float().mean(0),
                           frequency=((clean > 0).float() + (wrong > 0).float()).mean(0)/2,
                           amplitude=delta.abs().mean(0))
    return result


def choose(cfg, stats):
    rng = random.Random(cfg["seed"])
    selected = []
    for role in cfg["positions"]:
        ranked = []
        for layer in cfg["layers"]:
            contrasts = stats["original"][layer,role]["contrast"].tolist()
            ranked.extend((abs(x),layer,i,x) for i,x in enumerate(contrasts) if x != 0)
        ranked.sort(key=lambda x:(-x[0],x[1],x[2]))
        top = ranked[:cfg["candidates_per_position"]]
        excluded = {(s,f) for _,s,f,_ in top}
        for _,layer,feature,contrast in top:
            # 移植在替换模型中执行，按替换前向的频率和供受体差幅度匹配对照。
            stat = stats["replacement"][layer,role]
            freq, amp = stat["frequency"], stat["amplitude"]
            df = (freq - freq[feature]).abs()
            da = (amp - amp[feature]).abs()
            allowed = ((df <= cfg["frequency_tolerance"])
                       & (da <= amp[feature] * cfg["amplitude_relative_tolerance"]) & (freq > 0))
            pool = [i for i in allowed.nonzero().flatten().tolist() if (layer,i) not in excluded]
            controls = rng.sample(pool, min(len(pool),cfg["controls_per_candidate"]))
            selected.append(dict(layer=layer, role=role, feature=feature, contrast=contrast,
                                 expected="negative delta_m (hypothesis)", frequency=freq[feature].item(),
                                 amplitude=amp[feature].item(), pool_size=len(pool),
                                 controls=[dict(feature=i, frequency_gap=df[i].item(),
                                                amplitude_gap=da[i].item()) for i in controls]))
    return selected


def describe(rows, predictions, bank, stats, candidates, pairs):
    b,c,w,groups = pairs
    results = []
    for item in candidates:
        layer, role, f = item["layer"], item["role"], item["feature"]
        values = bank[layer,role][:,f]
        delta = values[w] - values[c]
        margins = torch.tensor([predictions[j]["m"] - predictions[i]["m"]
                                for i,j in zip(c.tolist(), w.tolist())])
        def cohort(mode, status):
            indices = []
            for j,(bi,ci,wi) in enumerate(zip(b.tolist(), c.tolist(), w.tolist())):
                if predictions[bi][mode] == rows[bi]["g"] and predictions[ci][mode] == rows[ci]["g"]:
                    if predictions[wi][mode] == rows[wi][status]:
                        indices.append(j)
            return dict(n=len(indices), mean_delta=average(delta[indices].tolist()),
                        mean_margin_change=average(margins[indices].tolist()))
        st = stats[layer,role]
        corr = None
        if delta.std() > 0 and margins.std() > 0:
            corr = torch.corrcoef(torch.stack([delta, margins]))[0,1].item()
        group_values = {key:delta[idx].mean().item() for key,idx in groups.items()}
        # bare 条件只有答案末位能与两个草稿条件对齐。均值保留零激活。
        condition_indices = {"correct": c, "wrong": w}
        if role == "answer":
            condition_indices["bare"] = b
        conditions = {
            cond: {"mean_activation": values[idx].mean().item(),
                   "active": int((values[idx] > 0).sum()), "prompts": len(idx)}
            for cond, idx in condition_indices.items()
        }
        by_branch = {
            branch: average(delta[j].item() for j,i in enumerate(c.tolist()) if rows[i]["branch"] == branch)
            for branch in ("A", "B")
        }
        results.append(dict(layer=layer, role=role, feature=f, by_condition=conditions, branch_delta=by_branch,
                            group_macro_contrast=st["contrast"][f].item(), per_group=group_values,
                            groups_matching_explore_direction=sum(v * item["contrast"] > 0 for v in group_values.values()),
                            active_correct=st["active_correct"][f].item(),
                            active_wrong=st["active_wrong"][f].item(), margin_correlation=corr,
                            behavior={m:{"misled":cohort(m,"w"),"resisted":cohort(m,"g")}
                                      for m in ("full","digit")}))
    return results


def analyze(cfg, rows, clean, repl, banks, out, fixed=None):
    pairs = paired_data(rows)
    stats = {label:statistics(bank,pairs) for label,bank in banks.items()}
    candidates = choose(cfg, stats) if fixed is None else fixed
    # 保存全部层和角色，可追溯从单题激活到逐组差值的过程。
    torch.save(dict(row_ids=[r["id"] for r in rows], groups=list(pairs[3]),
                    roles=ROLES, activations=banks, statistics=stats), out / "features.pt")
    result = {label:describe(rows, pred, banks[label], stats[label], candidates, pairs)
              for label,pred in (("original",clean),("replacement",repl))}
    dump(out / "feature_report.json", result)
    return candidates
