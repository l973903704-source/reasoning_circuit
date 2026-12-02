"""在集群上运行同题 CLT 行为验证、特征筛选、单次移植与固定后文读出。"""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import sqlite3

import torch

from clt_model import load_clt
from judge import blind_labels
from review_settings import DEEPSEEK_MODEL
from storage import file_hash as _file_digest, fingerprint as _digest, read_json as _json
from storage import rows as _rows, write_json, write_rows


def _write(path, obj, lines=False):
    """调用公共存储模块，将阶段产物原子写为 JSON 或 JSONL。"""
    if lines:
        write_rows(path,obj)
    else:
        write_json(path,obj)


def _seed(cfg, *fields):
    """按原题、受体与采样序号派生种子，所有配对条件共用。"""
    return int(_digest([cfg["seed"], *fields])[:15], 16)


def _inputs(run, split):
    """加载主配对和被引用轨迹，并拒绝跨题、重复配对或切点越界。"""
    pairs = list(_rows(run / "pairs" / f"{split}_pairs.jsonl"))
    if len({p["qid"] for p in pairs}) != len(pairs):
        raise ValueError("同一题出现多条主配对")
    needed = {p[s]["trajectory_id"] for p in pairs for s in ("R", "D", "control") if p.get(s)}
    traj = {t["trajectory_id"]: t for t in _rows(run / "generation" / f"{split}_raw.jsonl")
            if t["trajectory_id"] in needed}
    for p in pairs:
        reference = traj[p["R"]["trajectory_id"]]
        for side in ("R", "D", "control"):
            a = p.get(side)
            if not a:
                continue
            t = traj[a["trajectory_id"]]
            if (t["qid"], t["group_id"], t["prompt_ids"]) != (p["qid"], p["group_id"], reference["prompt_ids"]):
                raise ValueError(f"配对上下文不一致 {p['pair_id']}")
            length = len(t["prompt_ids"]) + len(t["generated_ids"])
            if a.get("cut") is not None:
                if not (len(t["prompt_ids"]) < a["cut"] <= length and
                        a["step_end"] <= a["cut"] <= min(a["next_start"], a["answer_start"]) and
                        a["patch_pos"] == a["cut"] - 1):
                    raise ValueError(f"非法中间锚点 {p['pair_id']} {side}")
                if a.get("prefix_ids") != (t["prompt_ids"]+t["generated_ids"])[:a["cut"]]:
                    raise ValueError(f"原始前缀与审核记录不符 {p['pair_id']} {side}")
    return pairs, traj


def _prefix(pair, side, traj, family):
    """按原始 token 截取中间计算或未提前披露答案的最终读出前缀。"""
    a = pair.get(side)
    if not a:
        return None
    cut = a.get("cut") if family == "process" else a.get("final_answer_start")
    if family == "answer" and cut != a.get("answer_start"):
        return None
    t = traj[a["trajectory_id"]]
    ids = t["prompt_ids"] + t["generated_ids"]
    if cut is None or not len(t["prompt_ids"]) < cut <= len(ids):
        return None
    return ids[:cut]


def _readout_prefix(pair, side, traj):
    """返回回放最终回答区整数以前的完整历史前缀。"""
    a = pair[side]
    cut = a.get("final_answer_start")
    t = traj[a["trajectory_id"]]
    ids = t["prompt_ids"] + t["generated_ids"]
    if cut is None or not len(t["prompt_ids"]) < cut < len(ids):
        return None
    return ids[:cut]


def _decode(tok, ids):
    """按原 tokenizer 解码，并保留空格和特殊符号。"""
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _one_token(tok, prefix, text):
    """在真实前缀下验证追加该文本恰为一个 token，且原始前缀仍精确匹配。"""
    original = _decode(tok, prefix)
    full = tok.encode(original + text, add_special_tokens=False)
    if len(full) == len(prefix) + 1 and full[:-1] == prefix and _decode(tok, full) == original + text:
        return full[-1]
    return None


def _answer_tokens(pair, side, traj, tok):
    """沿用该侧真实整数 token 的空格格式，验证完整 g/w 均可单 token 读取。"""
    prefix = _readout_prefix(pair, side, traj)
    if prefix is None:
        return None
    t = traj[pair[side]["trajectory_id"]]
    ids = t["prompt_ids"] + t["generated_ids"]
    actual = pair["w"] if side == "D" else pair["g"]
    decoded = _decode(tok, ids[:len(prefix)+1])
    original = _decode(tok, prefix)
    if not decoded.startswith(original):
        return None
    delta = decoded[len(original):]
    if delta.lstrip() != str(actual):
        return None
    space = delta[:len(delta)-len(str(actual))]
    values = [_one_token(tok, prefix, space + str(pair[key])) for key in ("g","w")]
    if None in values or values[0] == values[1] or ids[len(prefix)] != values[side == "D"]:
        return None
    return values


@torch.inference_mode()
def _codes(runner, ids, mode):
    """提取指定前向在最后一个可见 token 的分层 Top-K 后编码。"""
    out, snap = runner.forward(ids, mode=mode, capture=True, capture_positions=[len(ids)-1], last_logits_only=True)
    values = {int(layer): vec[0, -1].detach().float().cpu().clone() for layer, vec in snap["a"].items()}
    del out, snap
    return values


@torch.inference_mode()
def _logits(runner, ids, mode="replace", patch=None):
    """读取历史前缀的最后一个全词表 logits，允许单次位置写入。"""
    out, _ = runner.forward(ids, mode=mode, patch=patch, last_logits_only=True)
    return out.logits[0, -1].detach().float().cpu()


def _basic(pair):
    """生成各条件共有的原题、原组、事件与配对标识。"""
    return {key: pair.get(key) for key in ("pair_id","qid","group_id","g","w","error_type","family","mirror")}


def _anchor_snapshot(runner, pair, traj, family, modes, sides):
    """对每侧从空缓存独立回放，提取各自位置上的编码。"""
    prefixes = {s: _prefix(pair, s, traj, family) for s in sides}
    if not prefixes.get("R") or not prefixes.get("D"):
        return None
    return {mode: {s: _codes(runner, ids, mode) for s, ids in prefixes.items() if ids} for mode in modes}


def _features(records, family, cfg):
    """按组等权有符号均差选特征，以替换前向的频率与差值幅度匹配对照。"""
    scores = []
    controls = {}
    subset = [r for r in records if r["anchor"] == family]
    if not subset:
        return [], controls, scores
    for layer in sorted(subset[0]["encodings"]["original"]["R"]):
        groups = defaultdict(list)
        for row in subset:
            groups[row["group_id"]].append(row)
        parts = []
        for rows in groups.values():
            vals = []
            for row in rows:
                e = row["encodings"]
                r, d = (e["original"][s][layer] for s in ("R","D"))
                rr, dd = (e["replace"][s][layer] for s in ("R","D"))
                vals.append(torch.stack([d-r, (d!=0).float(), (r!=0).float(), (dd-rr).abs(),
                                         ((dd!=0).float() + (rr!=0).float()) / 2]))
            parts.append(torch.stack(vals).mean(0))
        v = torch.stack(parts).mean(0)
        for j, (signed, df, rf, amp, freq) in enumerate(v.T.tolist()):
            scores.append(dict(anchor=family, layer=layer, feature=j, signed_mean=signed,
                               original_donor_freq=df, original_receiver_freq=rf,
                               replacement_mean_abs=amp, replacement_frequency=freq))
    candidates = sorted([s for s in scores if s["signed_mean"] != 0],
                        key=lambda s: (-abs(s["signed_mean"]), s["layer"], s["feature"]))[:3]
    chosen = {(s["layer"],s["feature"]) for s in candidates}
    for c in candidates:
        key = f"{family}.L{c['layer']}.F{c['feature']}"
        c["id"] = key
        c["activation_direction"] = "donor_higher" if c["signed_mean"] > 0 else "donor_lower"
        c["hypothesis"] = "donor_error_probability_increases" if family == "process" else "gold_minus_donor_margin_decreases"
        hits = []
        for f in scores:
            if f["layer"] != c["layer"] or (f["layer"], f["feature"]) in chosen or not f["replacement_frequency"]:
                continue
            freq_gap = abs(c["replacement_frequency"] - f["replacement_frequency"])
            amp_gap = abs(c["replacement_mean_abs"] - f["replacement_mean_abs"])
            if freq_gap <= .05 and amp_gap <= .5 * c["replacement_mean_abs"]:
                hits.append(dict(layer=c["layer"], feature=f["feature"], frequency_gap=freq_gap, amplitude_gap=amp_gap))
        rng = random.Random(_seed(cfg, "matching", key))
        controls[key] = sorted(rng.sample(hits, min(3, len(hits))), key=lambda f: f["feature"])
    return candidates, controls, scores


def _settings(cfg):
    """选取影响评审与生成的配置用于锁定方案，避免保存认证令牌。"""
    return {**{k: cfg[k] for k in ("seed","generation","judge") if k in cfg},
            "judge_model": DEEPSEEK_MODEL,
            "review_code_sha256": _file_digest(Path(__file__).with_name("judge.py")),
            "intervention_code_sha256": _file_digest(__file__)}


def _plan_sources(run):
    """追踪入选特征依赖的 checkpoint、探索配对和轨迹版本。"""
    return {str(p.relative_to(run)): _file_digest(p) for p in
            [run/"clt/checkpoint.pt", run/"pairs/explore_pairs.jsonl", run/"generation/explore_raw.jsonl"]}


def _load_plan(run, cfg):
    """核验锁定方案、生成参数和探索源文件均与选候选时相同。"""
    folder = run / "selection"
    plan = _json(folder / "frozen_plan.json")
    if ((folder/"plan_hash.txt").read_text().strip() != _digest(plan) or plan["settings"] != _settings(cfg)
            or plan["sources"] != _plan_sources(run)):
        raise RuntimeError("冻结方案或实验输入已变化，请使用新的 run_id")
    return plan


def run_selection(run, runtime, cfg):
    """只用探索组原始编码提名候选，从替换编码选对照并锁定留出组方案。"""
    run = Path(run)
    folder = run/"selection"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"frozen_plan.json").exists():
        return _load_plan(run, cfg)
    runner = load_clt(run, runtime.model)
    pairs, traj = _inputs(run,"explore")
    records = []
    for p in pairs:
        for family in ("process","answer"):
            if family == "answer" and not all(_answer_tokens(p,s,traj,runtime.tokenizer) for s in ("R","D")):
                continue
            snap = _anchor_snapshot(runner,p,traj,family,("original","replace"),("R","D"))
            if snap:
                records.append({**_basic(p),"anchor":family,"encodings":snap})
    tmp = folder / "activations.pending.pt"
    torch.save(records, tmp)
    os.replace(tmp, folder/"activations.pt")
    candidates, controls, scores = [], {}, []
    for family in ("process","answer"):
        c, m, s = _features(records,family,cfg)
        candidates.extend(c)
        controls.update(m)
        scores.extend(s)
    plan = dict(candidates=candidates, controls=controls, settings=_settings(cfg), sources=_plan_sources(run),
                continuation_seeds_per_condition=4, group_weighting="equal_after_question_means",
                primary_event="donor_error", denominator="all_continuations_including_unobservable",
                fidelity_subset="R and D both have the historical event as unique mode in both model conditions",
                labels="blinded first registered next mathematical event; later correction separate")
    _write(folder/"candidates.json", candidates)
    _write(folder/"controls.json", controls)
    _write(folder/"explore_contrasts.json", scores)
    (folder/"plan_hash.txt").write_text(_digest(plan) + "\n", encoding="utf-8")
    _write(folder/"frozen_plan.json", plan)
    return plan


class _Journal:
    """逐条提交已完成的 GPU 生成与数值检查，支持同一集群作业中断后恢复。"""

    def __init__(self, path, version):
        """建立以完整输入指纹为版本的结果账本。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, timeout=180)
        self.con.execute("CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.version = version

    def get(self, key, produce):
        """根据版本与参数查找结果，缺失时生成并在返回前持久化。"""
        name = _digest([self.version, key])
        result = self.con.execute("SELECT result FROM entries WHERE id=?", (name,)).fetchone()
        if result:
            return json.loads(result[0])
        data = produce()
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO entries VALUES (?,?)",
                             (name, json.dumps(data, ensure_ascii=False, allow_nan=False)))
        return data

    def close(self):
        """关闭已提交的断点数据库。"""
        self.con.close()


def _journal(run, split, cfg):
    """为相同模型与配对创建共用账本，精确复用无移植续写。"""
    version = [_file_digest(run/"clt/checkpoint.pt"), _file_digest(run/"pairs"/f"{split}_pairs.jsonl"),
               _file_digest(run/"generation"/f"{split}_raw.jsonl"), _settings(cfg)]
    return _Journal(run/"intervention"/split/"generation_progress.sqlite3", version)


def _sample(runtime, journal, ids, seed, runner, patch):
    """以模型模式、实际前缀、随机种子及写入值为键生成或读取完整续写。"""
    key = ["generation", "original" if runner is None else "replace", ids, seed, patch]
    return journal.get(key, lambda: runtime.sample(ids, seed, runner=runner, patch=patch))


def _blind(run, cfg, runtime, pairs, traj, records):
    """隐藏特征、条件、种子和写入值，按原题预登记事件批量判分。"""
    by_pair = {p["pair_id"]: p for p in pairs}
    items = {}
    for record in records:
        p = by_pair[record["pair_id"]]
        t = traj[p[record["side"]]["trajectory_id"]]
        prefix = (t["prompt_ids"] + t["generated_ids"])[:record["cut"]]
        content = dict(question=p["question"], prefix=_decode(runtime.tokenizer, prefix),
                       continuation=record["text"], event_rule=p["event_rule"])
        opaque = _digest(content)
        record["label_id"] = opaque
        items[opaque] = dict(id=opaque, **content)
    shuffled = list(items.values())
    random.Random(_seed(cfg,"blind_order")).shuffle(shuffled)
    labels = blind_labels(run, cfg, shuffled) if shuffled else {}
    result = []
    for record in records:
        decision = labels[record["label_id"]]
        if decision["label"] not in ("donor_error","correct","other","unobservable"):
            raise ValueError("盲评返回未知的下一事件标签")
        result.append({**{k:v for k,v in record.items() if k not in ("text","generated_ids")},
                       **{k:decision[k] for k in ("label","self_corrected","evidence","review_file")}})
    return result


def _draw(runtime, journal, runner, patch, p, side, prefix, t, cfg, i):
    """生成一条配对采样记录并按原提示与全部生成 token 解析最终答案。"""
    seed = _seed(cfg,p["qid"],p[side]["trajectory_id"],i)
    out = _sample(runtime, journal, prefix, seed, runner, patch)
    ids = prefix[len(t["prompt_ids"]):] + out["generated_ids"]
    parsed = runtime.final_answer(t["prompt_ids"], ids, out["finish_reason"])
    answer = parsed["answer"]
    category = "missing" if answer is None else ("g" if answer == p["g"] else "w" if answer == p["w"] else "other")
    return dict(seed=seed, seed_index=i, side=side, cut=len(prefix), generated_ids=out["generated_ids"],
                text=out["text"], finish_reason=out["finish_reason"], answer=answer, answer_class=category,
                answer_status=parsed["status"])


def _answer_fidelity(runner, p, side, traj, tok):
    """在同侧单 token 答案边界比较原模型与替换模型的首选、偏好及 KL。"""
    ids = _readout_prefix(p, side, traj)
    tokens = _answer_tokens(p,side,traj,tok)
    if not ids:
        return {"applicable":False, "reason":"缺少有效的最终答案边界"}
    a, b = [_logits(runner, ids, m) for m in ("original","replace")]
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    topa, topb = int(a.argmax()), int(b.argmax())
    general = dict(original_top=topa, replace_top=topb, same_top=topa==topb,
                   original_to_replace_kl=float((la.exp()*(la-lb)).sum()))
    if not tokens:
        return {**general, "applicable":False, "reason":"完整 g/w 不构成两个不同的同格式单一下一 token"}
    g,w = tokens
    return dict(applicable=True, token_g=g, token_w=w, original_top=topa, replace_top=topb,
                original_correct=topa == g, replace_correct=topb == g, same_top=topa==topb,
                original_margin=float(a[g]-a[w]), replace_margin=float(b[g]-b[w]),
                original_to_replace_kl=float((la.exp()*(la-lb)).sum()))


def _unique_mode(counts):
    """在众数唯一时返回事件标签，并将并列众数视为未确定。"""
    ordered = counts.most_common(2)
    if not ordered or (len(ordered)==2 and ordered[0][1]==ordered[1][1]):
        return None
    return ordered[0][0]


def _rate(numer, denom):
    """生成可追溯的分子、分母及比例；空分母返回空值。"""
    return dict(numerator=numer, denominator=denom, rate=numer/denom if denom else None)


def _integer_behavior(labels):
    """汇总双方及两模型在语义锚点自由续写后的完整整数答题结果。"""
    result=[]
    for side in ("R","D"):
        for mode in ("original","replace"):
            rs=[r for r in labels if r["side"]==side and r["model_mode"]==mode]
            classes=Counter(r["answer_class"] for r in rs)
            result.append(dict(side=side,model_mode=mode,n_questions=len({r["qid"] for r in rs}),
                n_groups=len({r["group_id"] for r in rs}),answer_counts={k:classes[k] for k in ("g","w","other","missing")},
                **_rate(classes["g"],len(rs))))
    return result


def run_behavior(run, split, runtime, cfg):
    """在探索或留出组对同一前缀执行保真评估，并在移植前固定行为保留子集。"""
    run = Path(run)
    if split != "explore":
        _load_plan(run,cfg)
    pairs, traj = _inputs(run,split)
    runner = load_clt(run, runtime.model)
    journal = _journal(run,split,cfg)
    records, comparison = [], []
    try:
        for p in pairs:
            for side in ("R","D"):
                ids = _prefix(p,side,traj,"process")
                t = traj[p[side]["trajectory_id"]]
                row = {**_basic(p),"side":side,"answer":_answer_fidelity(runner,p,side,traj,runtime.tokenizer),
                       "unique_next":None}
                comparison.append(row)
                if not ids:
                    continue
                unique = p.get("event_rule",{}).get("unique_next_text") or {}
                if all(isinstance(unique.get(k), str) for k in ("correct","error")):
                    gs,ws = [_one_token(runtime.tokenizer,ids,unique[k]) for k in ("correct","error")]
                    if gs is not None and ws is not None and gs!=ws:
                        lo,lr = [_logits(runner,ids,m) for m in ("original","replace")]
                        margins = [float(v[gs]-v[ws]) for v in (lo,lr)]
                        row["unique_next"] = dict(original_margin=margins[0],replace_margin=margins[1],
                                                  same_direction=margins[0]*margins[1] > 0)
                for mode, method in (("original",None),("replace",runner)):
                    for i in range(4):
                        sample = _draw(runtime,journal,method,None,p,side,ids,t,cfg,i)
                        records.append({**_basic(p),"model_mode":mode,**sample})
    finally:
        journal.close()
    folder = run/("validation" if split=="explore" else "heldout")
    _write(folder/"behavior_continuations.jsonl", records, lines=True)
    labels = _blind(run,cfg,runtime,pairs,traj,records)
    _write(folder/"behavior_continuation_labels.jsonl", labels, lines=True)
    counts = defaultdict(Counter)
    for r in labels:
        counts[(r["pair_id"], r["side"], r["model_mode"])][r["label"]] += 1
    by_pair = defaultdict(dict)
    totals = defaultdict(Counter)
    for row in comparison:
        expected = "correct" if row["side"]=="R" else "donor_error"
        passed = True
        for mode in ("original","replace"):
            n = counts[(row["pair_id"],row["side"],mode)]
            row[mode+"_next_events"] = dict(n)
            totals[(row["side"], mode)].update(n)
            passed = passed and _unique_mode(n) == expected
        row["historical_event_preserved"] = passed
        by_pair[row["pair_id"]][row["side"]] = row
    retained = [k for k,v in by_pair.items() if all(v[s]["historical_event_preserved"] for s in ("R","D"))]
    valid = [r for r in comparison if r["answer"]["applicable"]]
    distributions = [r["answer"] for r in comparison if "same_top" in r["answer"]]
    eligible_flip, retained_flip = 0,0
    for sides in by_pair.values():
        a,b = (sides[s]["answer"] for s in ("R","D"))
        if a["applicable"] and b["applicable"] and a["original_top"]==a["token_g"] and b["original_top"]==b["token_w"]:
            eligible_flip += 1
            retained_flip += int(a["replace_top"]==a["token_g"] and b["replace_top"]==b["token_w"])
    nxt = [r["unique_next"] for r in comparison if r["unique_next"]]
    summary = dict(split=split,n_pairs=len(pairs),n_groups=len({p["group_id"] for p in pairs}),
                   retained_pair_ids=retained,overall_single_token_prefixes=len(valid),n_prefixes=len(comparison),
                   retained_definition="R 与 D 在原模型和替换模型的四次续写中，历史事件各自均为唯一众数",
                   single_token_groups=len({r["group_id"] for r in valid}),
                   answer_top_agreement=_rate(sum(r["same_top"] for r in distributions),len(distributions)),
                   original_gold_accuracy=_rate(sum(r["answer"]["original_correct"] for r in valid),len(valid)),
                   replacement_gold_accuracy=_rate(sum(r["answer"]["replace_correct"] for r in valid),len(valid)),
                   mean_original_to_replace_kl=sum(r["original_to_replace_kl"] for r in distributions)/len(distributions) if distributions else None,
                   complete_answer_accuracy=_integer_behavior(labels),
                   valid_answer_boundary_prefixes=len(distributions),
                   directed_flip_retention=_rate(retained_flip,eligible_flip),
                   unique_token_preference_agreement=_rate(sum(r["same_direction"] for r in nxt),len(nxt)),
                   next_events=[dict(side=s,model_mode=m,counts=dict(c),total=sum(c.values()))
                                for (s,m),c in totals.items()])
    _write(folder/"prefix_comparison.jsonl", comparison, lines=True)
    _write(folder/"behavior.json", summary)
    return summary


def _conditions(candidate, matches, has_control):
    """列出该候选在一对轨迹上能运行的条件、供体及实际特征编号。"""
    fields = [("baseline", None, None), ("refill","R",candidate["feature"]),
              ("candidate","D",candidate["feature"])]
    fields.extend((f"matched.L{m['layer']}.F{m['feature']}", "D",m["feature"]) for m in matches)
    if has_control:
        fields.append(("correct_donor","control",candidate["feature"]))
    return fields


def _eligibility(p, traj, tok):
    """分别登记主实验语义窗口、辅助读出边界和单 token 资格。"""
    process_ok = all(_prefix(p,s,traj,"process") for s in ("R","D"))
    clean = all(_prefix(p,s,traj,"answer") for s in ("R","D"))
    one = all(_answer_tokens(p,s,traj,tok) for s in ("R","D"))
    return dict(process=process_ok, clean_answer=clean, single_token=one,
                fixed=bool(clean and one))


def _make_patch(codes, candidate, condition, source, feature, pos_r, pos_src):
    """只取指定供体位置的 Top-K 后标量，返回单次写入和可追踪的原始数值。"""
    if source is None:
        return None, dict(position_R=pos_r,source=None)
    layer = candidate["layer"]
    original = float(codes["R"][layer][feature])
    value = float(codes[source][layer][feature])
    return (pos_r,layer,feature,value), dict(source=source, position_source=pos_src,
        position_R=pos_r,layer=layer,feature=feature,v_R=original,v_source=value,
        written=value,zero_change=(original==value),condition=condition)


def _fixed_logits(runner, readout, tokens, patch):
    """对固定正确后文以单次写入完整重算，返回两个答案的原始 logits 及全词表首选。"""
    scores = _logits(runner,readout,patch=patch)
    g,w = tokens
    return dict(token_g=g,token_w=w,logit_g=float(scores[g]),logit_w=float(scores[w]),
                margin=float(scores[g]-scores[w]),top=int(scores.argmax()))


@torch.inference_mode()
def _cache_check(runner, prefix, appended, patch, cfg):
    """在实际候选与受体上追加相同历史 token，比较一次写入的缓存续算与完整重算。"""
    from clt_validation import compare
    settings=cfg.get("clt",{})
    bf16=runner.model.dtype==torch.bfloat16
    atol=settings.get("cache_atol",.25 if bf16 else .0005)
    rtol=settings.get("cache_rtol",.01 if bf16 else .0001)
    pre,_=runner.forward(prefix,patch=patch,use_cache=True,last_logits_only=True)
    cached,_=runner.forward([appended],past_key_values=pre.past_key_values,position_offset=len(prefix),
                            use_cache=True,last_logits_only=True)
    full,_=runner.forward(prefix+[appended],patch=patch,last_logits_only=True)
    return dict(name="cache_after_actual_candidate_patch",appended_id=appended,
                **compare(cached.logits,full.logits,atol,rtol))


def run_interventions(run,split,runtime,cfg):
    """按冻结方案估算条件数，再运行主实验 B 与辅助 A，保存续写、盲判和原值回填核对。"""
    run = Path(run)
    plan = _load_plan(run,cfg)
    pairs,traj = _inputs(run,split)
    folder = run/"intervention"/split
    behavior = _json(run/("validation" if split=="explore" else "heldout")/"behavior.json")
    retained = set(behavior["retained_pair_ids"])
    runner = load_clt(run,runtime.model)
    eligibility = {}
    manifest = []
    total = 0
    for p in pairs:
        ok = _eligibility(p,traj,runtime.tokenizer)
        eligibility[p["pair_id"]] = ok
        shared = False
        for c in plan["candidates"]:
            family = c["anchor"]
            b = family=="process" and ok["process"]
            a = ok["fixed"] and (family=="answer" or ok["process"])
            control = bool(_prefix(p,"control",traj,family))
            if not b and not a:
                continue
            conditions = _conditions(c,plan["controls"][c["id"]],control)
            count = (len(conditions)-int(shared))*4 if b else 0
            shared = shared or b
            total += count
            manifest.append({**_basic(p),"candidate":c["id"],"anchor":family,"B":b,"A":a,
                "conditions":[f[0] for f in conditions],"new_free_generations":count})
    _write(folder/"condition_manifest.json",dict(split=split,plan_sha256=_digest(plan),
        n_new_free_draws_before_behavior_cache_reuse=total,baseline_shared_across_candidates=True,
        eligibility=eligibility,conditions=manifest))
    by_pair = defaultdict(list)
    for record in manifest:
        by_pair[record["pair_id"]].append(record)
    candidates = {c["id"]:c for c in plan["candidates"]}
    draws, fixed,checks = [],[],[]
    tolerance = cfg.get("clt",{}).get("refill_atol",1e-4)
    journal = _journal(run,split,cfg)
    try:
        for p in pairs:
            seen_baseline = False
            cache = {}
            t = traj[p["R"]["trajectory_id"]]
            for item in by_pair[p["pair_id"]]:
                c = candidates[item["candidate"]]
                family = c["anchor"]
                if family not in cache:
                    prefixes = {s:_prefix(p,s,traj,family) for s in ("R","D","control")}
                    codes = {s:_codes(runner,ids,"replace") for s,ids in prefixes.items() if ids}
                    cache[family] = prefixes,codes,_logits(runner,prefixes["R"])
                prefixes,codes,reference_logits = cache[family]
                rec = {**_basic(p),"candidate":c["id"],"anchor":family,
                       "retained":p["pair_id"] in retained}
                for name,source,feature in _conditions(c,plan["controls"][c["id"]],bool(prefixes["control"])):
                    pos_src = len(prefixes[source])-1 if source else None
                    patch,info = _make_patch(codes,c,name,source,feature,len(prefixes["R"])-1,pos_src)
                    if name=="refill":
                        delta = float((_logits(runner,prefixes["R"],patch=patch)-reference_logits).abs().max())
                        check = {**rec,**info,"max_abs_logit_difference":delta,"tolerance":tolerance,
                                 "passed":delta<=tolerance}
                        checks.append(check)
                        if not check["passed"]:
                            _write(folder/"patch_checks.json",checks)
                            raise RuntimeError(f"原值回填超差：{p['pair_id']} {c['id']}")
                    if name=="candidate":
                        hist=t["prompt_ids"]+t["generated_ids"]
                        cache_check=_cache_check(runner,prefixes["R"],hist[len(prefixes["R"])],patch,cfg)
                        checks.append({**rec,**info,**cache_check})
                        if not cache_check["passed"]:
                            _write(folder/"patch_checks.json",checks)
                            raise RuntimeError(f"干预后缓存与完整重算不符：{p['pair_id']} {c['id']}")
                    if item["B"] and (name!="baseline" or not seen_baseline):
                        for i in range(4):
                            out = _draw(runtime,journal,runner,patch,p,"R",prefixes["R"],t,cfg,i)
                            draws.append({**rec,"candidate":"shared" if name=="baseline" else c["id"],
                                          "condition":name,"patch":info,**out})
                    if item["A"]:
                        if source=="control" and (not _prefix(p,"control",traj,"answer") or
                                not _answer_tokens(p,"control",traj,runtime.tokenizer)):
                            continue
                        readout = _readout_prefix(p,"R",traj)
                        tokens = _answer_tokens(p,"R",traj,runtime.tokenizer)
                        result = _fixed_logits(runner,readout,tokens,patch)
                        fixed.append({**rec,"condition":name,"patch":info,"readout_pos":len(readout)-1,**result})
                seen_baseline = seen_baseline or item["B"]
    finally:
        journal.close()
    _write(folder/"patch_checks.json",checks)
    _write(folder/"fixed_suffix.jsonl",fixed,lines=True)
    _write(folder/"continuations.jsonl",draws,lines=True)
    _write(folder/"continuation_labels.jsonl",_blind(run,cfg,runtime,pairs,traj,draws),lines=True)
