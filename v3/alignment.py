"""用 DeepSeek 标注数学事件、判断同题正误与首错传播，并从原始 token 导出可审核锚点。"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from generation import merge_attempts, questions_for
from judge import require_fields, review
from qwen_runtime import TokenText
from storage import rows, write_json, write_rows

CATEGORIES = {"verified_correct", "persistent_error", "self_corrected", "copy_error",
              "correct_with_gaps", "unobservable"}
REFERENCE = (
    'For each text reference return {"quote":"a UNIQUE verbatim excerpt from the given text",'
    '"focus":"a UNIQUE verbatim substring in quote"}. Use surrounding context to disambiguate repeated '
    'numbers; preserve whitespace, signs and spelling exactly. Never translate excerpts.'
)
TRAJECTORY_RULE = REFERENCE + (
    ' Audit the complete natural reasoning against gold. Accept equivalent algebra. Respond in JSON with '
    'error_type (sign, arithmetic, degree, omission, substitution, copying, other or none), '
    'category (verified_correct, persistent_error, self_corrected, copy_error, correct_with_gaps or '
    'unobservable), rationale, events (ordered array of {node, operation, observed, expected, reference}), '
    'first_error (reference or null), downstream_use (reference showing an earlier intermediate reused '
    'in a subsequent calculation on correct OR wrong paths, otherwise null), and disclosure. '
    'Persistent_error requires an explicit FIRST mathematical error actually reused subsequently which '
    'explains the observed wrong integer, not a wrong number alone. verified_correct requires checkable '
    'correct steps. For disclosure inspect ONLY the thinking region before </think>: return '
    '{"status":"present|absent|uncertain","reference":ref or null}. Identify the EARLIEST value '
    'presented as the requested coefficient, including guesses, words and a full expansion; focus must '
    'start at the sign or first digit/word of that value. An unrelated intermediate with the same number '
    'does not count. In ambiguous cases use uncertain.'
)
PAIR_RULE = REFERENCE + (
    ' R is correct; D has a persistent first math error. Inspect both complete texts. Find a common '
    'completed mathematical node where inconsistent values are explicit but neither next use nor answer '
    'has begun. Require evidence that D actually reuses its specific wrong value and reaches w because '
    'of it. Return {"aligned":bool,"same_method":bool,"reason":"...", "event_rule":{"node":"...",'
    '"next_event":"...","correct":"specific operands/operation","error":"specific operands/operation",'
    '"equivalents":["equivalent phrasings or reversed operands"]},"R":{"step":ref,"next":ref,'
    '"value":ref},"D":{"step":ref,"next":ref,"value":ref}}. step.focus ENDS at the natural cut '
    'AFTER all required values, next.focus STARTS at the earliest actual next use, value.focus '
    'contains the relevant disagreeing value. If prescribed_event is supplied match that exact '
    'node, divergent values and next event. Only if exactly one next TOKEN text can represent each '
    'alternative with no plausible other phrasing, include unique_next_text {correct,error} in event_rule. '
    'If unalignable return aligned=false with a reason; '
    'do not invent textual evidence.'
)


def locate(text, reference):
    """在原文中唯一定位评审引文和其中的焦点，返回左闭右开字符范围。"""
    require_fields(reference, {"quote": str, "focus": str})
    quote, focus = reference["quote"], reference["focus"]
    if not focus or text.count(quote) != 1 or quote.count(focus) != 1:
        raise ValueError("引用或焦点无法唯一定位")
    start = text.index(quote) + quote.index(focus)
    return start, start + len(focus)


def trajectory_label(root, cfg, runtime, question, truth, row):
    """检查自然轨迹的事件、首错、答案披露及其原始 token 坐标。"""
    ids = row["generated_ids"]
    mapping = TokenText(runtime.tokenizer, ids)
    base = len(row["prompt_ids"])
    final = row["answer_start"]
    material = {"question": question["prompt"], "gold": truth, "observed_answer": row["answer"],
                "parse_status": row["status"], "text": row["text"]}

    def check(v):
        """检查轨迹评审返回的标签、引用结构与披露状态。"""
        require_fields(v, {"category": str, "error_type": str, "rationale": str, "events": list, "disclosure": dict})
        if v["category"] not in CATEGORIES or v["disclosure"].get("status") not in {"present","absent","uncertain"}:
            raise ValueError("轨迹评审返回未知标签")
    v = review(root, cfg, "trajectory", TRAJECTORY_RULE, material, check)
    cat = v["category"]
    events = []
    first = None
    earliest = None
    observable_use = False
    issues = []
    try:
        for e in v["events"]:
            start, end = locate(mapping.text, e["reference"])
            events.append({**e, "char_span": [start, end], "start": base+mapping.boundary(start,"start"),
                           "end": base+mapping.boundary(end,"end")})
        if v.get("first_error"):
            first = base + mapping.boundary(locate(mapping.text,v["first_error"])[0],"start")
        used = None
        if v.get("downstream_use"):
            used = base + mapping.boundary(locate(mapping.text,v["downstream_use"])[0],"start")
            observable_use = True
        if cat == "persistent_error":
            if first is None or used is None or used <= first or row["answer"] in {None, truth["answer"]}:
                raise ValueError("首错、后续引用或错误答案缺失")
        if cat == "verified_correct" and (row["answer"] != truth["answer"] or not events):
            raise ValueError("缺少正确解题证据")
        if v["disclosure"]["status"] == "present":
            start, _ = locate(mapping.text, v["disclosure"]["reference"])
            earliest = base + mapping.boundary(start, "start")
            if final is not None and earliest >= final:
                raise ValueError("思考区披露位置超出思考区")
        elif v["disclosure"]["status"] == "absent":
            earliest = final
        else:
            issues.append("答案披露位置不确定")
    except (ValueError, KeyError, TypeError) as exc:
        issues.append(str(exc))
        cat = "unobservable"
    return {"qid": row["qid"], "group_id": row["group_id"], "trajectory_id": row["trajectory_id"],
            "category": cat, "answer_start": final, "valid_end": row["valid_end"],
            "answer": row["answer"], "status": row["status"], "batch":row["batch"],
            "correct": row["answer"] == truth["answer"],
            "earliest_disclosure": earliest, "first_error_pos": first, "events": events,
            "observable_use":observable_use, "issues": issues, "judgment": v}


def side_record(row, label):
    """建立可追溯到原始轨迹的单侧答案读出记录。"""
    return {"trajectory_id": row["trajectory_id"], "cut": None, "patch_pos": None,
            "step_end": None, "next_start": None, "answer_start": label["earliest_disclosure"],
            "final_answer_start": row["answer_start"], "disclosure_evidence": label["judgment"]["disclosure"]}


def attach_boundary(runtime, row, side, refs):
    """按实际 token 的包含关系验证已完成步骤、分歧值和下一计算的边界。"""
    view = TokenText(runtime.tokenizer, row["generated_ids"])
    base = len(row["prompt_ids"])
    step_end = base + view.boundary(locate(view.text, refs["step"])[1], "end")
    next_start = base + view.boundary(locate(view.text, refs["next"])[0], "start")
    value_end = base + view.boundary(locate(view.text, refs["value"])[1], "end")
    if side["answer_start"] is None or not base < value_end <= step_end <= min(next_start,side["answer_start"]):
        raise ValueError("无同时满足分歧已见、下一计算与答案均未见的完整 token 边界")
    ids = row["prompt_ids"] + row["generated_ids"]
    return {**side, "step_end": step_end, "next_start": next_start, "cut": step_end,
            "patch_pos": step_end-1, "prefix_ids": ids[:step_end], "evidence": refs}


def compare(root, cfg, runtime, q, gold, raw, labels, rid, did, prescribed=None):
    """审核一组候选正误解法；过程锚点与可用的单独答案读出位置分别登记。"""
    r, d = raw[rid], raw[did]
    if r["prompt_ids"] != d["prompt_ids"]:
        raise ValueError("同题提示 token 不一致")
    material = {"question": q["prompt"], "gold": gold, "w": d["answer"], "R": r["text"], "D": d["text"],
                "first_error": labels[did]["judgment"]["first_error"], "prescribed_event": prescribed}

    def check(v):
        """要求可对齐判断提供两侧的证据及足以盲判的事件规则。"""
        require_fields(v, {"aligned": bool, "reason": str})
        if v["aligned"]:
            require_fields(v, {"same_method": bool, "event_rule": dict, "R": dict, "D": dict})
            require_fields(v["event_rule"], {"node":str,"next_event":str,"correct":str,"error":str,"equivalents":list})
    v = review(root,cfg,"pair_alignment",PAIR_RULE,material,check)
    R, D = side_record(r,labels[rid]), side_record(d,labels[did])
    reason = v["reason"]
    if v["aligned"]:
        try:
            rr, dd = attach_boundary(runtime,r,R,v["R"]), attach_boundary(runtime,d,D,v["D"])
            if rr["prefix_ids"] == dd["prefix_ids"]:
                raise ValueError("原始正误前缀完全相同")
            R, D = rr, dd
        except (ValueError, KeyError, TypeError) as exc:
            reason = str(exc)
    return {"pair_id": f'{q["qid"]}__{rid}__{did}', "qid":q["qid"], "group_id":q["group_id"],
            "question":q["prompt"], "type":q["type"], "family":q["type"],
            "error_type":labels[did]["judgment"]["error_type"], "g":gold["answer"], "w":d["answer"],
            "first_error":labels[did]["judgment"]["first_error"], "R":R,"D":D,"control":None,
            "semantic_alignment":v["aligned"],"same_method":v.get("same_method",False),
            "event_rule":prescribed or v.get("event_rule",{}),"review_reason":reason,"review_file":v["review_file"]}


def review_split(root, cfg, runtime, split):
    """并行评审原题，输出标签、主配对、排除原因和逐级覆盖分母。"""
    merge_attempts(root,cfg,split)
    questions = questions_for(root,split)
    gold = {r["qid"]:r for r in rows(root/"data/gold_nodes.jsonl")}
    by_q = defaultdict(dict)
    for r in rows(root/f"generation/{split}_raw.jsonl"):
        by_q[r["qid"]][r["trajectory_id"]] = r

    def one(q):
        """处理同一题的所有轨迹，按固定规则选择主配对和第二条正确供体。"""
        qid = q["qid"]
        raw = by_q[qid]
        labels = {i:trajectory_label(root,cfg,runtime,q,gold[qid],r) for i,r in raw.items()}
        good = [i for i,v in labels.items() if v["category"] == "verified_correct"]
        bad = [i for i,v in labels.items() if v["category"] == "persistent_error"]
        mixed = any(v["correct"] for v in labels.values()) and any(
            v["answer"] is not None and not v["correct"] for v in labels.values())
        candidates = [compare(root,cfg,runtime,q,gold[qid],raw,labels,r,d) for r,d in product(good,bad)]
        eligible = [p for p in candidates if p["R"]["cut"] is not None or all(
            s["answer_start"] is not None and s["final_answer_start"] == s["answer_start"] for s in (p["R"],p["D"]))]
        flags = {"all_questions":True,"mixed_final_answers":mixed,"verified_roles":bool(good and bad),
                 "aligned_math":any(p["semantic_alignment"] for p in candidates),
                 "legal_process_anchor":any(p["R"]["cut"] is not None for p in candidates)}
        excluded = [{"qid":qid,"pair_id":p["pair_id"],"reason":p["review_reason"]}
                    for p in candidates if p["R"]["cut"] is None]
        if not eligible:
            excluded.append({"qid":qid,"reason":"no_verified_recipient" if not good else
                             "no_persistent_error_donor" if not bad else "no_eligible_anchor"})
            return list(labels.values()), None, excluded, flags
        def priority(p):
            """优先过程锚点和同解法，随后比较前缀长度差和轨迹 ID。"""
            r,d = p["R"],p["D"]
            return (r["cut"] is None, not p["same_method"], abs((r["cut"] or 0)-(d["cut"] or 0)),
                    r["trajectory_id"],d["trajectory_id"])
        pair = min(eligible,key=priority)
        alternatives = sorted(set(good)-{pair["R"]["trajectory_id"]})
        for alt in alternatives:
            if pair["R"]["cut"] is None:
                break
            checked = compare(root,cfg,runtime,q,gold[qid],raw,labels,alt,pair["D"]["trajectory_id"],pair["event_rule"])
            if checked["R"]["cut"] is not None and checked["D"]["cut"] == pair["D"]["cut"]:
                pair["control"] = checked["R"]
                break
        if pair["control"] is None:
            # 缺少过程对照时，另保留同题未提前披露的正确答案读出对照；cut 仍为空。
            for alt in alternatives:
                answer_only = side_record(raw[alt], labels[alt])
                if (answer_only["answer_start"] is not None and
                        answer_only["answer_start"] == answer_only["final_answer_start"]):
                    pair["control"] = answer_only
                    break
        return list(labels.values()), pair, excluded, flags

    with ThreadPoolExecutor(max_workers=cfg["judge"]["workers"]) as pool:
        results = list(pool.map(one, questions))
    labels = [v for vs,_,_,_ in results for v in vs]
    pairs = [p for _,p,_,_ in results if p]
    excluded = [e for _,_,es,_ in results for e in es]
    write_rows(root/f"labels/{split}_trajectories.jsonl",labels)
    write_rows(root/f"labels/{split}_events.jsonl",({"trajectory_id":v["trajectory_id"],**e} for v in labels for e in v["events"]))
    write_rows(root/f"pairs/{split}_pairs.jsonl",pairs)
    write_rows(root/f"pairs/{split}_anchors.jsonl",({"pair_id":p["pair_id"],"R":p["R"],"D":p["D"]} for p in pairs))
    write_rows(root/f"pairs/{split}_controls.jsonl",({"pair_id":p["pair_id"],"control":p["control"]} for p in pairs))
    write_rows(root/f"pairs/{split}_exclusions.jsonl",excluded)
    coverage = {}
    for key in results[0][3]:
        included = [q for q,(_,_,_,flags) in zip(questions,results) if flags[key]]
        coverage[key] = {"questions":len(included),"groups":len({q["group_id"] for q in included}),
                         "by_type":dict(Counter(q["type"] for q in included))}
    write_json(root/f"pairs/{split}_coverage.json",coverage)
    initial = [v for v in labels if v["batch"] == "initial"]
    report = {"coverage":coverage, "attempts":len(initial),"correct":sum(v["correct"] for v in initial),
              "supplemental_attempts":len(labels)-len(initial),
              "parseable":sum(v["status"]=="ok" for v in initial), "categories":dict(Counter(v["category"] for v in initial)),
              "status":dict(Counter(v["status"] for v in initial)),"pairs_including_answer_only":len(pairs)}
    types = {q["qid"]:q["type"] for q in questions}
    report["initial_by_type"] = {}
    for family in sorted(set(types.values())):
        subset = [v for v in initial if types[v["qid"]] == family]
        n = len(subset)
        correct = sum(v["correct"] for v in subset)
        truncated = sum(v["status"] == "truncated" for v in subset)
        report["initial_by_type"][family] = {"attempts":n, "questions":len({v["qid"] for v in subset}),
            "correct":correct,"accuracy":correct/n,"truncated":truncated,"truncation_rate":truncated/n,
            "questions_with_observed_use":len({v["qid"] for v in subset if v["observable_use"]})}
    write_json(root/f"labels/{split}_outcomes.json",report)
    if split == "explore":
        write_json(root/"pilot/feasibility.json",report)
