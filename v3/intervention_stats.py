"""对自由续写与固定后文做配对组等权统计，并生成可追溯的实验图表及中文报告。"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import numpy as np

from storage import atomic_lines, read_json, rows, stable_seed, write_json, write_rows


def rate(n, d):
    """保留原始计数及比例，分母为零时标为空值。"""
    return {"numerator": n, "denominator": d, "rate": n/d if d else None}


def outcomes(items):
    """汇总同题同条件续写的下一事件、最终答案、自纠和不可观察分母。"""
    labels = Counter(r["label"] for r in items)
    answers = Counter(r["answer_class"] for r in items)
    n = len(items)
    changed = [r for r in items if r["label"]=="donor_error"]
    return {"event_counts":dict(labels),"answer_counts":dict(answers),"n":n,
            "donor_error":rate(labels["donor_error"],n),"correct":rate(labels["correct"],n),
            "unobservable":rate(labels["unobservable"],n),"final_w":rate(answers["w"],n),
            "observable_donor_error":rate(labels["donor_error"],n-labels["unobservable"]),
            "corrected_after_donor_error":rate(sum(r["self_corrected"] for r in changed),len(changed))}


def free_questions(labels,split):
    """按受体共用基线并对齐相同种子，计算每题候选与各可用对照的配对概率差。"""
    per_pair = defaultdict(lambda:defaultdict(list))
    for row in labels:
        per_pair[row["pair_id"]][(row["candidate"],row["condition"])].append(row)
    result = []
    for conds in per_pair.values():
        baseline = conds[("shared","baseline")]
        for (candidate,name), data in list(conds.items()):
            if name!="candidate":
                continue
            first = data[0]
            unit = {k:first.get(k) for k in ("qid","pair_id","group_id","retained","family","error_type")}
            treated = outcomes(data)
            targets = [(cond, draws) for (key,cond),draws in conds.items() if key==candidate and cond!="candidate"]
            targets.append(("baseline",baseline))
            for comparison,controls in targets:
                left = sorted(r["seed"] for r in data)
                right = sorted(r["seed"] for r in controls)
                if len(set(left))!=4 or left!=right:
                    raise ValueError(f"对照与候选的四个配对种子不完整：{unit['qid']} {candidate}")
                control = outcomes(controls)
                for metric in ("donor_error","final_w","correct","unobservable","observable_donor_error",
                               "corrected_after_donor_error"):
                    a,b = treated[metric]["rate"],control[metric]["rate"]
                    result.append({**unit,"split":split,"candidate":candidate,"comparison":comparison,
                        "metric":metric,"treated":treated[metric],"control":control[metric],
                        "effect_pp":100*(a-b) if a is not None and b is not None else None})
    return result


def interval(values, seed):
    """按整个独立组有放回重采样，计算组均值的百分位区间。"""
    if len(values)<2:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(values,size=(1000,len(values)),replace=True).mean(axis=1)
    return np.quantile(samples,[.025,.975]).tolist()


def group_effects(per_question,cfg):
    """先在组内等权平均原题，再对独立组等权平均，同时输出全体与保真子集。"""
    by_group = defaultdict(list)
    for r in per_question:
        if r["effect_pp"] is None:
            continue
        for subset in (("all","fidelity_retained") if r["retained"] else ("all",)):
            by_group[(r["split"],subset,r["candidate"],r["comparison"],r["metric"],r["group_id"])].append(r)
    per_group, cells = [],defaultdict(list)
    for (split,subset,c,comp,metric,group), rs in sorted(by_group.items()):
        val = mean(r["effect_pp"] for r in rs)
        entry = dict(split=split,subset=subset,candidate=c,comparison=comp,metric=metric,
                     group_id=group,effect_pp=val,qids=[r["qid"] for r in rs],n_questions=len(rs))
        for side in ("treated","control"):
            entry[side] = rate(sum(r[side]["numerator"] for r in rs),sum(r[side]["denominator"] for r in rs))
        per_group.append(entry)
        cells[split,subset,c,comp,metric].append(entry)
    effects=[]
    for key, groups in sorted(cells.items()):
        split,subset,c,comp,metric = key
        values = [g["effect_pp"] for g in groups]
        row = dict(split=split,subset=subset,candidate=c,comparison=comp,metric=metric,
                   group_equal_effect_pp=mean(values),n_groups=len(values),
                   ci95_pp=interval(values,stable_seed(cfg["seed"],*key)),
                   n_questions=sum(g["n_questions"] for g in groups))
        for side in ("treated","control"):
            row[side] = rate(sum(g[side]["numerator"] for g in groups),sum(g[side]["denominator"] for g in groups))
        effects.append(row)
    return per_group,effects


def fixed_effects(records,split):
    """计算每题固定后文的配对 margin 变化、基线正答的定向翻转及组等权汇总。"""
    cells=defaultdict(dict)
    for r in records:
        cells[r["candidate"],r["qid"]][r["condition"]] = r
    per_q=[]
    for (c,qid),conds in sorted(cells.items()):
        treated=conds["candidate"]
        base=conds["baseline"]
        for name, control in conds.items():
            if name=="candidate":
                continue
            eligible=base["top"]==base["token_g"]
            per_q.append(dict(split=split,candidate=c,qid=qid,group_id=base["group_id"],comparison=name,
                retained=base["retained"],delta_margin=treated["margin"]-control["margin"],
                candidate_margin=treated["margin"],comparator_margin=control["margin"],flip_eligible=eligible,
                flip=eligible and treated["top"]==base["token_w"],control_flip=eligible and control["top"]==base["token_w"],
                other_flip=eligible and treated["top"] not in (base["token_g"],base["token_w"])))
    cells=defaultdict(list)
    for r in per_q:
        for subset in (("all","fidelity_retained") if r["retained"] else ("all",)):
            cells[r["candidate"],r["comparison"],subset].append(r)
    effects=[]
    for (c,comp,subset), qs in sorted(cells.items()):
        groups=defaultdict(list)
        for q in qs:
            groups[q["group_id"]].append(q)
        n=sum(q["flip_eligible"] for q in qs)
        effects.append(dict(candidate=c,comparison=comp,subset=subset,split=split,n_questions=len(qs),
            n_groups=len(groups),group_equal_delta_margin=mean(mean(q["delta_margin"] for q in g) for g in groups.values()),
            directed_flip=rate(sum(q["flip"] for q in qs),n),comparator_directed_flip=rate(sum(q["control_flip"] for q in qs),n),
            other_flip=rate(sum(q["other_flip"] for q in qs),n)))
    return {"per_question":per_q,"effects":effects}


def run_summary(run,split,cfg):
    """为一个划分写入续写分母、逐题逐组主效应及辅助实验 A 的统计。"""
    root=Path(run)
    src=root/"intervention"/split
    target=root/"results"/split
    labels=list(rows(src/"continuation_labels.jsonl"))
    questions={q["qid"]:q for q in rows(root/"data/questions.jsonl")}
    per_q=free_questions(labels,split)
    for q in per_q:
        q["family"]=questions[q["qid"]]["type"]
    per_group,effects=group_effects(per_q,cfg)
    fixed=fixed_effects(rows(src/"fixed_suffix.jsonl"),split)
    cells=defaultdict(list)
    for r in labels:
        cells[r["candidate"],r["condition"]].append(r)
    counts=[dict(candidate=c,condition=name,**outcomes(rs)) for (c,name),rs in sorted(cells.items())]
    coverage=read_json(root/f"pairs/{split}_coverage.json")
    exclusions=list(rows(root/f"pairs/{split}_exclusions.jsonl"))
    fixed_rows=fixed["per_question"]
    for key,records in (("free_intervention",[r for r in labels if r["condition"]=="candidate"]),
                        ("fixed_suffix_intervention",fixed_rows)):
        coverage[key]=dict(questions=len({r["qid"] for r in records}),groups=len({r["group_id"] for r in records}))
    write_json(target/"coverage_through_intervention.json",coverage)
    if split=="test":
        write_json(root/"heldout/coverage.json",coverage)
        write_rows(root/"heldout/excluded_cases.jsonl",exclusions)
    write_json(src/"free_summary.json",dict(split=split,condition_counts=counts,effects=effects))
    write_json(src/"fixed_suffix_summary.json",fixed)
    write_rows(target/"per_question.jsonl",per_q)
    write_rows(target/"per_group.jsonl",per_group)
    write_json(target/"free_effects.json",effects)
    write_json(target/"fixed_effects.json",fixed["effects"])
    for field in ("family","error_type"):
        strata=defaultdict(list)
        for r in per_q:
            strata[r.get(field) or "unspecified"].append(r)
        write_json(target/f"effects_by_{field}.json",{s:group_effects(q,cfg)[1] for s,q in strata.items()})


def example_rows(root,split):
    """按候选选取同种子的指定错误增加、自纠和无改变实例，附原题、双方原文与写入位置。"""
    src=root/"intervention"/split
    pairs={p["pair_id"]:p for p in rows(root/f"pairs/{split}_pairs.jsonl")}
    labels=list(rows(src/"continuation_labels.jsonl"))
    baseline={(r["pair_id"],r["seed"]):r for r in labels if r["condition"]=="baseline"}
    examples={}
    for r in labels:
        if r["condition"]!="candidate":
            continue
        base=baseline[r["pair_id"],r["seed"]]
        category=("self_corrected" if r["label"]=="donor_error" and r["self_corrected"] else
                  "specified_error_added" if r["label"]=="donor_error" and base["label"]!="donor_error" else
                  "unchanged_event" if r["label"]==base["label"] else "other_change")
        examples.setdefault((r["candidate"],category),(r,base))
    ids={(r["pair_id"],r["seed"],r["candidate"],r["condition"]) for pair in examples.values() for r in pair}
    continuations={}
    for r in rows(src/"continuations.jsonl"):
        key=(r["pair_id"],r["seed"],r["candidate"],r["condition"])
        if key in ids:
            continuations[key]=r["text"]
    tids={pairs[r["pair_id"]][s]["trajectory_id"] for r,_ in examples.values() for s in ("R","D")}
    original={r["trajectory_id"]:r["text"] for r in rows(root/f"generation/{split}_raw.jsonl") if r["trajectory_id"] in tids}
    for (c,kind),(r,b) in examples.items():
        p=pairs[r["pair_id"]]
        record=dict(split=split,candidate=c,example_type=kind,qid=p["qid"],pair_id=p["pair_id"],
                    question=p["question"],event_rule=p["event_rule"],seed=r["seed"],patch=r["patch"])
        for s in ("R","D"):
            a=p[s]
            record[s]=dict(trajectory_id=a["trajectory_id"],patch_pos=a["patch_pos"],cut=a["cut"],
                           evidence=a.get("evidence"),original=original[a["trajectory_id"]])
        for name,item in (("baseline",b),("candidate_result",r)):
            record[name]=dict(label=item["label"],evidence=item["evidence"],answer=item["answer"],
                text=continuations[item["pair_id"],item["seed"],item["candidate"],item["condition"]])
        yield record


def figures(root, reports, behavior, effects, groups):
    """使用非交互式绘图库生成四张图，由原始分母、组等权效应和留出结果驱动。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    folder=root/"results/figures"
    folder.mkdir(parents=True,exist_ok=True)
    splits=("explore","test")
    colors=("#30678D","#B5654C")

    def save(fig,name):
        """以适合离线报告的 PNG 格式保存当前图并释放内存。"""
        fig.tight_layout()
        fig.savefig(folder/name,dpi=160,bbox_inches="tight")
        plt.close(fig)

    def empty(ax):
        """在空覆盖图上说明缺少可估计的配对。"""
        ax.text(.5,.5,"No eligible observations",ha="center",va="center",transform=ax.transAxes)

    fig,axs=plt.subplots(1,2,figsize=(13,5))
    cats=sorted(set().union(*(v["categories"] for v in reports.values())))
    stages=list(reports["explore"]["coverage"])
    for i,split in enumerate(splits):
        report=reports[split]
        axs[0].bar(np.arange(len(cats))+(i-.5)*.36,[report["categories"].get(k,0) for k in cats],
                   width=.36,label=f"{split} (n={report['attempts']} attempts)",color=colors[i])
        axs[1].plot(range(len(stages)),[report["coverage"][k]["questions"] for k in stages],
                    marker="o",label=split,color=colors[i])
    axs[0].set_xticks(range(len(cats)),cats,rotation=32,ha="right")
    axs[1].set_xticks(range(len(stages)),stages,rotation=32,ha="right")
    for ax,title in zip(axs,("Natural trajectory categories (attempts)","Pairing and intervention coverage (questions)")):
        ax.set_title(title)
        ax.legend(fontsize=8)
    save(fig,"01_natural_trajectories_and_pairing_coverage.png")

    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,split in zip(axs,splits):
        b=behavior[split]
        tags=[]; values=[]
        for cell in b["next_events"]:
            key="correct" if cell["side"]=="R" else "donor_error"
            n=cell["total"]
            tags.append(f"{cell['side']} {cell['model_mode']}\nN={n}")
            values.append(cell["counts"].get(key,0)/n if n else 0)
        for k,title in (("answer_top_agreement","Answer top-1"),("directed_flip_retention","Flip retained")):
            v=b[k]
            if v["denominator"]:
                tags.append(f"{title}\nN={v['denominator']}")
                values.append(v["rate"])
        if values:
            ax.bar(range(len(values)),values,color="#30678D")
        else:
            empty(ax)
        ax.set_xticks(range(len(tags)),tags,rotation=28,ha="right")
        ax.set_ylim(0,1.05)
        ax.set_ylabel("Fraction")
        ax.set_title(f"{split}: fidelity (pairs={b['n_pairs']})")
    save(fig,"02_next_event_and_answer_fidelity.png")

    fig,axs=plt.subplots(1,2,figsize=(14,7))
    for ax,split in zip(axs,splits):
        row=[r for r in effects if r["split"]==split and r["subset"]=="all" and r["metric"] in ("donor_error","final_w")]
        labels=sorted({(r["candidate"],r["comparison"]) for r in row})
        idx={pair:i for i,pair in enumerate(labels)}
        for metric,color,off in (("donor_error",colors[0],-.13),("final_w",colors[1],.13)):
            subset=[r for r in row if r["metric"]==metric]
            ax.scatter([r["group_equal_effect_pp"] for r in subset],[idx[r["candidate"],r["comparison"]]+off for r in subset],
                       color=color,marker="o" if off<0 else "x",label=metric)
        ax.axvline(0,color="gray",linewidth=.8)
        ax.set_yticks(range(len(labels)),[f"{c}\nvs {comp}" for c,comp in labels],fontsize=7)
        ax.set_xlabel("Group-equal paired difference (percentage points)")
        ax.set_title(split)
        if labels:
            ax.legend(fontsize=8)
        else:
            empty(ax)
    save(fig,"03_next_error_and_final_answer_effects.png")

    fig,axs=plt.subplots(2,1,figsize=(14,6))
    for ax,split in zip(axs,splits):
        rs=[r for r in groups if r["split"]==split and r["subset"]=="all" and r["metric"]=="donor_error" and r["comparison"]=="baseline"]
        cs=sorted({r["candidate"] for r in rs})
        gs=sorted({r["group_id"] for r in rs})
        if rs:
            matrix=np.full((len(cs),len(gs)),np.nan)
            for r in rs:
                matrix[cs.index(r["candidate"]),gs.index(r["group_id"])]=r["effect_pp"]
            im=ax.imshow(matrix,vmin=-100,vmax=100,aspect="auto",cmap="RdBu_r",interpolation="nearest")
            fig.colorbar(im,ax=ax,label="pp")
            step=max(1,(len(gs)+15)//16)
            ax.set_xticks(range(0,len(gs),step),[str(j+1) for j in range(0,len(gs),step)])
            ax.set_xlabel("Independent group (sorted ordinal; IDs in companion JSON)")
            ax.set_yticks(range(len(cs)),cs)
        else:
            empty(ax)
        ax.set_title(f"{split}: donor-error effect by group (groups={len(gs)})")
        write_json(folder/f"04_group_axis_{split}.json",gs)
    save(fig,"04_donor_error_effect_by_group.png")


def run_report(run,cfg):
    """拼接探索与留出结果、写出四张图与图解，明确披露覆盖分母以及可解释范围。"""
    root=Path(run)
    target=root/"results"
    splits=("explore","test")
    effects=[r for s in splits for r in read_json(target/s/"free_effects.json")]
    fixed=[r for s in splits for r in read_json(target/s/"fixed_effects.json")]
    groups=[r for s in splits for r in rows(target/s/"per_group.jsonl")]
    write_rows(target/"per_question.jsonl",(r for s in splits for r in rows(target/s/"per_question.jsonl")))
    write_rows(target/"per_group.jsonl",groups)
    write_json(target/"free_effects.json",effects)
    write_json(target/"fixed_effects.json",fixed)
    write_rows(target/"examples.jsonl",(r for s in splits for r in example_rows(root,s)))
    write_json(target/"breakdowns.json",{s:{key:read_json(target/s/f"effects_by_{key}.json")
               for key in ("family","error_type")} for s in splits})
    reports={s:read_json(root/f"labels/{s}_outcomes.json") for s in splits}
    behavior={s:read_json(root/("validation" if s=="explore" else "heldout")/"behavior.json") for s in splits}
    paragraphs=["# 同题 CoT 的 CLT 特征移植结果\n\n"]
    for s in splits:
        record=reports[s]
        legal=list(rows(root/f"pairs/{s}_pairs.jsonl"))
        applied={r["qid"] for r in rows(root/f"intervention/{s}/continuation_labels.jsonl") if r["condition"]=="candidate"}
        record["coverage"]["ran_free_intervention"]={"questions":len(applied),
            "groups":len({p["group_id"] for p in legal if p["qid"] in applied})}
        all_n=record["coverage"]["all_questions"]["questions"]
        paragraphs.append(f"**{s}** 共 {all_n} 道题，生成 {record['attempts']} 次，最终回答正确 {record['correct']} 次。"
                          f"主实验 B 实际覆盖 {len(applied)} 道题、{record['coverage']['ran_free_intervention']['groups']} 个独立组。\n\n")
    figures(root,reports,behavior,effects,groups)
    paragraphs.extend(["## 主实验 B 的留出结果\n\n",
        "下表为 Qwen3-1.7B 三层 CLT 替换模型中，供体指定错误特征移植相对同一受体无移植时的下一步错误概率差。"
        "每题四次续写全部计入分母，再在独立组间等权平均。所有匹配特征及正确供体比较见 free_effects.json。\n\n"])
    selected=[r for r in effects if r["split"]=="test" and r["subset"]=="all" and r["metric"]=="donor_error" and r["comparison"]=="baseline"]
    if selected:
        paragraphs.append("| 候选层与特征 | 原题 | 独立组 | 候选错误/续写 | 基线错误/续写 | 概率差（百分点） |\n|---|---:|---:|---:|---:|---:|\n")
        for r in selected:
            a,b=r["treated"],r["control"]
            paragraphs.append(f"| {r['candidate']} | {r['n_questions']} | {r['n_groups']} | {a['numerator']}/{a['denominator']} | {b['numerator']}/{b['denominator']} | {r['group_equal_effect_pp']:+.2f} |\n")
        for r in selected:
            name=r["candidate"]
            paired=[v for v in effects if v["split"]=="test" and v["subset"]=="all" and v["metric"]=="donor_error"
                    and v["candidate"]==name and (v["comparison"].startswith("matched.") or v["comparison"]=="correct_donor")]
            gc=[g for g in groups if g["candidate"]==name and g["split"]=="test" and g["subset"]=="all"
                and g["metric"]=="donor_error" and g["comparison"]=="baseline"]
            paragraphs.append(f"\n{name} 在 {sum(g['effect_pp']>0 for g in gc)}/{len(gc)} 个有覆盖的留出组上提高了指定错误概率。")
            if paired:
                detail="，".join(f"{v['comparison']} {v['group_equal_effect_pp']:+.2f}（{v['n_questions']} 题）" for v in paired)
                paragraphs.append(f"在可比题集上，候选相对对照的概率差（百分点）为 {detail}。\n")
            else:
                paragraphs.append("同层匹配特征和第二正确供体均缺少可比题。\n")
    else:
        paragraphs.append("留出组缺少用于估计下一步指定错误概率差的配对或候选。\n")
    paragraphs.append("\n## 辅助实验 A 的留出结果\n\n")
    secondary=[r for r in fixed if r["split"]=="test" and r["subset"]=="all" and r["comparison"]=="baseline"]
    for r in secondary:
        flips=r["directed_flip"]
        paragraphs.append(f"- {r['candidate']} 在 {r['n_groups']} 个组、{r['n_questions']} 题上的组等权 Δm 为 "
                          f"{r['group_equal_delta_margin']:+.3f}；从正确答案翻转到供体错答为 {flips['numerator']}/{flips['denominator']}。\n")
    if not secondary:
        paragraphs.append("留出组缺少适合此读出的配对或候选。\n")
    paragraphs.append("\n## 图表\n\n")
    for img,caption in (
        ("01_natural_trajectories_and_pairing_coverage","图 1　左图按生成尝试统计自然轨迹类别，右图按原题统计逐级覆盖。两图分母分别记录在 labels 下各划分的 outcomes 文件。"),
        ("02_next_event_and_answer_fidelity","图 2　R 与 D 栏表示同侧续写沿用历史数学事件的比例。答案栏给出答案边界首选一致率和合格单 token 配对的定向保留率。每栏注明分母。"),
        ("03_next_error_and_final_answer_effects","图 3　同题同种子下，候选相对各对照导致的下一步指定错误和最终回答 w 的概率差。各点的可比题数和独立组数见 free_effects.json。"),
        ("04_donor_error_effect_by_group","图 4　独立组内原题等权的指定错误概率差，单位为百分点。每个组的原始标识与列号对应关系见 figures 下的 group_axis 文件。")):
        paragraphs.append(f"![{caption}](figures/{img}.png)\n\n{caption}\n\n")
    paragraphs.append("固定后文实验 A 的完整候选、对照、margin 变化和翻转分母见 fixed_effects.json。"
                      "A 的读出只适用于合格的单 token 整数边界。"
                      "事件标签由 DeepSeek 依据预登记计算规则判定。自动评审可能漏判等价表述；逐条证据见 continuation_labels.jsonl，代表性同种子对照见 examples.jsonl。\n")
    atomic_lines(target/"实验结果图解.md",paragraphs)
