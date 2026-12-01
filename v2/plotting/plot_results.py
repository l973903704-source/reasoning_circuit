"""从本次运行的报告和配对记录重画六张图。只读取 CPU 上的 JSON/JSONL。"""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
INK, MUTED, GRID = "#193144", "#485f70", "#dce4e8"
BLUE, TEAL, ORANGE = "#35689a", "#167667", "#b45932"
PALETTE = [BLUE, TEAL, ORANGE]
ROLES = {"answer": "答案末位", "operand": "操作数位"}
SPLITS = ("探索组", "留出组")
HEAT = LinearSegmentedColormap.from_list("margin", ["#97502f", "#fffdf7", "#196c89"])


def read(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


def records(path):
    with (RUN / path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def feature_key(selection):
    return selection["layer"], selection["role"], selection["feature"]


def configure_font():
    names = {font.name for font in font_manager.fontManager.ttflist}
    font = next((x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                             "PingFang SC", "WenQuanYi Zen Hei") if x in names), None)
    if font is None:
        raise RuntimeError("Install a Simplified Chinese font such as Noto Sans CJK SC.")
    plt.rcParams.update({"font.family": font, "font.size": 11,
                         "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": False,
                         "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})


def heading(fig, title, description):
    fig.text(0.055, 0.96, title, fontsize=20, weight="bold", va="top")
    fig.text(0.055, 0.887, description, fontsize=11.5, color=MUTED, va="top")


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def accuracy(baseline, heldout):
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6))
    heading(fig, "原模型在三种提示下的答题准确率", "按全词表首选数字计分，每根柱子标出百分比与答对题数 / 原题数。")
    x = np.arange(3)
    for ax, split, report in zip(axes, SPLITS, (baseline, heldout)):
        parts = [report["all"], report["template"]["simple"], report["template"]["nested"]]
        for i, condition in enumerate(("bare", "correct", "wrong")):
            values = [p["full"]["accuracy"][condition] for p in parts]
            for pos, a in zip(x + (i - 1) * 0.265, values):
                ax.bar(pos, a["rate"], width=0.23, color=PALETTE[i])
                ax.text(pos, a["rate"] + 0.018, f"{a['rate']:.1%}\n{a['numerator']}/{a['denominator']}",
                        ha="center", va="bottom", fontsize=9)
        ax.set(title=split, xticks=x, xticklabels=["全部", "简单题", "嵌套题"],
               ylim=(0, 1.19), yticks=np.arange(0, 1.01, 0.25), xlim=(-0.5, 2.5))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
    fig.legend([Patch(color=c) for c in PALETTE], ["仅原题", "正确草稿", "错误草稿"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(top=0.76, bottom=0.16, left=0.065, right=0.98, wspace=0.18)
    save(fig, "01_accuracy")


def retention(reports):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.1))
    heading(fig, "同一道题上的定向翻转，CLT 保留了多少？",
            "一次翻转要求：正确草稿下首选正确数字，换成错误草稿后首选指定错误数字。格内为原题数。")
    cmap = LinearSegmentedColormap.from_list("retention", ["#f4f7f7", "#c4dfda", "#24786c"])
    for ax, split, report in zip(axes, SPLITS, reports):
        pairs = report["pairs"]
        matrix = np.zeros((2, 2), dtype=int)
        for p in pairs:
            matrix[int(not p["original"]["full"]), int(not p["replacement"]["full"])] += 1
        kept = report["paired_flip_retention"]["full"]
        assert (matrix[0, 0], matrix[0].sum()) == (kept["numerator"], kept["denominator"])
        ax.imshow(matrix / len(pairs), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), n in np.ndenumerate(matrix):
            ax.text(j, i, str(n), ha="center", va="center", fontsize=25, weight="bold")
        ax.set(xticks=[0, 1], xticklabels=["有翻转", "无翻转"], xlabel="替换模型",
               yticks=[0, 1], yticklabels=["有翻转", "无翻转"], ylabel="原模型")
        ax.set_title(f"{split}    {kept['numerator']}/{kept['denominator']} = {kept['rate']:.1%}", pad=12)
        ax.tick_params(length=0)
    fig.subplots_adjust(top=0.72, bottom=0.17, left=0.11, right=0.97, wspace=0.43)
    fig.text(0.055, 0.035, "保留率的分母为上排两格之和。左下格统计仅在替换模型中出现翻转的题。", color=MUTED)
    save(fig, "02_flip_retention")


def transplant(reports, candidates):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.5))
    heading(fig, "单个特征移植后，答案偏好改变多少？",
            "横轴为各独立题组等权的平均 Δm。负值表示偏向指定错误数字；每行右侧为实际翻转数 / 移植前答对数。")
    for row, role in enumerate(ROLES):
        keys = [k for k in candidates if k[1] == role]
        # 同位置的探索与留出面板共用横轴范围，以便对照复现情况。
        vals = [case["macro_group_delta_m"] for report in reports for k in keys
                for case in [report[k]["candidate"], *report[k]["controls"].values()]]
        lo, hi = min(0, min(vals)), max(0, max(vals))
        pad = (hi - lo) * 0.10
        for col, (split, report) in enumerate(zip(SPLITS, reports)):
            ax = axes[row, col]
            ax.axvline(0, color=MUTED, lw=1)
            for y, k in enumerate(keys):
                entry = report[k]
                cand, controls = entry["candidate"], list(entry["controls"].values())
                v = cand["macro_group_delta_m"]
                ax.hlines(y, 0, v, color=TEAL, lw=1.2)
                ax.scatter(v, y, s=65, color=TEAL, zorder=3)
                offsets = np.linspace(-0.22, 0.22, len(controls)) if len(controls) > 1 else [0.16]
                for offset, ctrl in zip(offsets, controls):
                    ax.scatter(ctrl["macro_group_delta_m"], y + offset, s=44, marker="D",
                               facecolors="white", edgecolors=MUTED, lw=1.2, zorder=4)
                flip = cand["overall"]["full"]["all"]["to_wrong"]
                ax.text(1.025, y, f"{flip['numerator']}/{flip['denominator']}", va="center",
                        transform=ax.get_yaxis_transform(), fontsize=10)
            labels = [f"F{k[2]}   ({len(report[k]['controls'])})" for k in keys]
            ax.set(yticks=range(len(keys)), yticklabels=labels, ylim=(len(keys)-0.45, -0.55),
                   xlim=(lo-pad, hi+pad))
            ax.set_title(f"{split}  ·  第 21 层{ROLES[role]}", loc="left", pad=8)
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
    handles = [Line2D([], [], marker="o", color=TEAL, ls="none", markersize=8),
               Line2D([], [], marker="D", color=MUTED, markerfacecolor="white", ls="none", markersize=7)]
    fig.legend(handles, ["候选特征", "单个匹配对照"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.05))
    fig.text(0.055, 0.025, "特征编号后括号内为匹配对照数。上下两行的横轴刻度不同，操作数位作了放大。", color=MUTED)
    fig.subplots_adjust(top=0.79, bottom=0.18, left=0.13, right=0.92, hspace=0.50, wspace=0.50)
    save(fig, "03_transplant_controls")


def group_heatmap(report, candidates):
    def group_order(value):
        template, *coeff = value.split("_")
        return (template != "simple", *map(int, coeff))
    groups = sorted(report[candidates[0]]["candidate"]["group"], key=group_order)
    grid = np.array([[report[k]["candidate"]["group"][g]["mean_delta_m"] for g in groups] for k in candidates])
    fig, ax = plt.subplots(figsize=(16, 6.7))
    heading(fig, "单特征效应在 20 个留出题组中的分布",
            "每格是同一系数组合 8 道题的平均 Δm。所有行共用色标；暖色偏向指定错误答案，冷色偏向正确答案。")
    lim = abs(grid).max()
    im = ax.imshow(grid, cmap=HEAT, vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:.2f}" if abs(v) >= 0.005 else ("~0" if v else "0"),
                ha="center", va="center", fontsize=8.8, color="white" if abs(v) > 0.77 * lim else INK)
    n_simple = sum(g.startswith("simple_") for g in groups)
    ax.axvline(n_simple-0.5, color=INK, lw=1.4)
    ax.axhline(2.5, color=INK, lw=0.9)
    ax.set(xticks=range(len(groups)), xticklabels=[g.split("_", 1)[1].replace("_", ",") for g in groups],
           yticks=range(len(candidates)), yticklabels=[f"{ROLES[k[1]]}  F{k[2]}" for k in candidates])
    ax.tick_params(length=0)
    for x, title in [(n_simple/2-0.5, "简单题 · 二元系数组合"),
                     ((len(groups)+n_simple)/2-0.5, "嵌套题 · 三元系数组合")]:
        ax.text(x, 1.04, title, transform=ax.get_xaxis_transform(), ha="center", color=MUTED)
    bar_ax = fig.add_axes([0.35, 0.12, 0.39, 0.024])
    fig.colorbar(im, cax=bar_ax, orientation="horizontal", label="组内平均 Δm")
    fig.text(0.055, 0.025, "横轴按表达式中的系数顺序标注。~0 表示绝对值小于 0.005 的非零均值。", color=MUTED)
    fig.subplots_adjust(top=0.75, bottom=0.24, left=0.145, right=0.975)
    save(fig, "04_group_effects")


def paired_activation(patches, candidates):
    fig, axes = plt.subplots(2, 3, figsize=(13.9, 9.6))
    heading(fig, "同一道题换草稿后，候选特征如何激活？",
            "留出组替换模型的实际供受体值。每点一道原题，对角线上方表示错误草稿激活更强。每个面板的两轴等比例。")
    for ax, k in zip(axes.flat, candidates):
        rows = patches[k]
        peak = max(max(r["a_D"], r["a_R"]) for r in rows) * 1.05
        ax.plot([0, peak], [0, peak], ls="--", color=MUTED, lw=1)
        shifts = []
        for branch, marker, color in [("A", "o", BLUE), ("B", "^", ORANGE)]:
            part = [r for r in rows if r["branch"] == branch]
            ax.scatter([r["a_R"] for r in part], [r["a_D"] for r in part],
                       color=color, s=22, alpha=0.48, marker=marker, edgecolors="none")
            shifts.append(mean(r["a_D"]-r["a_R"] for r in part))
        ax.set(xlim=(-0.035*peak, peak), ylim=(-0.035*peak, peak), aspect="equal")
        ax.set_title(f"{ROLES[k[1]]}  F{k[2]}", fontsize=12, pad=4)
        ax.set_xlabel(f"A {shifts[0]:+.2f}     B {shifts[1]:+.2f}", fontsize=10, labelpad=2)
    handles = [Line2D([], [], marker=m, color=c, ls="none") for m, c in [("o", BLUE), ("^", ORANGE)]]
    fig.legend(handles, ["镜像 A · 正确草稿在编辑位用减号", "镜像 B · 正确草稿在编辑位用加号"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.065, 0.49, "错误草稿激活值", rotation=90, ha="center", va="center")
    fig.text(0.52, 0.115, "正确草稿激活值", ha="center")
    fig.text(0.055, 0.022, "点可能重叠；每个面板均含 A、B 各 80 题。面板下的两个值是各镜像的平均激活差（错误减正确）。", color=MUTED)
    fig.subplots_adjust(top=0.82, bottom=0.195, left=0.10, right=0.98, hspace=0.43, wspace=0.18)
    save(fig, "05_paired_activation")


def reconstruction(rows):
    layers = sorted({r["layer"] for r in rows})
    roles = ["all", "operator", "operand", "answer"]
    lookup = {(r["layer"], r["role"]): r for r in rows}
    grid = np.array([[lookup[l, r]["mse"] / lookup[l, r]["training_mean_mse"] for r in roles] for l in layers])
    fig, ax = plt.subplots(figsize=(10, 5.7))
    heading(fig, "MLP 输出重建误差随层和位置变化", "留出组，格内为 CLT 的 MSE / 同层同位置训练均值的基线 MSE。越小表示相对基线改进越大。")
    ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("mse", ["#dcefe9", "#f9f2dc", "#dc9266"]),
              vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=17, weight="bold")
    counts = [lookup[layers[0], role]["tokens"] for role in roles]
    ax.set(xticks=range(4), xticklabels=[f"{s}\nn = {n:,}" for s, n in
           zip(["全部有效位置", "编辑运算符", "随后操作数", "答案末位"], counts)],
           yticks=range(len(layers)), yticklabels=[f"第 {l} 层" for l in layers])
    ax.tick_params(length=0)
    fig.subplots_adjust(top=0.72, bottom=0.22, left=0.13, right=0.95)
    fig.text(0.055, 0.04, "n 为有效 token 位置数。运算符和操作数只在带草稿的两种条件下定义。", color=MUTED)
    save(fig, "06_reconstruction")


def main():
    configure_font()
    behavior = [read(f"{s}/behavior.json") for s in ("explore", "test")]
    plan = [feature_key(s) for s in read("explore/plan.json")["candidates"]]
    reports = [{feature_key(i["selection"]): i for i in read(f"{s}/transplant_report.json")}
               for s in ("pilot", "test")]
    patches = {}
    for report, s in zip(reports, ("pilot", "test")):
        assert set(report) == set(plan)
        for k in plan:
            layer, role, feature = k
            rows = records(f"{s}/patch_L{layer}_{role}_F{feature}.jsonl")
            groups = Counter(r["group"] for r in rows)
            assert len(rows) == len({r["qid"] for r in rows}) and set(groups.values()) == {8}
            candidate = report[k]["candidate"]
            assert np.isclose(mean(r["delta_m"] for r in rows), candidate["macro_group_delta_m"])
            eligible = [r for r in rows if r["replacement_recipient"]["full"] == r["g"]]
            flip = candidate["overall"]["full"]["all"]["to_wrong"]
            assert (sum(r["after"]["full"] == r["w"] for r in eligible), len(eligible)) == (flip["numerator"], flip["denominator"])
            if s == "test":
                patches[k] = rows
    accuracy(read("baseline/baseline.json"), behavior[1]["original"])
    retention(behavior)
    transplant(reports, plan)
    group_heatmap(reports[1], plan)
    paired_activation(patches, plan)
    reconstruction(read("test/reconstruction.json"))


if __name__ == "__main__":
    main()
