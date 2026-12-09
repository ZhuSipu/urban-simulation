# -*- coding: utf-8 -*-
"""
K 折模拟测试集划分：把 2633 条切成 K 份，每份当一次"测试集"
================================================================
和普通 K 折的区别：**每一份都长得像真实测试集** —— 带薄类别、带组合缺口、
在时间轴上成簇。做法是给每折指定它"囤积"的东西：

  1. 认领 1 个刚过线的类别，把其中除 keep 个以外的**全部**搬进这一折
     → 这一折当测试集时，训练集里该类别只剩 keep 个人（薄类，不是整类消失）
  2. 认领 n_cell 个健康二元格，整格搬进这一折
     → 训练集里该格 O=0，凭空多出一个深洞
  3. 剩余名额沿序号成簇抓取，复刻真实缺号的 "成段消失" 形态

关键约束：各折**互不重叠、并集正好是全部 2633 条**。所以 K 份合起来就是原始数据，
可以轮流留一份做测试、其余做训练，遍历一遍取平均。

运行：
    python make_folds.py                 # 默认 K=7（≈376 人/份，贴近真实的 384）
    python make_folds.py --k 10          # 10 折（≈263 人/份）
    python make_folds.py --n-cat 2 --n-cell 3   # 加大每折的压力剂量
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
from make_splits import match_score  # noqa: E402

TARGET_PREFIX = {"38": "38、", "39": "39、", "40": "40、"}


# ------------------------------------------------------------------ 候选池
def _cat_candidates(codes, dims, band="mild"):
    """可以"囤积"的类别：削完会变成新薄类别（原人数 ≥ 阈值）。"""
    cnts = [np.bincount(codes[:, j], minlength=int(dims[j])) for j in range(len(C.FACTORS))]
    out = []
    for j, f in enumerate(C.FACTORS):
        thr = int(C.THIN_THRESHOLD.get(f, 0))
        lo, hi = (max(thr, 15), max(int(thr * 2), 30)) if band == "mild" else \
                 (max(int(thr * 1.5), 40), 160)
        for c in range(int(dims[j])):
            if lo <= cnts[j][c] <= hi:
                out.append((j, c, int(cnts[j][c])))
    return out


def _cell_candidates(codes, dims, lo=8, hi=20, margin_ratio=5.0):
    """可以整格搬走的健康二元格（与 gap 族同一口径）。"""
    cnts = [np.bincount(codes[:, j], minlength=int(dims[j])) for j in range(len(C.FACTORS))]
    n = len(codes)
    out = []
    for lv in C.PAIRS:
        lv = list(lv)
        d = [int(dims[j]) for j in lv]
        counts = np.bincount(C.combo_code(codes[:, lv], d), minlength=d[0] * d[1])
        p0 = np.bincount(codes[:, lv[0]], minlength=d[0]) / n
        p1 = np.bincount(codes[:, lv[1]], minlength=d[1]) / n
        Eind = np.multiply.outer(p0, p1) * n
        for cell in np.flatnonzero((counts >= lo) & (counts <= hi)):
            a, b = divmod(int(cell), d[1])
            if cnts[lv[0]][a] < margin_ratio * counts[cell]:
                continue
            if cnts[lv[1]][b] < margin_ratio * counts[cell]:
                continue
            if abs(counts[cell] - Eind[a, b]) > 3:
                continue
            out.append((tuple(lv), int(cell), int(counts[cell])))
    return out


# ------------------------------------------------------------------ 划分
def build_folds(codes, dims, k=7, n_cat=1, n_cell=2, keep=4, seed=0):
    """返回 assign（长度 n，值 0..k-1）—— 每行属于哪一折。"""
    n = len(codes)
    rng = np.random.default_rng(seed)
    assign = np.full(n, -1, dtype=np.int64)

    sizes = np.full(k, n // k, dtype=np.int64)
    sizes[: n % k] += 1

    cats = _cat_candidates(codes, dims)
    cells = _cell_candidates(codes, dims)
    rng.shuffle(cats)
    rng.shuffle(cells)

    # 折的处理顺序打乱，避免前几折把好候选吃光
    order = list(rng.permutation(k))

    ci = si = 0
    for kk in order:
        # ---- 1) 认领类别：留 keep 个给别的折 ----
        got = 0
        while got < n_cat and ci < len(cats):
            j, c, cnt = cats[ci]
            ci += 1
            rows = np.flatnonzero(codes[:, j] == c)
            rows = rows[assign[rows] < 0]
            if len(rows) <= keep + 1:
                continue
            take = rng.permutation(rows)[keep:]        # 留 keep 人
            if (assign == kk).sum() + len(take) > sizes[kk] * 1.15:
                continue                                # 别把这一折撑爆
            assign[take] = kk
            got += 1

        # ---- 2) 认领整格 ----
        got = 0
        while got < n_cell and si < len(cells):
            lv, cell, cnt = cells[si]
            si += 1
            d = [int(dims[j]) for j in lv]
            rows = np.flatnonzero(C.combo_code(codes[:, lv], d) == cell)
            rows = rows[assign[rows] < 0]
            if len(rows) < max(3, int(0.6 * cnt)):      # 已被前面吃掉太多就换一个
                continue
            if (assign == kk).sum() + len(rows) > sizes[kk] * 1.15:
                continue
            assign[rows] = kk
            got += 1

    # ---- 3) 成簇补足 ----
    for kk in range(k):
        need = int(sizes[kk] - (assign == kk).sum())
        while need > 0:
            free = np.flatnonzero(assign < 0)
            if len(free) == 0:
                break
            start = int(rng.integers(0, len(free)))
            L = int(rng.integers(2, 8))
            pick = free[start:start + min(L, need, len(free) - start)]
            assign[pick] = kk
            need -= len(pick)

    # ---- 4) 兜底：还有剩余就塞给最小的折 ----
    while (assign < 0).any():
        free = np.flatnonzero(assign < 0)
        kk = int(np.argmin([(assign == i).sum() for i in range(k)]))
        assign[free[0]] = kk

    assert (assign >= 0).all(), "有行没被分配"
    return assign


# ------------------------------------------------------------------ 诊断
def fold_signature(codes, dims, labels, te, tr, est_comp, profile,
                   ref_profile, base_counts, df, targets):
    sig = C.split_signature(codes[te], codes[tr], dims, labels, est_comp,
                            base_counts=base_counts)
    gp = pd.concat([C.triple_profile(codes[tr], dims, lv, labels)
                    for lv in C.GAP_TRIPLES], ignore_index=True)
    sig.update(C.gap_match(gp, ref_profile))
    ph, pm = C.emptied_healthy_cells(codes, codes[tr], dims)
    sig["new_pair_holes"] = int(ph)
    sig["new_pair_hole_mass"] = float(pm)
    sig["match_z"] = match_score(sig, profile)
    for t, pref in TARGET_PREFIX.items():
        col = [c for c in df.columns if str(c).startswith(pref)][0]
        s = df.iloc[te][col].astype(str)
        sig[f"q{t}_top_share"] = float(s.value_counts(normalize=True).iloc[0])
    return sig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.DEFAULT_OUT))
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--n-cat", type=int, default=1, help="每折认领几个类别")
    ap.add_argument("--n-cell", type=int, default=2, help="每折认领几个二元格")
    ap.add_argument("--keep", type=int, default=4, help="认领的类别在别的折里留几人")
    ap.add_argument("--seed", type=int, default=20231101)
    args = ap.parse_args()

    out = Path(args.out)
    folds_dir = out / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    df = C.load_raw()
    cb = C.build_codebook(df)
    sid = df["序号"].to_numpy()

    est_path = out / "test_structure_estimate.json"
    if est_path.exists():
        est = json.loads(est_path.read_text(encoding="utf-8"))
        est_comp, profile = est["composition_gap"], est["profile"]
    else:
        est_comp, profile = None, {}
        print("[警告] 没有 test_structure_estimate.json，跳过 d_est/match_z")

    ref_profile = pd.concat([C.triple_profile(cb.codes, cb.dims, lv, cb.labels)
                             for lv in C.GAP_TRIPLES], ignore_index=True)
    base_counts = [np.bincount(cb.codes[:, j], minlength=int(cb.dims[j]))
                   for j in range(len(C.FACTORS))]

    assign = build_folds(cb.codes, cb.dims, k=args.k, n_cat=args.n_cat,
                         n_cell=args.n_cell, keep=args.keep, seed=args.seed)

    # ---- 完整性检查（先验后算，不合规就别往下走）----
    sizes = np.bincount(assign, minlength=args.k)
    assert sizes.sum() == cb.n, "各折人数之和 != 总人数"
    assert len(np.unique(np.column_stack([assign, np.arange(cb.n)]), axis=0)) == cb.n

    rows = []
    for kk in range(args.k):
        te = np.flatnonzero(assign == kk)
        tr = np.flatnonzero(assign != kk)
        name = f"fold{kk:02d}"
        d = folds_dir / name
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"序号": np.sort(sid[te])}).to_csv(d / "test_ids.csv", index=False)
        pd.DataFrame({"序号": np.sort(sid[tr])}).to_csv(d / "train_ids.csv", index=False)

        sig = fold_signature(cb.codes, cb.dims, cb.labels, te, tr, est_comp,
                             profile, ref_profile, base_counts, df, TARGET_PREFIX)
        sig.update({"fold": name, "k": args.k, "n_test": int(len(te)),
                    "n_train": int(len(tr)), "seed": args.seed,
                    "n_cat": args.n_cat, "n_cell": args.n_cell, "keep": args.keep})
        C.save_json({"fold": name, "k": args.k, "params": {
            "n_cat": args.n_cat, "n_cell": args.n_cell, "keep": args.keep,
            "seed": args.seed}, "signature": sig}, d / "meta.json")
        rows.append(sig)

    idx = pd.DataFrame(rows)
    idx.to_csv(folds_dir / "fold_index.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(folds_dir / "fold_index.xlsx") as xw:
        idx.to_excel(xw, sheet_name="各折诊断", index=False)

    cols = [c for c in ["fold", "n_test", "n_absent_cat", "n_lost_cat", "n_new_thin_cat",
                        "new_pair_holes", "unsup_5", "match_z",
                        "q38_top_share", "q39_top_share", "q40_top_share"]
            if c in idx.columns]
    show = idx[cols].copy()
    num = show.select_dtypes("number").columns
    show[num] = show[num].round(3)
    txt = ["# K 折模拟测试集划分\n",
           f"- 总人数 {cb.n}，K = {args.k}，每折 "
           f"{sizes.min()}~{sizes.max()} 人（真实测试集 384 人）",
           f"- 每折认领 {args.n_cat} 个类别（留 {args.keep} 人）+ "
           f"{args.n_cell} 个二元格，其余成簇填充",
           f"- 各折互不重叠，并集 = 全部 {cb.n} 条\n",
           "## 各折诊断\n", C.md_table(show), "",
           "## 怎么读\n",
           "- `n_absent_cat`：这一折里一个人都没有的类别数（测试侧，真实估计 5~15）",
           "- `n_new_thin_cat`：这一折当测试集时，训练集里被削成薄类别的个数",
           "- `new_pair_holes`：训练集里被搬空的健康二元格数（凭空造的洞）",
           "- `unsup_5`：这一折里五因素组合在训练集没出现过的比例（真实约 0.44）",
           "- `match_z`：与真实形态的偏离（越小越像）",
           "- `q38/39/40_top_share`：这一折的目标分布，和全表 0.632/0.271/0.244 对照\n"]
    (folds_dir / "folds.md").write_text("\n".join(txt), encoding="utf-8")

    print(f"[完成] K={args.k} 折 → {folds_dir}")
    print(show.to_string(index=False))
    print(f"\n各折人数：{list(sizes)}  合计 {int(sizes.sum())}")
    print(f"[输出] {folds_dir/'folds.md'}")


if __name__ == "__main__":
    main()
