# -*- coding: utf-8 -*-
"""86_q38_subtype.py — 阶段B：q38 分类别能否改善

背景
  q38 有 8 个候选，五道口占 64%。之前所有方法都停在 0.6563（=份额基线）。
  85 已证：q38 只用距离就达到 0.6563 → 强可达性主导。

  但仍有希望的地方：q38 的 8 个候选里，
    五道口(2062m/12min) 中关村(3841m/22min) 北京大学(2898m/16min)
    圆明园(3508m/19min) 清河万象汇(5931m/33min) 圣熙8号(3326m/19min)
    上地华联(4931m/26min) 融科资讯中心(2938m/16min)
  距离跨 2-6km，不是单调的「越近越好」—— 五道口最热且最近，
  但如果只是距离，模型应该能完全预测。实际停在份额基线，
  说明有 36% 的人不选五道口，而模型抓不到这批人的特征。

本脚本
  B1  候选细分：把 5 个商场按「商业等级/辐射范围」细分
  B2  距离分层：按距离把候选分成近(≤2.5km)/中(2.5-4km)/远(>4km)
  B3  嵌套 logit（近/中/远 或 业态类型）
  B4  人×类型 / 人×距离层 交互
  B5  对「非五道口」子样本单独建模 —— 检验能否救活那 36%
产出 out/86_q38.md
"""
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()

from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

LOG = D.Log()
LOG("# 阶段B：q38 分类别能否改善\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
OLD = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\数据表征\数据\地点属性_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

DIST_COLS = ["骑行时长_分", "骑行距离_米", "步行时长_分", "步行距离_米",
             "驾车时长_分", "驾车距离_米", "公交时长_分", "公交距离_米", "公交费用_元"]
DIST_OF = OLD.set_index("地点")[DIST_COLS]

# 距离层（用骑行距离）
def dist_band(m):
    if m <= 2500: return "近"
    if m <= 4000: return "中"
    return "远"

BAND_OF = {r["地点"]: dist_band(r["骑行距离_米"]) for _, r in OLD.iterrows()}

# 业态细分（q38 的商场里，按高德分类 + 距离 + 规模再分）
SUB = {
    "五道口": "校园商圈",      # 紧邻学校，学生日常消费
    "中关村": "数码商圈",      # 数码/科技
    "北京大学": "校园",
    "圆明园": "景区",
    "清河万象汇": "大型商场",   # 万象汇，高端
    "圣熙8号": "社区商业",
    "上地华联": "社区商业",
    "融科资讯中心": "商务办公",
}

NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass

ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend = d.five["开销"].astype(str).map(ORD).fillna(2.0).values
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POSC = {c: i for i, c in enumerate(cn)}
def slot(ci): return rh[cl[POSC[ci]]].astype(str).map(SLOT).fillna(0.0).values
h_wd = {a: slot(v) for a, v in WD.items()}
h_we = {a: slot(v) for a, v in WE.items()}
PERS = np.column_stack([
    spend, h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
PN = ["开销", "实习", "学习", "休闲", "社工"]

t = "q38"
sub = V[V["档位"] == t].reset_index(drop=True)
names = list(sub["地点"]); KO = len(names)
ylab = d.y[t].astype(str).values
pos_of = {n: i for i, n in enumerate(names)}
pos = np.array([pos_of.get(v, -1) for v in ylab])
idx = np.where(pos >= 0)[0]; y = pos[idx]

LOG("## q38 候选结构\n")
LOG("| 地点 | 骑行距离 | 距离层 | 业态细分 | 选择人数 |")
LOG("|---|---|---|---|---|")
vc = pd.Series(ylab).value_counts()
for n, m, b, s in zip(names,
                      DIST_OF.reindex(names)["骑行距离_米"].values,
                      [BAND_OF[n] for n in names],
                      [SUB[n] for n in names]):
    LOG(f"| {n} | {m:.0f} | {b} | {s} | {vc.get(n,0)} |")
LOG("")

Zm = np.array(sub[NUM].astype(float).values, dtype=float, copy=True)
med = np.nanmedian(Zm, axis=0); med = np.where(np.isfinite(med), med, 0.0)
na = np.where(~np.isfinite(Zm)); Zm[na] = np.take(med, na[1])
mu = Zm.mean(0); sd = Zm.std(0); sd[sd < 1e-9] = 1.0
Z = (Zm - mu) / sd
Dz = DIST_OF.reindex(names)[DIST_COLS].values.astype(float)
Dz = (Dz - Dz.mean(0)) / (Dz.std(0) + 1e-9)


def run(grp_of, use_dist=True, inter=None, leaves=7, n_round=350, mask=None):
    """grp_of: dict 地点->组名，生成组哑变量。inter: 交互的人变量索引。"""
    gl = sorted(set(grp_of.values()))
    GD = np.zeros((KO, len(gl)))
    for k, n in enumerate(names):
        GD[k, gl.index(grp_of[n])] = 1.0
    base = [Z] + ([Dz] if use_dist else []) + [GD]
    rows = idx if mask is None else idx[mask]
    yy = y if mask is None else y[mask]
    accs = []
    for te, tr in d.folds:
        trm = np.isin(rows, tr); tem = np.isin(rows, te)
        rt = rows[trm]; re_ = rows[tem]
        if len(rt) < 50 or len(re_) < 20:
            continue
        btr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0)]
        bte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0)]
        for B in base:
            btr.append(np.tile(B, (len(rt), 1)))
            bte.append(np.tile(B, (len(re_), 1)))
        for j in (inter or []):
            btr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(GD, (len(rt), 1)))
            bte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(GD, (len(re_), 1)))
        Xtr = np.hstack(btr); Xte = np.hstack(bte)
        yb = np.zeros(len(rt) * KO); yb[np.arange(len(rt)) * KO + yy[trm]] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=leaves,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=n_round)
        pr = bst.predict(Xte).reshape(len(re_), KO).argmax(1)
        accs.append(float((pr == yy[tem]).mean()))
    return float(np.mean(accs)) if accs else np.nan


SHARE = 0.6563
LOG("份额基线 **0.6563**，多数类 0.6415\n")

LOG("## B1/B3 分组方式对比\n")
LOG("| 分组 | 组数 | 准确率 | 相对份额 |")
LOG("|---|---|---|---|")
grps = [
    ("无分组", {n: "全部" for n in names}),
    ("距离层(近/中/远)", BAND_OF),
    ("业态细分(5类)", SUB),
    ("距离层+业态", {n: BAND_OF[n] + "_" + SUB[n] for n in names}),
]
for lb, g in grps:
    a = run(g, use_dist=True)
    LOG(f"| {lb} | {len(set(g.values()))} | {a:.4f} | {a-SHARE:+.4f} |")
LOG("")

LOG("## B4 人×组 交互\n")
LOG("| 分组 | 人变量 | 准确率 | 相对无交互 |")
LOG("|---|---|---|---|")
for lb, g in [("距离层", BAND_OF), ("业态细分", SUB)]:
    a0 = run(g, use_dist=True)
    for j, pn in enumerate(PN):
        a = run(g, use_dist=True, inter=[j])
        LOG(f"| {lb} | {pn} | {a:.4f} | {a-a0:+.4f} |")
LOG("")

# B5 只看非五道口
LOG("## B5 剔除五道口后的子样本（36% 的人在这里）\n")
w = names.index("五道口")
mask = y != w
LOG(f"子样本量：{mask.sum()} / {len(y)}\n")
LOG("| 分组 | 准确率 | 多数类(该子样本) | 差 |")
LOG("|---|---|---|---|")
submaj = float(pd.Series(ylab[idx[mask]]).value_counts(normalize=True).iloc[0])
LOG(f"| 无分组 | {run({n:'全部' for n in names}, mask=mask):.4f} | {submaj:.4f} | "
    f"{run({n:'全部' for n in names}, mask=mask)-submaj:+.4f} |")
for lb, g in [("距离层", BAND_OF), ("业态细分", SUB)]:
    a = run(g, mask=mask)
    LOG(f"| {lb} | {a:.4f} | {submaj:.4f} | {a-submaj:+.4f} |")
LOG("")

LOG.save(E.ppath("86_q38.md"))
print("done")
