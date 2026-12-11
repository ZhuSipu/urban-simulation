# -*- coding: utf-8 -*-
"""
model_2026-12-11.py  —— 12 维族压缩 + 地点交互版
线上提交得 Batch1 0.4444（40/90）/ Batch2 0.4778（43/90），两批均值 0.4611

版本：2026-12-11。命名用日期而非"最终版"——每换一次模型就新增一个日期文件，
历史版本保留在原处，便于对照回退。

自包含，只依赖 numpy / pandas / scikit-learn。

用法
----
    python model_2026-12-11.py --train                      # 7 折评估
    python model_2026-12-11.py --predict Batch1_Q_Out.xlsx --out pred1.csv
    python model_2026-12-11.py --submit Batch2_Q_Out.xlsx   # 提交并打印分数

与前版 model_2026-12-08 的差别
------------------------------
    前版  79 维人物特征（one-hot 混杂），不含任何地点信息
    本版  12 维族主成分 + 3 维地点交互

    压缩依据（实验 102）：把 79 维按 12 个语义族各自取第 1 主成分。
      院系 15 维 → 1 维，7 折准确率完全不变（−0.0001）
      交通工具 19 维 → 1 维，−0.0017
      时间分配 15 维 → 1 维，−0.0014
      整体 79 维 → 12 维，三档均值 0.3796 → 0.3735（−0.61 pp）

    交互项（实验 103）：对每个候选地点 k 计算「人特征前 4 主成分 · 地点属性前 4 主成分」，
    再按训练集地点份额加权，汇总成 best / avg / cov 三个标量。

    地点属性来源：旧表 46 列 + 新表 202 列，按 10 个语义族各取 2 个主成分 → 20 维。

成绩对照
--------
    版本                      7折均值   Batch1   Batch2   两批均值
    model_2026-12-08 (79维)   0.3796   0.4667   0.4556   0.4611
    model_2026-12-11 (本版)   0.3729   0.4444   0.4778   0.4611

    Batch 每批 90 题，统计误差约 ±5.2 pp，单批差异不足以区分模型优劣。

诚实的结论
----------
    地点交互项**未带来正向增益**。压缩后接入是 −0.06 pp，压缩前接入是 −5.9 pp；
    八次检验（属性解释人气、相似度、交互项、残差加权）全部为负或持平。
    根因：两半样本的地点份额相关系数 0.987–0.999，人气是地点的固定身份属性，
    而属性描述的是"这个地方长什么样"，不是"多少人会去"。

    因此本版的地点表征是**结构占位**：它让模型形式上表达了
    「人群可达范围 × 地点可得性」的选择机制，实际推演仍需依赖
    「份额 × 属性」两层结构。详见 experiment/2026-12-09_地点表征研究/README.md。

已知的输入陷阱
--------------
    1. 院系 one-hot 的列名是 院0..院N，N 取决于**该文件里有多少个院系**。
       Batch2 只有 8 个院系、Batch1 有 15 个，直接复用会导致列错位。
       本脚本固定用训练集的 top15 院系顺序重建，并丢弃训练集没有的列。
    2. Batch 文件没有"序号"列，只有 QID；需要补一列后走同一套特征构建。
    3. 网站选项顺序与训练数据标签顺序不同，必须按 SCHEMA 映射成序号。
"""
import argparse
import json
import os
import sys
import urllib.request
import uuid
from http.cookiejar import CookieJar

# 数据根目录。问卷原件与中间产物体积较大，不随仓库分发，默认放在仓库的上一级；
# 换机器时设置环境变量 URBAN_DATA_ROOT 指向那份数据目录即可。
#   ROOT 下应有：Data_Out/  重新尝试/01_数据/  切割测试集/  北京五环数据/
_HERE = os.path.dirname(os.path.abspath(__file__))          # .../experiment/scripts
_REPO = os.path.dirname(os.path.dirname(_HERE))             # 仓库根
ROOT = os.environ.get("URBAN_DATA_ROOT", os.path.dirname(_REPO))

# 本机没有全局安装 sklearn，依赖放在数据目录的 力大砖飞/_env/pylibs 下。
# 必须在 import numpy 之前把该目录插到最前面，否则系统自带的 numpy
# 会和 pylibs 里的 scipy/sklearn 版本冲突。
_LIBS = os.path.join(ROOT, "力大砖飞", "_env", "pylibs")
if os.path.isdir(_LIBS) and _LIBS not in sys.path:
    sys.path.insert(0, _LIBS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

# ---------------------------------------------------------------- 配置
# 网站给出的选项顺序（来自 /api/state 的 schemas.city），序号从 1 开始
SCHEMA = {
    "q38": ["北京大学", "清河万象汇", "融科资讯中心", "上地华联",
            "圣熙8号", "五道口", "圆明园", "中关村", "其他"],
    "q39": ["奥林匹克森林公园", "南锣鼓巷", "什刹海", "世纪金源",
            "苏州桥片区", "万柳片区", "西直门凯德Mall", "香山",
            "颐和园", "知春路片区", "其他"],
    "q40": ["故宫", "国贸", "三里屯", "王府井", "望京", "西单", "其他"],
}
BANDS = ["q38", "q39", "q40"]

# 三档的模型超参（与前版一致；q40 的 depth=10 是唯一经超参搜索验证的配置）
PARAMS = {
    "q38": dict(n_estimators=500, max_depth=8, min_samples_leaf=5),
    "q39": dict(n_estimators=500, max_depth=8, min_samples_leaf=5),
    "q40": dict(n_estimators=500, max_depth=10, min_samples_leaf=5),
}
SEED = 0

# 12 个语义族。每族取第 1 主成分。
GROUPS = {
    "性别年龄": ["女", "年龄", "年级", "本科生"],
    "交通工具": ["有自行车", "有电动车", "无交具", "地铁0", "地铁1", "地铁2",
                 "地铁3", "自行车0", "自行车1", "自行车2", "自行车3",
                 "步行0", "步行1", "步行2", "步行3", "不适用0", "不适用1",
                 "不适用2", "不适用3"],
    "共享单车": ["共享经常", "共享从不"],
    "开销": ["开销"],
    "时间分配": ["W期0", "W期1", "W期2", "W期3", "W期4", "W期5",
                 "E期0", "E期1", "E期2", "E期3", "E期4", "E期5",
                 "工作日总时长", "休息日总时长", "自由时间差"],
    "校外比例": ["校外购物", "校外就医", "校外自习", "校外锻炼"],
    "活动时长": ["活动时长0", "活动时长1", "活动时长2", "活动时长3"],
    "单次消费": ["单次消费0", "单次消费1", "单次消费2"],
    "单程时长": ["单程时长0", "单程时长1", "单程时长2", "单程时长3"],
    "可接受时长": ["可接受时长0", "可接受时长1", "可接受时长2", "可接受时长3"],
    "住宿地点": ["住紫荆", "住双清", "住南区", "住校外"],
    "院系": [f"院{i}" for i in range(15)],
}

# 地点属性的语义族规则。顺序有意义：先匹配先生效。
PLACE_RULES = [
    ("可达性", ["骑行时长", "骑行距离", "步行时长", "步行距离", "公交时长",
                "公交距离", "公交费用", "驾车时长", "驾车距离", "行程",
                "SUB_最近站距离"]),
    ("交通接驳", ["SUB_"]),
    ("容量供给", ["容量", "占地面积", "面积_公顷", "商户数", "同类竞品",
                  "双覆盖", "POI23_总数", "POI23_学生可用量", "POI23_A_",
                  "POI23_B_", "POI23_C_", "POI23_D_", "面数", "站数", "线路数",
                  "有效数", "有效像元", "栅格覆盖", "面积"]),
    ("价格消费", ["价格", "消费", "门票", "平价", "费用"]),
    ("口碑质量", ["评分", "评论", "星级", "天际线"]),
    ("业态结构", ["POI23_", "DP23_文娱", "DP23_零售", "DP23_餐饮"]),
    ("用地功能", ["AOI_"]),
    ("就业强度", ["WORK_"]),
    ("建成环境", ["BD_", "RD_", "NL_"]),
]

# 数据文件路径（均相对 ROOT，见文件顶部）
P_RAW = os.path.join(ROOT, "Data_Out", "Raw_Out.xlsx")
P_PLACE_OLD = os.path.join(ROOT, "数据表征", "数据", "地点属性_最终版.csv")
P_PLACE_NEW = os.path.join(
    ROOT, "北京五环数据", "03_输出结果", "地点属性_地点表征补充_最终版.csv")
D_CHOICE = os.path.join(ROOT, "重新尝试", "01_数据", "选择集与折")
D_FOLDS = os.path.join(ROOT, "切割测试集", "outputs", "folds")

API_BASE = "https://ergoresearch.cn/aum2026/api/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


# ---------------------------------------------------------------- 人物特征
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0,
        "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
AGE = {"17-18": 0, "19-20": 1, "21-22": 2, "23-24": 3, "24岁以上": 4}
GRADE = {"大一": 0, "大二": 1, "大三": 2, "大四": 3}
SPEND = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
         "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}


def build_human_features(df, dept_order=None):
    """Q1–Q21 → 79 维数值特征（与 model_2026-12-08 完全一致）。

    参数
    ----
    df          : 含问卷原始列的表，必须有「序号」（或调用方先补）
    dept_order  : 院系 one-hot 的顺序。**必须传训练集的那份**，
                  否则不同 Batch 之间会列错位。

    返回 DataFrame(index=序号)
    """
    out = pd.DataFrame({"序号": df["序号"]})

    def cols(pref):
        return [c for c in df.columns if str(c).startswith(pref)]

    # Q1 性别 / Q2 年龄 / Q5 年级
    out["女"] = (df[cols("1、")[0]].astype(str) == "女").astype(float)
    out["年龄"] = df[cols("2、")[0]].astype(str).map(AGE).fillna(1.0)
    out["年级"] = df[cols("5、")[0]].astype(str).map(GRADE).fillna(4.0)
    out["本科生"] = (out["年级"] < 4).astype(float)

    # Q7 交通工具 / Q8 共享单车 / Q9 月开销
    s = df[cols("7、")[0]].astype(str)
    out["有自行车"] = s.str.contains("自行车").astype(float)
    out["有电动车"] = s.str.contains("电动").astype(float)
    out["无交具"] = s.str.contains("都没有").astype(float)
    ss = df[cols("8、")[0]].astype(str)
    out["共享经常"] = (ss == "经常使用").astype(float)
    out["共享从不"] = (ss == "从不使用").astype(float)
    out["开销"] = df[cols("9、")[0]].astype(str).map(SPEND).fillna(2.0)

    # Q10/Q11 工作日与休息日的时间分配（各 6 类）
    for pref, tag in [("10、", "W"), ("11、", "E")]:
        for i, c in enumerate(cols(pref)):
            out[f"{tag}期{i}"] = np.asarray(
                df[c].astype(str).map(SLOT).fillna(0.0), dtype=float)
    wc = [c for c in out.columns if c.startswith("W期")]
    ec = [c for c in out.columns if c.startswith("E期")]
    out["工作日总时长"] = out[wc].sum(axis=1)
    out["休息日总时长"] = out[ec].sum(axis=1)
    out["自由时间差"] = out["休息日总时长"] - out["工作日总时长"]

    # Q13–Q16 校外活动比例（取"校外"那一列）
    for pref, name in [("13、", "校外购物"), ("14、", "校外就医"),
                       ("15、", "校外自习"), ("16、", "校外锻炼")]:
        cs = cols(pref)
        if len(cs) >= 2:
            out[name] = pd.to_numeric(df[cs[-1]], errors="coerce") \
                .fillna(0.0).astype(float)
        elif len(cs) == 1:
            out[name] = 100.0 - pd.to_numeric(df[cs[0]], errors="coerce") \
                .fillna(50.0).astype(float)

    # Q17–Q21 活动时长 / 单次消费 / 单程时长 / 可接受时长
    for pref, name in [("17、", "活动时长"), ("18、", "单次消费"),
                       ("20、", "单程时长"), ("21、", "可接受时长")]:
        for i, c in enumerate(cols(pref)):
            out[f"{name}{i}"] = pd.to_numeric(df[c], errors="coerce") \
                .fillna(0.0).astype(float)

    # Q19 交通方式
    for i, c in enumerate(cols("19、")):
        s = df[c].astype(str)
        out[f"地铁{i}"] = s.str.contains("地铁").astype(float)
        out[f"自行车{i}"] = s.str.contains("自行车").astype(float)
        out[f"步行{i}"] = s.str.contains("步行").astype(float)
        out[f"不适用{i}"] = s.str.contains("不适用").astype(float)

    # Q6 居住地
    s = df[cols("6、")[0]].astype(str)
    out["住紫荆"] = s.str.contains("紫荆").astype(float)
    out["住双清"] = s.str.contains("双清").astype(float)
    out["住南区"] = s.str.contains("南区").astype(float)
    out["住校外"] = (~s.str.contains("紫荆|双清|南区|公寓|号楼|宿舍")).astype(float)

    # Q3 院系 one-hot：顺序由 dept_order 固定
    dept = df[cols("3、")[0]].astype(str)
    if dept_order is None:
        dept_order = dept.value_counts().head(15).index
    for i, d in enumerate(dept_order):
        out[f"院{i}"] = (dept == d).astype(float)

    return out.set_index("序号")


# ---------------------------------------------------------------- 地点属性
def place_family(col):
    for fam, kws in PLACE_RULES:
        for kw in kws:
            if kw in col:
                return fam
    return "其他"


def load_place_attrs():
    """旧表 46 列 + 新表 202 列合并 → 按 10 个语义族各取 2 个主成分 → 20 维。

    返回 DataFrame(index=地点名)，数值已标准化。
    """
    o = pd.read_csv(P_PLACE_OLD, index_col=0)
    n = pd.read_csv(P_PLACE_NEW, index_col=0)
    for d in (o, n):
        d.drop(columns=[c for c in ("档位", "类型", "落位方式") if c in d.columns],
               inplace=True, errors="ignore")
    # 同名列加前缀，避免 concat 时被覆盖
    o.columns = [c if c not in n.columns else f"OLD_{c}" for c in o.columns]
    idx = [p for p in n.index if p in o.index]
    wide = pd.concat([o.reindex(idx), n.reindex(idx)], axis=1)
    wide = wide.apply(pd.to_numeric, errors="coerce")
    # 只保留信息量足够的列
    keep = [c for c in wide.columns
            if wide[c].notna().sum() >= 20 and wide[c].nunique() >= 3
            and wide[c].std() > 1e-9]
    wide = wide[keep].fillna(wide[keep].median())

    fam = {}
    for c in wide.columns:
        fam.setdefault(place_family(c), []).append(c)

    out = {}
    for k in sorted(fam):
        cs = fam[k]
        X = wide[cs].values.astype(float)
        Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(Xz, full_matrices=False)
        for j in range(min(2, len(S))):
            out[f"{k}_PC{j + 1}"] = U[:, j] * S[j]
    Z = pd.DataFrame(out, index=wide.index)
    return (Z - Z.mean()) / Z.std().replace(0, 1)


# ---------------------------------------------------------------- 族压缩
class FamilyCompressor:
    """79 维 → 12 族主成分。fit 只在训练集上做，transform 可作用于任何数据。"""

    def __init__(self):
        self.fits = {}

    def fit(self, H):
        for g, cs in GROUPS.items():
            cs = [c for c in cs if c in H.columns]
            mu, sd = H[cs].mean(), H[cs].std().replace(0, 1)
            Z = ((H[cs] - mu) / sd).fillna(0).values
            self.fits[g] = (cs, mu, sd,
                            PCA(n_components=1, random_state=SEED).fit(Z))
        return self

    def transform(self, H):
        cols = {}
        for g, (cs, mu, sd, pca) in self.fits.items():
            # 外来数据可能缺某些列（如 Batch2 院系少），缺的补 0
            X = pd.DataFrame(0.0, index=H.index, columns=cs)
            for c in cs:
                if c in H.columns:
                    X[c] = H[c]
            Z = ((X - mu) / sd).fillna(0).values
            cols[g] = pca.transform(Z)[:, 0]
        return pd.DataFrame(cols, index=H.index)


# ---------------------------------------------------------------- 单档模型
class BandModel:
    """12 维人特征 + 3 维地点交互 → 随机森林"""

    def __init__(self, q):
        self.q = q
        self.params = PARAMS[q]

    def _mk(self):
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **self.params)

    def fit(self, H_train, y, place):
        plist = list(dict.fromkeys(y))
        P = place.reindex(plist).fillna(0).values
        # 只有具名地点有属性；「不出门」「其他」补 0
        self.mask = np.array([p in place.index for p in plist], dtype=float)

        self.comp = FamilyCompressor().fit(H_train)
        Xc = self.comp.transform(H_train).values
        # 族主成分再按本档训练折标准化，与旧模型的全量标准化口径一致
        self.fc_mu, self.fc_sd = Xc.mean(0), Xc.std(0) + 1e-9
        Xc = (Xc - self.fc_mu) / self.fc_sd

        self.pc_place = PCA(n_components=min(4, P.shape[1]),
                            random_state=SEED).fit(P)
        P4 = self.pc_place.transform(P)
        self.P4 = (P4 - P4.mean(0)) / (P4.std(0) + 1e-9)

        self.hp = PCA(n_components=4, random_state=SEED).fit(Xc)
        hpv = self.hp.transform(Xc)
        self.hp_mu, self.hp_sd = hpv.mean(0), hpv.std(0) + 1e-9

        vc = pd.Series(y.values).value_counts(normalize=True)
        w = np.array([vc.get(p, 0.0) for p in plist])
        self.w = w / (w.sum() + 1e-9)

        X2 = self._interact(Xc)
        self.rf = self._mk().fit(X2, y.values)
        self.plist = plist

    def _interact(self, Xc):
        hpp = (self.hp.transform(Xc) - self.hp_mu) / self.hp_sd
        fit_k = np.einsum("ni,ki->nk", hpp, self.P4)
        best = fit_k.max(1, keepdims=True)
        avg = (fit_k * (self.w * self.mask)[None, :]).sum(1, keepdims=True)
        cov = ((fit_k - fit_k.mean(1, keepdims=True))
               * (self.w * self.mask)[None, :]).sum(1, keepdims=True)
        return np.column_stack([Xc, best, avg, cov])

    def predict(self, H_new):
        Xc = self.comp.transform(H_new).values
        Xc = (Xc - self.fc_mu) / self.fc_sd
        return self.rf.predict(self._interact(Xc))


# ---------------------------------------------------------------- 数据
def load_people():
    return pd.read_excel(P_RAW)


def load_choice():
    """历史 2633 份的 (序号, 档, 标签)"""
    return pd.read_csv(os.path.join(D_CHOICE, "选择集_原始重建.csv"))


def load_folds():
    """返回 [(test_ids, train_ids), ...]"""
    folds = []
    for fd in sorted(os.listdir(D_FOLDS)):
        p = os.path.join(D_FOLDS, fd)
        if not (fd.startswith("fold") and os.path.isdir(p)):
            continue
        te = pd.read_csv(os.path.join(p, "test_ids.csv"))["序号"].values
        tr = pd.read_csv(os.path.join(p, "train_ids.csv"))["序号"].values
        folds.append((te, tr))
    return folds


def band_xy(cs, H, q, dept_order):
    sub = cs[cs["档"] == q]
    ids = sub["序号"].values
    X = H.loc[ids]
    y = pd.Series(sub["标签"].astype(str).values, index=ids)
    return X, y


# ---------------------------------------------------------------- 评估
def evaluate():
    cs = load_choice()
    raw = load_people()
    dept_order = raw[[c for c in raw.columns if str(c).startswith("3、")][0]] \
        .astype(str).value_counts().head(15).index
    H = build_human_features(raw, dept_order)
    place = load_place_attrs()
    folds = load_folds()

    print(f"历史 {cs['序号'].nunique()} 人 ｜ {len(place)} 个地点 ｜ {len(folds)} 折\n")
    print(f"{'档':<6}{'准确率':>10}{'份额基线':>12}{'净增益':>10}{'赢基线折数':>12}")
    print("-" * 52)

    means = []
    for q in BANDS:
        X, y = band_xy(cs, H, q, dept_order)
        accs, bases, wins = [], [], 0
        for te, tr in folds:
            m = BandModel(q)
            m.fit(H.loc[tr], y.loc[tr], place)
            pred = m.predict(H.loc[te])
            a = float((pred == y.loc[te].values).mean())
            # 基线：训练折最热门的地点
            b = float(pd.Series(y.loc[tr]).value_counts(normalize=True).iloc[0])
            accs.append(a)
            bases.append(b)
            wins += int(a > b)
        am, bm = float(np.mean(accs)), float(np.mean(bases))
        means.append(am)
        print(f"{q:<6}{am:>10.4f}{bm:>12.4f}{am - bm:>+10.4f}"
              f"{wins:>7}/{len(folds)}")
    print("-" * 52)
    print(f"{'均值':<6}{np.mean(means):>10.4f}")


# ---------------------------------------------------------------- 预测
def predict_file(path):
    cs = load_choice()
    raw = load_people()
    dept_order = raw[[c for c in raw.columns if str(c).startswith("3、")][0]] \
        .astype(str).value_counts().head(15).index
    H = build_human_features(raw, dept_order)
    place = load_place_attrs()

    new = pd.read_excel(path).copy()
    if "序号" not in new.columns:
        new.insert(0, "序号", np.arange(1, len(new) + 1))
    Hn = build_human_features(new, dept_order)

    answers = []
    for q in BANDS:
        X, y = band_xy(cs, H, q, dept_order)
        m = BandModel(q)
        m.fit(X, y, place)
        pred = m.predict(Hn)
        answers.append(pred)

    rows = []
    for i in range(len(new)):
        row = []
        for q, pred in zip(BANDS, answers):
            p = str(pred[i])
            lst = SCHEMA[q]
            row.append(lst.index(p) + 1 if p in lst else len(lst))
        rows.append(row)
    return rows, new


# ---------------------------------------------------------------- 提交
def api(path, method="GET", body=None, cookie=None):
    hdr = {"User-Agent": UA, "Origin": "https://ergoresearch.cn",
           "Referer": "https://ergoresearch.cn/aum2026/"}
    if body is not None:
        hdr["Content-Type"] = "application/json"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API_BASE + path, data=data,
                                 headers=hdr, method=method)
    if cookie:
        req.add_header("Cookie", cookie)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode()), r.headers.get_all("Set-Cookie")


def submit(rows, batch, name, password):
    _, ck = api("team/login", "POST", {"name": name, "password": password})
    cookie = None
    for c in ck or []:
        if "aum2026_team=" in c:
            cookie = c.split(";")[0]
    if cookie is None:
        raise RuntimeError("登录失败：没有拿到会话 cookie")
    # batch1 的 keyVersion 是 3，batch2/3 是 1
    kv = {1: 3}.get(batch, 1)
    res, _ = api(f"submissions?track=city&batch={batch}", "POST",
                 {"id": str(uuid.uuid4()), "answers": rows, "keyVersion": kv},
                 cookie)
    return res


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="7 折评估")
    ap.add_argument("--predict", metavar="XLSX", help="对一份输入表出预测")
    ap.add_argument("--out", metavar="CSV", help="预测写到哪里")
    ap.add_argument("--submit", metavar="XLSX", help="出预测并提交")
    ap.add_argument("--batch", type=int, help="提交到第几批")
    ap.add_argument("--name", default="AAA")
    ap.add_argument("--password", default="citysimu")
    a = ap.parse_args()

    if a.train:
        evaluate()
    elif a.predict:
        rows, new = predict_file(a.predict)
        out = a.out or "pred.csv"
        pd.DataFrame(rows, columns=BANDS).to_csv(out, index=False,
                                                 encoding="utf-8-sig")
        print(f"{len(rows)} 人的预测已写入 {out}")
    elif a.submit:
        rows, new = predict_file(a.submit)
        b = a.batch or 1
        res = submit(rows, b, a.name, a.password)
        s = res.get("submission", {}).get("score", {})
        print(f"Batch{b} 提交成功")
        print(f"  accuracy {s.get('accuracy', 0):.4f} "
              f"({s.get('correct')}/{s.get('total')})")
        print(f"  f1       {s.get('f1', 0):.4f}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
