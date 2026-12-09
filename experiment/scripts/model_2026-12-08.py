# -*- coding: utf-8 -*-
"""
model_2026-12-08.py  —— 线上提交得 0.4667 / 0.4556 的那套模型（Batch1 / Batch2）

版本：2026-12-08。命名用日期而非"最终版"——每换一次模型就新增一个日期文件，
历史版本保留在原处，便于对照回退。

自包含，只依赖 numpy / pandas / scikit-learn。

用法
----
    python model_2026-12-08.py --train                  # 在历史 2633 份上做 7 折评估
    python model_2026-12-08.py --predict Batch1_Q_Out.xlsx --out pred_batch1.csv
    python model_2026-12-08.py --submit Batch2_Q_Out.xlsx   # 直接提交并打印分数

模型构成
--------
    输入   Q1–Q21 的 79 维数值特征（见 build_human_features）
    模型   随机森林多分类，三个距离档各自独立一个模型
    参数   q38: max_depth=8, min_samples_leaf=5
           q39: max_depth=8, min_samples_leaf=5
           q40: max_depth=10, min_samples_leaf=5     ← 唯一经过搜索验证的档位
    输出   每个档取 argmax，映射成网站 schema 的选项序号（从 1 开始）

为什么 q40 用 depth=10
----------------------
    在 7 折上做过 9 组超参搜索（脚本 57）。q40 的 depth=10 + leaf=5 是唯一
    在全部 7 折上都优于基线的配置（净增益 +0.0255，折一致率 100%）。
    q38 / q39 的任何改动都未超过"猜众数"，因此保持保守配置。

已知的输入陷阱
--------------
    1. 院系 one-hot 的列名是 院0..院N，N 取决于**该文件里有多少个院系**。
       Batch2 只有 8 个院系、Batch1 有 15 个，直接复用会导致列错位。
       本脚本固定用训练集的 top15 院系顺序重建，并丢弃训练集没有的列。
    2. Batch 文件没有"序号"列，只有 QID；需要重命名后走同一套特征构建。
    3. 网站选项顺序与训练数据标签顺序不同，必须按 SCHEMA 映射成序号。
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid

# 数据根目录。问卷原件与中间产物体积较大，不随仓库分发，默认放在仓库的上一级；
# 换机器时设置环境变量 URBAN_DATA_ROOT 指向那份数据目录即可。
#   ROOT 下应有：Data_Out/  重新尝试/01_数据/  切割测试集/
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

# 三档的模型超参
PARAMS = {
    "q38": dict(n_estimators=500, max_depth=8, min_samples_leaf=5),
    "q39": dict(n_estimators=500, max_depth=8, min_samples_leaf=5),
    "q40": dict(n_estimators=500, max_depth=10, min_samples_leaf=5),
}
SEED = 0

# 数据文件路径（均相对 ROOT，见文件顶部）
P_CLEAN = os.path.join(ROOT, "Data_Out", "Clean_Final.xlsx")
P_RAW = os.path.join(ROOT, "Data_Out", "Raw_Out.xlsx")
D_CHOICE = os.path.join(ROOT, "重新尝试", "01_数据", "选择集与折")
D_FOLDS = os.path.join(ROOT, "切割测试集", "outputs", "folds")

API_BASE = "https://ergoresearch.cn/aum2026/api/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


# ---------------------------------------------------------------- 特征
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0,
        "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
AGE = {"17-18": 0, "19-20": 1, "21-22": 2, "23-24": 3, "24岁以上": 4}
GRADE = {"大一": 0, "大二": 1, "大三": 2, "大四": 3}
SPEND = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
         "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}


def build_human_features(df, dept_order=None):
    """Q1–Q21 → 79 维数值特征。

    参数
    ----
    df          : 含问卷原始列的表，必须有「序号」（或调用方先重命名）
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


# ---------------------------------------------------------------- 数据
def load_choice():
    """历史 2633 份的 (序号, 档, 标签)"""
    return pd.read_csv(os.path.join(D_CHOICE, "选择集_原始重建.csv"))


def load_folds():
    folds = []
    for fd in sorted(os.listdir(D_FOLDS)):
        p = os.path.join(D_FOLDS, fd)
        if not (fd.startswith("fold") and os.path.isdir(p)):
            continue
        te = pd.read_csv(os.path.join(p, "test_ids.csv"))["序号"].values
        tr = pd.read_csv(os.path.join(p, "train_ids.csv"))["序号"].values
        folds.append((te, tr))
    return folds


def get_band_xy(cs, H, q, dept_order):
    d = cs[cs["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    mu, sd = X.mean(), X.std().replace(0, 1)
    Xz = ((X - mu) / sd).fillna(0).values
    return Xz, y, ids, mu, sd, list(X.columns)


def rf_model(q):
    p = PARAMS[q]
    return RandomForestClassifier(random_state=SEED, n_jobs=1, **p)


# ---------------------------------------------------------------- 评估
def evaluate(cs, H, dept_order, folds):
    """7 折外：模型准确率 vs 份额基线"""
    rows = []
    for q in BANDS:
        X, y, ids, _, _, _ = get_band_xy(cs, H, q, dept_order)
        accs, bases = [], []
        for te, tr in folds:
            mt, me = np.isin(ids, tr), np.isin(ids, te)
            if mt.sum() == 0 or me.sum() == 0:
                continue
            vc = pd.Series(y[mt]).value_counts()
            bases.append(float((y[me] == vc.index[0]).mean()))
            m = rf_model(q)
            m.fit(X[mt], y[mt])
            accs.append(float((m.predict(X[me]) == y[me]).mean()))
        rows.append(dict(band=q, acc=float(np.mean(accs)),
                         base=float(np.mean(bases)),
                         lift=float(np.mean(accs) - np.mean(bases)),
                         n_pos=int(np.mean(accs) > np.mean(bases))
                         if False else int(sum(a > b for a, b in
                                               zip(accs, bases)))))
        print(f"{q}: 模型 {np.mean(accs):.4f} | 基线 {np.mean(bases):.4f} "
              f"| 净增益 {np.mean(accs)-np.mean(bases):+.4f} "
              f"| 优于基线的折 {rows[-1]['n_pos']}/{len(accs)}")
    mean_acc = float(np.mean([r["acc"] for r in rows]))
    mean_base = float(np.mean([r["base"] for r in rows]))
    print(f"\n三档均值: 模型 {mean_acc:.4f} | 基线 {mean_base:.4f} "
          f"| 净增益 {mean_acc-mean_base:+.4f}")
    return rows


# ---------------------------------------------------------------- 批量预测
def predict_file(path, cs, H, dept_order):
    """对一份 Batch 问卷出答案（网站选项序号）"""
    B = pd.read_excel(path) if path.endswith((".xlsx", ".xls")) \
        else pd.read_csv(path)
    B = B.rename(columns={"QID": "序号"})
    Hb = build_human_features(B, dept_order=dept_order)
    # 对齐训练集的列
    Hb = Hb.reindex(columns=H.columns).fillna(0.0)
    ids_b = Hb.index.values

    ans = {}
    for q in BANDS:
        X, y, ids, mu, sd, cols = get_band_xy(cs, H, q, dept_order)
        Xb = ((Hb.reindex(ids_b)[cols] - mu) / sd).fillna(0).values
        m = rf_model(q)
        m.fit(X, y)
        P = m.predict_proba(Xb)
        cl = list(m.classes_)
        opts = SCHEMA[q]
        # argmax；若落在 schema 之外（如"不出门"）→ 归到"其他"
        idx = []
        for i in range(len(P)):
            best = cl[int(P[i].argmax())]
            idx.append(opts.index(best) + 1 if best in opts
                       else opts.index("其他") + 1)
        ans[q] = idx
        dist = pd.Series([opts[i - 1] for i in idx]).value_counts().to_dict()
        print(f"  {q}: {dist}")
    return [[ans["q38"][i], ans["q39"][i], ans["q40"][i]]
            for i in range(len(ids_b))]


# ---------------------------------------------------------------- 提交
def _api(path, method="GET", body=None, cookie=None):
    url = API_BASE + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = {"User-Agent": UA, "Accept": "application/json, text/plain, */*",
         "Origin": "https://ergoresearch.cn",
         "Referer": "https://ergoresearch.cn/aum2026/"}
    if data is not None:
        h["Content-Type"] = "application/json"
    if cookie:
        h["Cookie"] = cookie
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        r = urllib.request.urlopen(req, timeout=40)
        return (r.status, r.read().decode("utf-8", "ignore"),
                r.headers.get_all("Set-Cookie") or [])
    except urllib.error.HTTPError as e:
        return (e.code, e.read().decode("utf-8", "ignore"),
                e.headers.get_all("Set-Cookie") or [])


def submit(answers, batch, name, password):
    st, raw, setc = _api("team/login", "POST",
                         {"name": name, "password": password})
    if st != 200:
        print("登录失败:", st, raw[:200])
        return
    ck = "; ".join(c.split(";")[0] for c in setc
                   if c.startswith("__Secure"))
    st, raw, _ = _api("state", cookie=ck)
    kv = None
    for k in json.loads(raw)["keys"]:
        if k["track"] == "city" and k["batch"] == batch:
            kv = k["published_version"]
    st, raw, _ = _api(f"submissions?track=city&batch={batch}", "POST",
                      {"id": str(uuid.uuid4()), "answers": answers,
                       "keyVersion": kv}, cookie=ck)
    print("\n提交状态:", st)
    j = json.loads(raw)
    sc = j.get("submission", {}).get("score")
    if sc:
        print("准确率 {:.4f}  正确 {}/{}  F1 {:.4f}".format(
            sc["accuracy"], sc["correct"], sc["total"], sc["f1"]))
    else:
        print(raw[:400])


# ---------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="7 折评估")
    ap.add_argument("--predict", metavar="BATCH_FILE", help="出预测文件")
    ap.add_argument("--submit", metavar="BATCH_FILE", help="直接提交")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default="AAA")
    ap.add_argument("--password", default="citysimu")
    a = ap.parse_args()

    cs = load_choice()
    raw = pd.read_excel(P_RAW, sheet_name="Sheet1")
    # 院系顺序必须由训练集确定，之后所有 Batch 沿用
    dept_order = raw[[c for c in raw.columns
                      if str(c).startswith("3、")][0]].astype(str) \
        .value_counts().head(15).index
    H = build_human_features(raw, dept_order=dept_order)
    print(f"训练特征矩阵: {H.shape}")

    if a.train:
        evaluate(cs, H, dept_order, load_folds())
    if a.predict or a.submit:
        path = a.predict or a.submit
        answers = predict_file(path, cs, H, dept_order)
        if a.predict:
            base = a.out or os.path.splitext(os.path.basename(path))[0] + "_pred.csv"
            pd.DataFrame(answers, columns=BANDS) \
                .to_csv(base, index=False, encoding="utf-8-sig")
            print("已写入", base)
        if a.submit:
            submit(answers, a.batch, a.name, a.password)
    if not (a.train or a.predict or a.submit):
        ap.print_help()


if __name__ == "__main__":
    main()
