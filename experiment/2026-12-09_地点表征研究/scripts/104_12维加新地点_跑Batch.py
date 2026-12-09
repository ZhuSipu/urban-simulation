# -*- coding: utf-8 -*-
"""
104_12维加新地点模型_跑Batch.py

训练：历史 2633 人（Raw_Out.xlsx）→ 拟合全部参数
预测：Batch 30 人 → 只用训练集参数做 transform，绝不参与拟合

模型（103 的 D 组）
  人特征：79 维按 12 族各取 1 个主成分 → 12 维
  地点特征：旧表 + 新表合并后的 225 列，按语义分 10 族各 2 个主成分 → 20 维
  交互项：人特征前 4 主成分 · 地点属性前 4 主成分，再按训练集份额加权
          汇总成 best / avg / cov 三个标量
  分类器：随机森林（三档各自超参）

用法
  python 104_12维加新地点模型_跑Batch.py --predict 1              # 出预测
  python 104_12维加新地点模型_跑Batch.py --predict 1 --baseline   # 79 维基线
  python 104_12维加新地点模型_跑Batch.py --submit 1               # 提交并打印分数
"""
import os
import sys
import io
import json
import uuid
import argparse
import warnings
from urllib import request as urlreq
from http.cookiejar import CookieJar

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"D:\研一 秋\城市模拟推演建模\力大砖飞\_env\pylibs")
warnings.filterwarnings("ignore")

from 公共 import paths as PA  # noqa: E402
from 公共 import core as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

BASE = "https://ergoresearch.cn/aum2026/api/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
BATCH_DIR = r"D:\研一 秋\城市模拟推演建模\测试batch"
BATCH_FILE = {1: "Batch1_Q_Out.xlsx", 2: "Batch2_Q_Out.xlsx"}
KEYVER = {1: 3, 2: 1}

SCHEMA = {
    "q38": ["北京大学", "清河万象汇", "融科资讯中心", "上地华联",
            "圣熙8号", "五道口", "圆明园", "中关村", "其他"],
    "q39": ["奥林匹克森林公园", "南锣鼓巷", "什刹海", "世纪金源",
            "苏州桥片区", "万柳片区", "西直门凯德Mall", "香山",
            "颐和园", "知春路片区", "其他"],
    "q40": ["故宫", "国贸", "三里屯", "王府井", "望京", "西单", "其他"],
}
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}

GROUPS = {
    "性别年龄": ["女", "年龄", "年级", "本科生"],
    "交通工具": ["有自行车", "有电动车", "无交具", "地铁0", "地铁1", "地铁2",
                 "地铁3", "自行车0", "自行车1", "自行车2", "自行车3",
                 "步行0", "步行1", "步行2", "步行3", "不适用0", "不适用1",
                 "不适用2", "不适用3"],
    "共享单车": ["集享经常", "集享从不"],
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

RULES = [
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


def family_of(col):
    for fam, kws in RULES:
        for kw in kws:
            if kw in col:
                return fam
    return "其他"


def attrs_full():
    """地点属性：旧表 46 列 + 新表 202 列，按语义分族各取 2 个主成分（20 维）。
    这是属性级的合并，与训练样本无关。"""
    o = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
    n = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
    for d in (o, n):
        d.drop(columns=[c for c in ("档位", "类型", "落位方式") if c in d.columns],
               inplace=True, errors="ignore")
    o.columns = [c if c not in n.columns else f"OLD_{c}" for c in o.columns]
    idx = [p for p in n.index if p in o.index]
    wide = pd.concat([o.reindex(idx), n.reindex(idx)], axis=1)
    wide = wide.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in wide.columns
            if wide[c].notna().sum() >= 20 and wide[c].nunique() >= 3
            and wide[c].std() > 1e-9]
    wide = wide[keep].fillna(wide[keep].median())
    fam = {}
    for c in wide.columns:
        fam.setdefault(family_of(c), []).append(c)
    out = {}
    for k in sorted(fam):
        cs = fam[k]
        X = wide[cs].values.astype(float)
        Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(Xz, full_matrices=False)
        for j in range(min(2, len(S))):
            out[f"{k}_PC{j+1}"] = U[:, j] * S[j]
    Z = pd.DataFrame(out, index=wide.index)
    return (Z - Z.mean()) / Z.std().replace(0, 1)


class Model12:
    """12 族主成分 + 新地点交互。fit 只用历史数据；predict 只做 transform。"""

    def __init__(self):
        self.fits = {}

    def fit(self, q):
        H = C.build_human_features()
        DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        plist = list(dict.fromkeys(y))

        A_full = attrs_full()
        P = A_full.reindex(plist).fillna(0).values
        mask = np.array([p in A_full.index for p in plist], dtype=float)

        # 人物特征：12 族各 1 个主成分
        fams = {}
        for g, cs in GROUPS.items():
            cs = [c for c in cs if c in H.columns]
            mu, sd = H[cs].mean(), H[cs].std().replace(0, 1)
            Z = ((H[cs] - mu) / sd).fillna(0).values
            fams[g] = (cs, mu, sd, PCA(n_components=1, random_state=0).fit(Z))
        Xtr = self._compress(H.loc[ids], fams).values

        # 地点属性前 4 主成分
        pc_place = PCA(n_components=min(4, P.shape[1]), random_state=0).fit(P)
        P4 = pc_place.transform(P)
        P4 = (P4 - P4.mean(0)) / (P4.std(0) + 1e-9)

        # 人特征前 4 主成分
        hp = PCA(n_components=4, random_state=0).fit(Xtr)
        hpv = hp.transform(Xtr)
        hp_mu, hp_sd = hpv.mean(0), hpv.std(0) + 1e-9

        vc = pd.Series(y).value_counts(normalize=True)
        w_tr = np.array([vc.get(p, 0.0) for p in plist])
        w_tr = w_tr / (w_tr.sum() + 1e-9)

        X2 = self._interact(Xtr, hp, hp_mu, hp_sd, P4, w_tr, mask)
        ne, md, ml = PARAMS[q]
        rf = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                    min_samples_leaf=ml, random_state=0,
                                    n_jobs=1)
        rf.fit(X2, y)
        self.fits[q] = dict(fams=fams, hp=hp, hp_mu=hp_mu, hp_sd=hp_sd,
                            P4=P4, w_tr=w_tr, mask=mask, rf=rf)

    @staticmethod
    def _compress(Hdf, fams):
        cols = {}
        for g, (cs, mu, sd, pca) in fams.items():
            # 批次数据可能缺某些院系列（其选项数少于训练集），缺的补 0
            X = pd.DataFrame(0.0, index=Hdf.index, columns=cs)
            for c in cs:
                if c in Hdf.columns:
                    X[c] = Hdf[c]
            Z = ((X - mu) / sd).fillna(0).values
            cols[g] = pca.transform(Z)[:, 0]
        return pd.DataFrame(cols, index=Hdf.index)

    @staticmethod
    def _interact(Xc, hp, hp_mu, hp_sd, P4, w_tr, mask):
        hpp = (hp.transform(Xc) - hp_mu) / hp_sd
        fit_k = np.einsum("ni,ki->nk", hpp, P4)
        best = fit_k.max(1, keepdims=True)
        avg = (fit_k * (w_tr * mask)[None, :]).sum(1, keepdims=True)
        cov = ((fit_k - fit_k.mean(1, keepdims=True))
               * (w_tr * mask)[None, :]).sum(1, keepdims=True)
        return np.column_stack([Xc, best, avg, cov])

    def predict(self, q, Hnew):
        f = self.fits[q]
        Xc = self._compress(Hnew, f["fams"]).values
        X2 = self._interact(Xc, f["hp"], f["hp_mu"], f["hp_sd"],
                            f["P4"], f["w_tr"], f["mask"])
        return f["rf"].predict(X2)


def load_batch(n):
    raw = pd.read_excel(os.path.join(BATCH_DIR, BATCH_FILE[n]))
    raw = raw.copy()
    raw.insert(0, "序号", np.arange(1, len(raw) + 1))
    return raw, C.build_human_features_from_df(raw)


def do_submit(answers, batch):
    cj = CookieJar()
    op = urlreq.build_opener(urlreq.HTTPCookieProcessor(cj))
    hdr = {"User-Agent": UA, "Origin": "https://ergoresearch.cn",
           "Referer": "https://ergoresearch.cn/aum2026/",
           "Content-Type": "application/json"}
    body = json.dumps({"name": "AAA", "password": "citysimu"}).encode()
    op.open(urlreq.Request(BASE + "team/login", data=body, headers=hdr))
    payload = {"id": str(uuid.uuid4()), "answers": answers,
               "keyVersion": KEYVER.get(batch, 1)}
    r = op.open(urlreq.Request(
        f"{BASE}submissions?track=city&batch={batch}",
        data=json.dumps(payload).encode(), headers=hdr))
    return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", type=int)
    ap.add_argument("--submit", type=int)
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    n = a.predict or a.submit
    if not n:
        ap.print_help()
        return

    H = C.build_human_features()
    raw, Hb = load_batch(n)
    print(f"训练：历史 {len(H)} 人 ｜ 预测：Batch{n} {len(raw)} 人")
    print(f"Batch 只做 transform，不参与拟合\n")

    m = Model12()
    preds = {}
    for q in BANDS:
        if a.baseline:
            DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
            sub = DF[DF["档"] == q].reset_index(drop=True)
            y = sub["标签"].astype(str).values
            mu, sd = H.mean(), H.std().replace(0, 1)
            Xtr = ((H.loc[sub["序号"].values] - mu) / sd).fillna(0).values
            Xn = ((Hb - mu) / sd).fillna(0).values
            ne, md, ml = PARAMS[q]
            rf = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                        min_samples_leaf=ml, random_state=0,
                                        n_jobs=1)
            rf.fit(Xtr, y)
            preds[q] = rf.predict(Xn)
        else:
            m.fit(q)
            preds[q] = m.predict(q, Hb)
        print(f"  {q}: {pd.Series(preds[q]).value_counts().head(3).to_dict()}")

    answers = []
    for i in range(len(raw)):
        row = []
        for q in BANDS:
            p = str(preds[q][i])
            lst = SCHEMA[q]
            row.append(lst.index(p) + 1 if p in lst else len(lst))
        answers.append(row)

    tag = "baseline79" if a.baseline else "model12_place"
    outp = os.path.join(PA.D_MODEL, f"pred_batch{n}_{tag}.csv")
    pd.DataFrame(answers, columns=BANDS).to_csv(outp, index=False,
                                                encoding="utf-8-sig")
    print(f"\n预测已存：{outp}")

    if a.submit:
        r = do_submit(answers, n)
        print("提交结果：", json.dumps(r, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
