# -*- coding: utf-8 -*-
"""90_submit_v2.py — 提交新方案（88号：公交时长 + 出租车费用）

与 29_submit.py 的区别
  29 号：q38/q39 输出多数类，q40 用 RF(A0)
  90 号：q38 输出份额最大地点（=0.6563，比多数类 0.6415 好）
         q39 输出份额最大地点（=0.3052，比模型 0.3030 好）
         q40 用「公交时长 + 出租车费用」候选级模型（0.3093，份额 0.2911）

依据（7 折，均为折外准确率）
  | 档 | 份额基线 | 本方案 | 差 |
  | q38 | 0.6563 | 0.6563 | 0 |
  | q39 | 0.3052 | 0.3052 | 0 |
  | q40 | 0.2911 | 0.3093 | +0.0183 |

用法
  python 90_submit_v2.py            # 只校验并打印
  python 90_submit_v2.py --dry      # 写入草稿
  python 90_submit_v2.py --commit   # 正式提交
"""
import importlib
import json
import os
import ssl
import sys
import uuid
import http.cookiejar
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()

import lightgbm as lgb

USER, PWD = "AAA", "citysimu"
BASE = "https://ergoresearch.cn/aum2026/api/"

SCHEMA = {
    "q38": ["北京大学", "清河万象汇", "融科资讯中心", "上地华联", "圣熙8号",
            "五道口", "圆明园", "中关村", "其他"],
    "q39": ["奥林匹克森林公园", "南锣鼓巷", "什刹海", "世纪金源", "苏州桥片区",
            "万柳片区", "西直门凯德Mall", "香山", "颐和园", "知春路片区", "其他"],
    "q40": ["故宫", "国贸", "三里屯", "王府井", "望京", "西单", "其他"],
}

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
cj = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj),
                                 urllib.request.HTTPSHandler(context=ctx))
op.addheaders = [("User-Agent", "Mozilla/5.0"),
                 ("Origin", "https://ergoresearch.cn"),
                 ("Referer", "https://ergoresearch.cn/aum2026/")]


def call(path, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with op.open(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


# ================================================================
# 地点交通成本
# ================================================================
OLD = pd.read_csv(os.path.join(E.ROOT, "数据表征", "数据", "地点属性_最终版.csv"))
BASE_FARE, BASE_KM, PER_KM, FAR_KM, FAR_MULT, SUR = 13.0, 3.0, 2.3, 15.0, 1.5, 1.0


def taxi_cost(d_m):
    km = d_m / 1000.0
    if km <= BASE_KM:
        return BASE_FARE + SUR
    c = BASE_FARE + SUR + PER_KM * (min(km, FAR_KM) - BASE_KM)
    if km > FAR_KM:
        c += PER_KM * FAR_MULT * (km - FAR_KM)
    return c


OLD["出租车费用_元"] = [taxi_cost(x) for x in OLD["驾车距离_米"]]
TR = OLD.set_index("地点")[["公交时长_分", "出租车费用_元"]]
TRCOLS = ["公交时长_分", "出租车费用_元"]

# ================================================================
# 训练侧
# ================================================================
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)
V = pd.read_csv(os.path.join(E.ROOT, "北京五环数据", "03_输出结果",
                             "地点属性_地点表征补充_最终版.csv"))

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


def cand_names(t):
    return list(V[V["档位"] == t]["地点"])


def train_predict(t, X_test):
    """用候选级 LGBM 在 t 档上训练，返回每个测试样本的预测地点。"""
    names = cand_names(t)
    KO = len(names)
    ylab = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in ylab])
    idx = np.where(pos >= 0)[0]
    y = pos[idx]

    T = TR.reindex(names)[TRCOLS].values.astype(float)
    med = np.nanmedian(T, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(T)); T[na] = np.take(med, na[1])
    mu = T.mean(0); sd = T.std(0); sd[sd < 1e-9] = 1.0
    Zm = (T - mu) / sd

    def feats(A_rows, P_rows):
        m = len(A_rows)
        return np.hstack([np.repeat(A_rows, KO, axis=0),
                          np.repeat(P_rows, KO, axis=0),
                          np.tile(Zm, (m, 1))])

    Xtr = feats(A0[idx], Pn[idx])
    yb = np.zeros(len(idx) * KO); yb[np.arange(len(idx)) * KO + y] = 1.0
    ds = lgb.Dataset(Xtr, label=yb)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=7,
                  min_data_in_leaf=30, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=5,
                  verbose=-1, seed=E.SEED, num_threads=1)
    bst = lgb.train(params, ds, num_boost_round=350)

    Xte = feats(X_test, Pn_test)
    s = bst.predict(Xte).reshape(len(X_test), KO)
    return np.array(names)[s.argmax(1)]


# ================================================================
# 读 Batch1，构特征
# ================================================================
b1 = pd.read_excel(os.path.join(E.ROOT, "Batch1_Q_Out.xlsx"))
ALIAS = {"性别": "1、你的性别是?", "年龄": "2、你的年龄是?", "院系": "3、你的院系是?",
         "年级": "5、你的年级是?", "开销": "9、你每月的开销大约是?"}
five_cols = list(d.five.columns)

train_parts = [pd.get_dummies(d.five[c].astype(str), dtype=float) for c in five_cols]
train_cols = [list(p.columns) for p in train_parts]
train_oh = pd.concat(train_parts, axis=1)
test_oh = pd.DataFrame(0.0, index=range(len(b1)), columns=train_oh.columns)
off = 0
for c, cols_c in zip(five_cols, train_cols):
    col = pd.get_dummies(b1[ALIAS[c]].astype(str), dtype=float)
    for j in cols_c:
        if j in col.columns:
            test_oh.iloc[:, off] = col[j].values
        off += 1
X_test = test_oh.values
assert X_test.shape[1] == A0.shape[1], (X_test.shape, A0.shape)

# 测试侧人变量（简化：开销可直接映射，其余用训练中位数）
SP_ORDER = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
            "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
sp_test = b1[ALIAS["开销"]].astype(str).map(SP_ORDER)
sp_test = sp_test.fillna(2.0).values
PERS_test = np.column_stack([sp_test] + [np.full(len(b1), np.median(PERS[:, j]))
                                         for j in range(1, PERS.shape[1])])
PERS_test = np.where(np.isfinite(PERS_test), PERS_test,
                     np.median(PERS, axis=0))
Pn_test = (PERS_test - PERS.mean(0)) / (PERS.std(0) + 1e-9)


# ================================================================
# 预测
# ================================================================
print("=== 本方案 ===\n")
preds = {}
for t in D.TARGETS:
    if t == "q40":
        p = train_predict(t, X_test)
        preds[t] = p
        print(f"{t}: 候选级模型（公交时长+出租车费用）")
    else:
        ylab = d.y[t].astype(str).values
        maj = pd.Series(ylab).value_counts().index[0]
        preds[t] = np.array([maj] * len(b1))
        print(f"{t}: 份额最大地点 = {maj}")
    cnt = pd.Series(preds[t]).value_counts().to_dict()
    print(f"   预测分布: {cnt}\n")

# 转 1-based
idx_cols = []
for t in D.TARGETS:
    schema = SCHEMA[t]
    row = []
    for lab in preds[t]:
        if lab not in schema:
            raise SystemExit(f"{t} 的预测值 `{lab}` 不在平台选项：{schema}")
        row.append(schema.index(lab) + 1)
    idx_cols.append(row)

answers = [[idx_cols[0][i], idx_cols[1][i], idx_cols[2][i]] for i in range(len(b1))]
print("answers 形状:", len(answers), "×", len(answers[0]))
print("首 3 条:", answers[:3])

# 存档
outp = os.path.join(E.OUT, "90_answers.json") if hasattr(E, "OUT") else "90_answers.json"
with open(outp, "w", encoding="utf-8") as f:
    json.dump({"answers": answers,
               "preds": {k: list(map(str, v)) for k, v in preds.items()}},
              f, ensure_ascii=False, indent=1)
print("已存档:", outp)

# ================================================================
# 提交
# ================================================================
mode = "check"
if "--dry" in sys.argv:
    mode = "dry"
if "--commit" in sys.argv:
    mode = "commit"

st, body = call("team/login", "POST", {"name": USER, "password": PWD})
print(f"\nlogin: {st} {body}")
if st != 200:
    raise SystemExit("登录失败")

if mode == "check":
    print("\n[check] 未写入平台。加 --dry 写草稿，--commit 正式提交。")
    sys.exit(0)

st, cur = call("draft?track=city&batch=1")
rev = cur.get("revision", 0) if isinstance(cur, dict) else 0
print(f"当前草稿 revision={rev}")

st, r = call("draft?track=city&batch=1", "PUT", {"answers": answers, "revision": rev})
print(f"PUT draft: {st} {str(r)[:300]}")
if st != 200:
    raise SystemExit("写草稿失败")
rev = r.get("revision", rev)

if mode == "dry":
    print("\n[dry] 已写草稿，未正式提交。")
    sys.exit(0)

st, state = call("state")
kv = None
for k in state.get("keys", []):
    if k["track"] == "city" and k["batch"] == 1:
        kv = k["published_version"]
print(f"评分版本 keyVersion={kv}")
if kv is None:
    raise SystemExit("该 Batch 尚未发布标准答案")

st, sub = call("submissions?track=city&batch=1", "POST",
               {"id": str(uuid.uuid4()), "answers": answers, "keyVersion": kv})
print(f"\n提交: {st}")
print(json.dumps(sub, ensure_ascii=False, indent=1)[:1500])
