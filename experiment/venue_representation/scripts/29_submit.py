# -*- coding: utf-8 -*-
"""29_submit.py — 把 Batch1 预测提交到 AUM Hackathon 平台

平台端点（从站点 bundle 逆向）
    POST /aum2026/api/team/login   {name, password}
    GET  /aum2026/api/draft?track=city&batch=1       → {answers, revision}
    PUT  /aum2026/api/draft?track=city&batch=1       {answers, revision}
    POST /aum2026/api/submissions?track=city&batch=1 {id, answers, keyVersion}

答案格式
    answers 是**二维数组**：外层 = 子题（Q1/Q2/Q3），内层 = 该批的 30 份问卷，
    取值是**1-based 选项序号**。

选项映射（平台 city schema）
    Q1 近距离 9 项：1北京大学 2清河万象汇 3融科资讯中心 4上地华联 5圣熙8号
                   6五道口 7圆明园 8中关村 9其他
    Q2 中距离 11 项：1奥林匹克森林公园 2南锣鼓巷 3什刹海 4世纪金源 5苏州桥片区
                   6万柳片区 7西直门凯德Mall 8香山 9颐和园 10知春路片区 11其他
    Q3 远距离 7 项：1故宫 2国贸 3三里屯 4王府井 5望京 6西单 7其他

用法
    python 29_submit.py            # 只校验并打印，不提交
    python 29_submit.py --dry      # 写入草稿（不正式提交）
    python 29_submit.py --commit   # 正式提交并评分
"""
import importlib
import json
import os
import ssl
import sys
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


# ---------------------------------------------------------------- 训练并预测
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B, _ = M.blocks()
X_train = B["A0"]
five_cols = list(d.five.columns)
ALIAS = {"性别": "1、你的性别是?", "年龄": "2、你的年龄是?", "院系": "3、你的院系是?",
         "年级": "5、你的年级是?", "开销": "9、你每月的开销大约是?"}

b1 = pd.read_excel(os.path.join(E.ROOT, "Batch1_Q_Out.xlsx"))
test_five = pd.DataFrame({c: b1[ALIAS[c]].astype(str) for c in five_cols})
train_parts = [pd.get_dummies(d.five[c].astype(str), dtype=float) for c in five_cols]
train_cols = [list(p.columns) for p in train_parts]
train_oh = pd.concat(train_parts, axis=1)
test_oh = pd.DataFrame(0.0, index=range(len(test_five)), columns=train_oh.columns)
off = 0
for c, cols_c in zip(five_cols, train_cols):
    col = pd.get_dummies(test_five[c], dtype=float)
    for j in cols_c:
        if j in col.columns:
            test_oh.iloc[:, off] = col[j].values
        off += 1
X_test = test_oh.values
assert X_test.sum() > 0

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

preds, confs = {}, {}
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    vc = pd.Series(y).value_counts()
    maj = vc.index[0]
    m = make_pipeline(SimpleImputer(strategy="median"),
                      RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                             max_features="sqrt", random_state=0, n_jobs=1))
    m.fit(X_train, y)
    P = m.predict_proba(X_test)
    cls = list(m.classes_)
    if t == "q40":
        lab = np.array(cls)[P.argmax(1)]
        cf = P.max(1)
    else:
        lab = np.array([maj] * len(X_test))
        cf = np.full(len(X_test), vc.iloc[0] / len(y))
    preds[t] = lab
    confs[t] = cf

# ---------------------------------------------------------------- 转成 1-based 序号
answers = []
print("=== 预测 → 选项序号 ===\n")
idx_cols = []
for t in D.TARGETS:
    schema = SCHEMA[t]
    row = []
    for lab in preds[t]:
        if lab not in schema:
            raise SystemExit(f"{t} 的预测值 `{lab}` 不在平台选项里：{schema}")
        row.append(schema.index(lab) + 1)
    idx_cols.append(row)
    cnt = pd.Series(preds[t]).value_counts()
    print(f"{t}: {dict(cnt)}")
    print(f"   序号 {pd.Series(row).value_counts().to_dict()}  置信度均值 {confs[t].mean():.4f}\n")

# 平台要求：外层 = 30 份问卷，内层 = 每个子题一个 1-based 序号
answers = [[idx_cols[0][i], idx_cols[1][i], idx_cols[2][i]] for i in range(len(b1))]
print("answers 形状:", len(answers), "×", len(answers[0]))
print("首条:", answers[0])

# ---------------------------------------------------------------- 提交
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
    print("\n[check 模式] 未写入平台。加 --dry 写草稿，加 --commit 正式提交。")
    sys.exit(0)

st, cur = call("draft?track=city&batch=1")
rev = cur.get("revision", 0) if isinstance(cur, dict) else 0
print(f"当前草稿 revision={rev}")

st, r = call("draft?track=city&batch=1", "PUT",
             {"answers": answers, "revision": rev})
print(f"PUT draft: {st} {str(r)[:300]}")
if st != 200:
    raise SystemExit("写草稿失败")
rev = r.get("revision", rev)

if mode == "dry":
    print("\n[dry 模式] 已写入草稿，未正式提交。")
    sys.exit(0)

st, state = call("state")
kv = None
for k in state.get("keys", []):
    if k["track"] == "city" and k["batch"] == 1:
        kv = k["published_version"]
print(f"评分版本 keyVersion={kv}")
if kv is None:
    raise SystemExit("该 Batch 尚未发布标准答案")

import uuid
st, sub = call("submissions?track=city&batch=1", "POST",
               {"id": str(uuid.uuid4()), "answers": answers, "keyVersion": kv})
print(f"\n提交: {st}")
print(json.dumps(sub, ensure_ascii=False, indent=1)[:1500])
