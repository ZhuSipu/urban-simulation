# -*- coding: utf-8 -*-
"""00_env.py — 统一环境与路径（所有脚本第一行 from 00_env import * 之前先 import 本模块）

约定
  PY   : C:\\Users\\Boyan\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe
  LIB1 : 建模_夜间/pylibs        （torch 2.15 CPU，本地安装）
  LIB2 : 力大砖飞/_env/pylibs     （sklearn 1.9.1 / lightgbm 4.7.0，3.14 专用轮子）
  读数据一律 pandas / openpyxl，不把整表塞进一个进程之外再传参。
"""
from __future__ import annotations

import os
import sys

ROOT = r"D:\研一 秋\城市模拟推演建模"
NIGHT = os.path.join(ROOT, "建模_夜间")
LIB1 = os.path.join(NIGHT, "pylibs")
LIB2 = os.path.join(ROOT, "力大砖飞", "_env", "pylibs")

for _p in (LIB1, LIB2):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA = os.path.join(ROOT, "Data_Out")
CLEAN = os.path.join(DATA, "Clean_Final.xlsx")
RAW = os.path.join(DATA, "Raw_Out.xlsx")
FOLDS = os.path.join(ROOT, "切割测试集", "outputs", "folds")
BATCH1 = os.path.join(ROOT, "Batch1_Q_Out.xlsx")
BATCH2 = os.path.join(ROOT, "Batch2_Q_Out.xlsx")

REP = os.path.join(ROOT, "数据表征")
P_MATRIX = os.path.join(REP, "数据", "人的特征_模型矩阵.csv")
P_TABLE = os.path.join(REP, "数据", "地点属性_最终版.csv")
P_AGG_FOLD = os.path.join(REP, "过程文件", "中间产物", "问卷聚合_7折折内.json")

OUT = os.path.join(NIGHT, "out")
os.makedirs(OUT, exist_ok=True)

TARGETS = ["q38", "q39", "q40"]
TARGET_CN = {"q38": "近(≤5km)", "q39": "中(5-10km)", "q40": "远(>10km)"}
SLOT = {"q38": "A", "q39": "B", "q40": "C"}       # A/B/C 槽位
TARGET_POS = {"q38": 53, "q39": 54, "q40": 55}    # Clean_Final 中 0-based 列号
SEED = 20231101


def ppath(name: str) -> str:
    return os.path.join(OUT, name)
