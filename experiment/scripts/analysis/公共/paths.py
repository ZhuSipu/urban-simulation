# -*- coding: utf-8 -*-
"""
公共模块：路径、环境、数据加载、评估

重要：必须先 import 本模块，再 import sklearn / lightgbm
（旧项目踩过的坑：依赖冲突）
"""
import sys
import io
import os

# ---- 控制台 UTF-8 ----
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ---- 数据根目录 ----------------------------------------------------------
# 原始的问卷与中间产物体积较大，不随仓库分发，默认放在项目根目录下。
# 换机器时只需设置环境变量 URBAN_DATA_ROOT 指向那份数据目录。
#   _ROOT 下应有：Data_Out/  重新尝试/01_数据/  数据表征/  切割测试集/
_HERE = os.path.dirname(os.path.abspath(__file__))              # .../experiment/scripts/analysis/公共
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(_HERE))))                                   # 仓库根
_ROOT = os.environ.get(
    "URBAN_DATA_ROOT",
    os.path.dirname(_REPO))                                 # 默认：仓库的上一级

# ---- 第三方库路径（可选：某些机器没有全局装 sklearn）----
PYLIBS = os.path.join(_ROOT, "力大砖飞", "_env", "pylibs")
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

# ---- 路径常量 ----
WORK = os.path.join(_ROOT, "重新尝试")
DATA = os.path.join(WORK, "01_数据")
OUT = os.path.join(WORK, "03_产出")
DOC = os.path.join(WORK, "00_文档")

P_CLEAN = os.path.join(_ROOT, "Data_Out", "Clean_Final.xlsx")
P_PLACE_OLD = os.path.join(_ROOT, "数据表征", "数据", "地点属性_最终版.csv")
P_PLACE_NEW = os.path.join(_ROOT, "北京五环数据", "03_输出结果", "地点属性_地点表征补充_最终版.csv")
P_FOLDS = os.path.join(_ROOT, "切割测试集", "outputs", "folds")

D_HUMAN = os.path.join(DATA, "人的特征")
D_PLACE = os.path.join(DATA, "地点表征")
D_CHOICE = os.path.join(DATA, "选择集与折")
D_DIAG = os.path.join(OUT, "诊断")
D_MODEL = os.path.join(OUT, "模型结果")
D_REPORT = os.path.join(OUT, "报告")

for _d in (D_HUMAN, D_PLACE, D_CHOICE, D_DIAG, D_MODEL, D_REPORT):
    os.makedirs(_d, exist_ok=True)

# ---- 目标题列名关键前缀 ----
TARGET_Q = {"q38": "38、", "q39": "39、", "q40": "40、"}

# ---- 三档的具名地点（来自 地点属性_最终版.csv，与问卷一一对应）----
PLACES = {
    "q38": ["五道口", "中关村", "北京大学", "圆明园", "清河万象汇",
            "圣熙8号", "上地华联", "融科资讯中心"],
    "q39": ["奥林匹克森林公园", "颐和园", "西直门凯德Mall", "南锣鼓巷",
            "什刹海", "香山", "知春路片区", "苏州桥片区", "万柳片区"],
    "q40": ["西单", "故宫", "王府井", "三里屯", "望京", "国贸"],
}

# 「其他」内部的"无/不去"语义（正则）
# 注意：这是保守词典，只匹配明确的"没去过/不去"表述
NONE_PATTERN = (
    r"^(无|无。|沒有|没有|没|没去|没去过|没去过哈哈|都没去过|都没去|没去那么远"
    r"|没去那么远的地方|没去过远距离|没去过啊.*|没去过这么远.*|没出远行|没出去|没出去过捏"
    r"|没出校|没有出校|没怎么出去过|基本不出门|基本不出校|几乎不出校|不出去|不去|不去周边"
    r"|不去学校附近|不去这些|不去这么远的地方|不去那么远|不去那么|不常去|不常出校.*|都不去"
    r"|都不怎么去|都不咋去|不咋去|一般不去|很少出校|未去过|未前往.*|未出远行|均未去过|均未前往"
    r"|均不常去|一个都没去过|哪里都不去|哪里也不去|哪也不去|那也不去|太远也不去|更没去过|还没去过"
    r"|没怎么出去过|没了|冇|无\。|无、|-|/|、|五|宅|随便骑车走走|不定点玩|几个都只去过一次"
    r"|都只去过一次|好几个都只去过一次|没有常去.*|都没去过|什么地方都不去|不去，.*)$"
)

if __name__ == "__main__":
    print("WORK:", WORK)
    print("PYLIBS 存在:", os.path.isdir(PYLIBS))
    for p in (P_CLEAN, P_PLACE_OLD, P_PLACE_NEW, P_FOLDS):
        print(f"{'OK ' if os.path.exists(p) else 'MISSING'} {p}")
