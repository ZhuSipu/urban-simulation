import json
from collections import Counter
from pathlib import Path

import openpyxl
import pandas as pd

import argparse

parser = argparse.ArgumentParser(description="Clean the survey and build a local choice table.")
parser.add_argument("source", type=Path, help="Path to the source workbook")
parser.add_argument("output", type=Path, help="Directory for local data exports")
parser.add_argument("--fast-cut", type=int, default=180, help="Exclude submissions faster than this many seconds")
args = parser.parse_args()
source, out = args.source, args.output
out.mkdir(parents=True, exist_ok=True)
with source.open('rb') as file:
    book = openpyxl.load_workbook(file, read_only=True, data_only=True)
    sheet = book.active
    rows = list(sheet.values)
    book.close()
letters = [openpyxl.utils.get_column_letter(i + 1) for i in range(len(rows[0]))]
header = dict(zip(letters, rows[0]))
raw = pd.DataFrame(rows[1:], columns=letters)
data = raw.replace({'(跳过)': None, '(空)': None, '': None, '&lt;1h': '<1h'})
numeric = ('C Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN AO AT AU AV AW AX AY AZ BA '
           'BL BM BN BP BQ BR BV BW BX BY BZ CA CB CC CD CE CF CG CH CI CJ CK CL CM CR CW CY').split()
for col in numeric:
    data[col] = pd.to_numeric(data[col], errors='coerce')
    if data[col].dropna().mod(1).eq(0).all():
        data[col] = data[col].astype('Int64')
time_pairs = list(zip('AT AU AV AW BV BW BX'.split(), 'AX AY AZ BA BY BZ CA'.split()))
fare_pairs = list(zip('CB CC CD'.split(), 'CE CF CG'.split()))
reliability_pairs = list(zip('CH CI CJ'.split(), 'CK CL CM'.split()))
bad_pairs = pd.DataFrame(index=data.index)
for a, b in time_pairs + fare_pairs + reliability_pairs:
    bad = data[b] > data[a] if (a,b) in reliability_pairs else data[b] < data[a]
    bad_pairs[b] = bad.fillna(False)

duration = data.C
q1, q3 = duration.quantile([.25,.75])
long_cut = q3 + 3*(q3-q1)
fast_cut = args.fast_cut
fast = duration.lt(fast_cut).fillna(False)
very_fast = duration.lt(120).fillna(False)
long = duration.gt(long_cut).fillna(False)
duplicate = data.A.duplicated(keep='first') | raw.drop(columns=['A','B','C']).duplicated(keep='first')
lower = {'无':0,'<1h':0,'1-3h':1,'3-5h':3,'5-7h':5,'7-9h':7,'≥9h':9}
day_bad = pd.DataFrame({label:data[list(columns)].apply(lambda col:col.map(lower)).sum(axis=1,min_count=6).gt(24)
                        for label,columns in [('工作日','MNOPQR'),('休息日','STUVWX')]})

# Use generous outer fences within each field; these are review flags, never a standalone exclusion.
fences = {}
outlier = pd.DataFrame(index=data.index)
for col in 'BL BM BN BP BQ BR BV BW BX CB CC CD CR CW CY'.split():
    x = data[col].dropna()
    # Zero has several meanings in this survey. Compare positive observations separately.
    lo, hi = x[x.gt(0)].quantile([.25,.75])
    if hi > lo:
        fences[col] = round(float(hi+3*(hi-lo)),2)
        outlier[col] = data[col].gt(fences[col]).fillna(False)

keep = ~(fast | duplicate)
def csv_save(df, name):
    df.to_csv(out / name, encoding='utf-8-sig', index=False, lineterminator='\n')

def joined_flags(mask):
    return mask.apply(lambda row:'、'.join(row.index[row.to_numpy(dtype=bool)]),axis=1)

audit = pd.DataFrame({'原表行号':raw.index+2,'序号':raw.A,'答题时长（秒）':duration,
                      '主样本保留':keep.astype(int),'少于180秒':fast.astype(int),'少于120秒':very_fast.astype(int),
                      '答题时长偏长（复核）':long.astype(int),'重复答卷或序号':duplicate.astype(int),
                      '阈值冲突（与当前值比较，列字母）':joined_flags(bad_pairs),
                      '活动时长下限合计超过24小时（可能重叠）':joined_flags(day_bad),
                      '高端离群值（复核，列字母）':joined_flags(outlier)})
clean = data.loc[keep].copy()
for col in bad_pairs:
    clean.loc[bad_pairs.loc[keep,col],col] = None
clean.rename(columns=header,inplace=True)
csv_save(clean,'问卷_清洗版.csv')

def real_place(value):
    if not isinstance(value, str):
        return False
    if not value.startswith('其他〖'):
        return True
    # Free-text alternatives need review before joining to named POIs.
    return False

choices = []
excluded_choice = Counter()
choice_status = pd.Series('未通过答卷筛查',index=data.index,dtype='object')
slots = [('A','BB','BS','BV','CB','CH','BF'),('B','BC','BT','BW','CC','CI','BG'),('C','BD','BU','BX','CD','CJ','BH')]
for i,r in data.loc[keep].iterrows():
    answered = {'地点A':'A','地点B':'B','地点C':'C'}.get(r.BE)
    if not answered:
        excluded_choice['Q41非A/B/C'] += 1
        choice_status.loc[i] = 'Q41未选A/B/C'
        continue
    valid = [(slot, dest, mode, mins, fare, rel, appeal) for slot,dest,mode,mins,fare,rel,appeal in slots
             if real_place(r[dest]) and pd.notna(r[mins]) and r[mins]>0]
    if answered not in [slot[0] for slot in valid]:
        excluded_choice['选中的地点非标准项或该时间缺失/非正'] += 1
        choice_status.loc[i] = '选中的地点非标准项或该时间缺失/非正'
        continue
    if len(valid)<2:
        excluded_choice['只有一个可比较地点'] += 1
        choice_status.loc[i] = '只有一个可比较地点'
        continue
    choice_status.loc[i] = f'进入长表（{len(valid)}个地点）'
    for slot,dest,mode,mins,fare,rel,appeal in valid:
        choices.append((i+2,r.A,slot,r[dest],int(answered==slot),r[mins],r[mode],r[fare],r[rel],r[appeal],r.L,r.I,'清华大学主楼'))
columns = ['原表行号','序号','选项','调查目的地','最常去','自报单程时长','自报交通方式','自报单程费用','自报准时比例','主观吸引力','自报月开销','学期居住地（非起点）','情景统一模拟起点']
choice = pd.DataFrame(choices,columns=columns)
csv_save(choice,'目的地选择_入门模型长表.csv')
audit['入门模型长表状态'] = choice_status
csv_save(audit,'问卷_清洗审计.csv')

assert len(keep)==len(clean)+int((~keep).sum())
assert choice.groupby('序号')['最常去'].sum().eq(1).all()
assert choice.groupby('序号').size().between(2,3).all()
assert not choice['序号'].isin(raw.loc[~keep,'A']).any()
assert len(clean.columns)==len(header)
assert int(clean.isna().sum().sum()-data.loc[keep].isna().sum().sum())==int(bad_pairs.loc[keep].sum().sum())
for name, frame in [('问卷_清洗版.csv',clean),('问卷_清洗审计.csv',audit),('目的地选择_入门模型长表.csv',choice)]:
    assert pd.read_csv(out/name,encoding='utf-8-sig').shape==frame.shape

standard_dest = {col:data[col][~data[col].str.startswith('其他',na=False)].value_counts().to_dict() for col in ['BB','BC','BD']}
ids = pd.to_numeric(raw.A,errors='coerce')
summary = {'total':len(data),'fast_rule':fast_cut,'fast':int(fast.sum()),'very_fast':int(very_fast.sum()),
           'long_cut':float(long_cut),'long_review':int(long.sum()),'duplicate':int(duplicate.sum()),
           'kept':len(clean),'bad_cells_blank':int(bad_pairs.loc[keep].sum().sum()),
           'bad_people_in_kept':int(bad_pairs.loc[keep].any(axis=1).sum()),
           'workday_check':int(day_bad.iloc[:,0].sum()),'restday_check':int(day_bad.iloc[:,1].sum()),
           'high_any':int(outlier.any(axis=1).sum()),'high_fences':fences,
           'choice_people':int(choice['序号'].nunique()),'choice_rows':len(choice),'choice_labels':choice.loc[choice['最常去'].eq(1),'选项'].value_counts().to_dict(),
           'choice_exclusions':dict(excluded_choice),'destinations':standard_dest,
           'id_min':int(ids.min()),'id_max':int(ids.max()),'id_integer_gaps':int(ids.max()-ids.min()+1-ids.nunique()),
           'spend_counts':data.L.value_counts().to_dict(),'dorm_top':data.I.value_counts().head(8).to_dict()}
(out/'clean_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
