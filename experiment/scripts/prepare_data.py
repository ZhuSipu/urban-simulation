import argparse
from pathlib import Path
from collections import Counter
from datetime import datetime
import openpyxl, csv, json, re, html, hashlib

from project_paths import RAW_SURVEY as SOURCE, SURVEY_DIR as DATA_DIR

DATA_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser(description='从原始问卷重建整理表和字段字典。')
parser.add_argument('--audit-dir', type=Path, help='可选的长表和核查明细输出目录。')
AUDIT_DIR = parser.parse_args().audit_dir
if AUDIT_DIR is not None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

def save_csv(name, headers, rows, *, audit=False):
    directory = AUDIT_DIR if audit else DATA_DIR
    if directory is None:
        return
    with (directory / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

def save_long_table(name, headers, rows):
    save_csv(name, headers, rows)
    if AUDIT_DIR is not None and AUDIT_DIR.resolve() != DATA_DIR.resolve():
        save_csv(name, headers, rows, audit=True)


def norm(value):
    return html.unescape(value).strip() if isinstance(value, str) else value

def split_detail(value):
    if value is None:
        return None, None
    parts = re.findall(r'〖(.*?)〗', str(value))
    return re.sub(r'〖.*?〗', '', str(value)).strip(), '；'.join(parts) or None

source_book = openpyxl.load_workbook(SOURCE, read_only=True, data_only=False)
source_rows = list(source_book.active.values)
headers, raw = source_rows[0], source_rows[1:]
assert len(headers) == 103 and len(set(headers)) == 103
assert not any(isinstance(x, str) and x.startswith('=') for row in raw for x in row)

# Each tuple maps one source column to a stable field name and a Chinese label.
meta = []
def add(name, label, group, dtype='类别', unit='', note=''):
    meta.append(dict(name=name, label=label, group=group, dtype=dtype, unit=unit, note=note))

add('respondent_id', '问卷序号', '答卷信息', '标识符', note='保留原序号，不重新编号')
add('submitted_at', '提交答卷时间', '答卷信息', '日期时间', note='原表未注明时区，按原记录时间保留')
add('duration_value', '答卷所用时间', '答卷信息', '数值', '原表未注明', '未换算为秒或分钟')
for name, label in [('gender','性别'),('age_band','年龄段'),('department','院系'),('class_name','班级'),('grade','年级'),('residence','学期居住地点'),('owned_transport','拥有交通工具'),('shared_bike_use','共享单车使用'),('monthly_spend_band','每月开销档位')]:
    add(name,label,'基本信息', note='多选项以原分隔符┋保留' if name=='owned_transport' else '')
activities = [('study','学习科研'),('society','社工社团'),('leisure','休闲娱乐'),('work','实习或工作'),('family','家庭生活'),('sleep','睡眠')]
for period, label in [('weekday','工作日'),('restday','休息日')]:
    for key, activity in activities:
        add(f'{period}_{key}_band',f'{label}每日{activity}时间档位','活动时间分配','有序类别','小时档位','保留区间，不取中点；无表示无该活动')
add('mobile_operator','手机运营商','基本信息',note='多选项以原分隔符┋保留')
for key,label in [('shopping_online','日用品线上购买'),('shopping_oncampus','日用品校内线下购买'),('shopping_offcampus','日用品校外线下购买'),('medical_oncampus','校内就医'),('medical_offcampus','校外就医'),('study_oncampus','校内自习'),('study_offcampus','校外自习'),('exercise_oncampus','校内锻炼'),('exercise_offcampus','校外锻炼')]:
    add(key+'_pct',label+'比例','日常活动','数值','%（0–100）','保留0–100刻度，不缩放为0–1')
daily_activities=[('shopping','购买日用品'),('medical','看病就医'),('study','自习'),('exercise','锻炼')]
time_note='分钟为依据PPT同类题推定，需核对原问卷；原表未注明单位'
for key,label in daily_activities:
    add('daily_'+key+'_activity_time',label+'校外单次活动时长','日常出行','数值','分钟（推定）',time_note)
for key,label in [daily_activities[i] for i in [0,2,3]]:
    add('daily_'+key+'_spend',label+'校外单次消费','日常出行','数值','元（推定）','依据PPT同类题推定，需核对原问卷；原表缺少就医消费字段')
for key,label in daily_activities:
    add('daily_'+key+'_mode',label+'校外交通方式','日常出行',note='保留不适用；打车人数保留在〖〗内')
for suffix,label2 in [('travel_time','实际单程出行时长'),('max_travel_time','最长可接受单程出行时长')]:
    for key,label in daily_activities:
        add('daily_'+key+'_'+suffix,label+label2,'日常出行','数值','分钟（推定）',time_note)
for letter,label in [('a','近距离5km以内'),('b','中距离5–10km'),('c','远距离10km以上')]:
    add('leisure_'+letter+'_destination',label+'常去目的地','休闲出行',note='距离档位沿用原题；5km与10km边界措辞保留原问卷口径')
add('leisure_choice','三个目的地中最常去的地点','休闲出行',note='地点A/B/C分别对应原表Q38/Q39/Q40；其他及其补充文本原样保留')
for suffix,label,dtype,unit,note in [('attraction','吸引力','有序类别','','不擅自赋分'),('reason','主要吸引原因','类别','','保留原选项及补充文本'),('activity_time','每次活动时长','数值','分钟（推定）',time_note)]:
    for letter in 'abc':
        add(f'leisure_{letter}_{suffix}',f'地点{letter.upper()}{label}','休闲出行',dtype,unit,note)
add('leisure_satisfaction','出校活动时长满足需求程度','休闲出行','有序类别',note='不擅自赋分')
for suffix,label,dtype,unit,note in [('spend','平均活动消费','数值','元（推定）','不含路上花费；单位依据PPT同类题推定'),('mode','主要出行方式','类别','','保留打车人数补充文本'),('travel_time','实际单程出行时长','数值','分钟（推定）',time_note),('max_travel_time','最大可接受单程出行时长','数值','分钟（推定）',time_note),('travel_cost','单人单程出行费用','数值','元（推定）','单位依据PPT同类题推定'),('max_travel_cost','最高可接受单人单程出行费用','数值','元（推定）','单位依据PPT同类题推定'),('reliability_pct','实际出行可靠性','数值','%（0–100）','次数占比，保留0–100刻度'),('min_reliability_pct','最低可接受可靠性','数值','%（0–100）','次数占比，保留0–100刻度')]:
    for letter in 'abc':
        add(f'leisure_{letter}_{suffix}',f'地点{letter.upper()}{label}','休闲出行',dtype,unit,note)
for rank in [1,2]:
    for suffix,label,dtype,unit,note in [('location','订餐地点','类别','','保留不点外卖/没有第二个点外卖的地点'),('frequency','订餐频率','有序类别','','保留频率档位，不估算周频次'),('category','最常订购品类','类别','',''),('reasons','订餐原因','多选类别','','多选项以原分隔符┋保留'),('cost','每单平均花费','数值','元','依据PPT外卖每单平均花费题')]:
        add(f'delivery_{rank}_{suffix}',f'第{rank}常点外卖地点：{label}','外卖订餐',dtype,unit,note)
add('delivery_platform','主要外卖平台','外卖订餐')
add('delivery_max_eta','可接受软件预估送达时长上限','外卖订餐','数值','分钟','依据PPT外卖送达时长题')
assert len(meta)==103, len(meta)
names=[m['name'] for m in meta]
assert len(set(names))==103

clean=[];missing=[];changes=Counter();issues=[]
def issue(row, scope, code, fields, values, description):
    issues.append([row['respondent_id'],row['source_excel_row'],scope,code,'待核查',fields,values,description])
for source_row, vals in enumerate(raw,2):
    row={'source_excel_row':source_row}
    for i,(m,value) in enumerate(zip(meta,vals)):
        original=value
        value=norm(value)
        if value!=original: changes['文本解码或首尾空白清理']+=1
        if value is None or value in ('','(跳过)','没有相关信息'):
            reason='原始空白' if value in (None,'') else ('问卷跳过' if value=='(跳过)' else '没有相关信息')
            missing.append([str(vals[0]),source_row,m['name'],headers[i],reason,original])
            value=None
        elif m['dtype']=='数值':
            try:
                n=float(value)
                value=int(n) if n.is_integer() else n
                if isinstance(original,str): changes['数值文本转数值']+=1
            except (ValueError,TypeError):
                issue({'respondent_id':str(vals[0]),'source_excel_row':source_row},m['group'],'numeric_parse',m['name'],str(original),'数值字段无法解析，保留原值')
        elif m['dtype']=='日期时间':
            value=datetime.strptime(str(value),'%Y/%m/%d %H:%M:%S').isoformat(sep=' ')
            changes['日期格式标准化']+=1
        elif m['dtype']=='标识符':
            value=str(value)
        row[m['name']]=value
    clean.append(row)

id_counts=Counter(r['respondent_id'] for r in clean)
for row in clean:
    if id_counts[row['respondent_id']]>1:
        issue(row,'答卷信息','duplicate_id','respondent_id',row['respondent_id'],'原问卷序号重复，未删除')
    for m in meta:
        value=row[m['name']]
        if m['dtype']=='数值' and isinstance(value,(int,float)):
            if value<0:
                issue(row,m['group'],'negative_value',m['name'],str(value),'数值为负，保留原值待核查')
            if m['unit']=='%（0–100）' and not 0<=value<=100:
                issue(row,m['group'],'percentage_range',m['name'],str(value),'比例超出0–100')
    for label,fields in [('shopping',['shopping_online_pct','shopping_oncampus_pct','shopping_offcampus_pct']),('medical',['medical_oncampus_pct','medical_offcampus_pct']),('study',['study_oncampus_pct','study_offcampus_pct']),('exercise',['exercise_oncampus_pct','exercise_offcampus_pct'])]:
        values=[row[f] for f in fields]
        if all(isinstance(x,(int,float)) for x in values) and abs(sum(values)-100)>0.01:
            issue(row,'日常活动','share_sum_not_100',','.join(fields),json.dumps(values),f'{label}比例合计为{sum(values)}%，需核查零值/填报口径，未强制归一')
    for key,label in daily_activities:
        prefix='daily_'+key+'_'
        mode,_=split_detail(row[prefix+'mode'])
        fields=[prefix+x for x in ['activity_time','travel_time','max_travel_time']]
        if prefix+'spend' in row:fields.append(prefix+'spend')
        if mode=='不适用' and any(isinstance(row[f],(int,float)) and row[f]>0 for f in fields):
            issue(row,'日常出行','not_applicable_positive',prefix+'mode,'+','.join(fields),json.dumps([row[prefix+'mode']]+[row[f] for f in fields],ensure_ascii=False),f'{label}交通方式不适用，但相关时长/花费存在正值')
        if row[prefix+'max_travel_time']<row[prefix+'travel_time']:
            issue(row,'日常出行','time_tolerance_below_actual',prefix+'travel_time,'+prefix+'max_travel_time',str([row[prefix+'travel_time'],row[prefix+'max_travel_time']]),f'{label}可接受最长时间小于实际时间')
    for letter in 'abc':
        prefix='leisure_'+letter+'_'
        for actual,limit,code,desc in [('travel_time','max_travel_time','time_tolerance_below_actual','最大可接受时长小于实际时长'),('travel_cost','max_travel_cost','cost_tolerance_below_actual','最高可接受费用小于实际费用'),('min_reliability_pct','reliability_pct','reliability_tolerance_above_actual','最低可接受可靠性大于实际可靠性')]:
            if row[prefix+limit]<row[prefix+actual]:
                issue(row,'休闲出行',code,prefix+actual+','+prefix+limit,str([row[prefix+actual],row[prefix+limit]]),f'地点{letter.upper()}：{desc}，保留原值')
    for rank,sentinel in [(1,'不点外卖'),(2,'没有第二个点外卖的地点')]:
        fields=[f'delivery_{rank}_'+s for s in ['frequency','category','reasons','cost']]
        if row[f'delivery_{rank}_location']==sentinel and any(row[f] is not None for f in fields):
            issue(row,'外卖订餐','delivery_skip_conflict',f'delivery_{rank}_location,'+','.join(fields),json.dumps([row[f'delivery_{rank}_location']]+[row[f] for f in fields],ensure_ascii=False),'表示无该订餐地点，但后续题仍有填写')

wide_headers=['respondent_id','source_excel_row']+names[1:]
wide_rows=[[r[f] for f in wide_headers] for r in clean]
save_csv('问卷整理.csv',wide_headers,wide_rows)
distribution = []
for band in ('a', 'b', 'c'):
    counts = Counter(split_detail(row[f'leisure_{band}_destination'])[0] for row in clean)
    for place, count in counts.most_common():
        distribution.append([band, place, count, count / len(clean)])
save_csv('休闲目的地分布.csv', ['target', 'destination', 'n', 'share'], distribution)

daily_headers=['respondent_id','source_excel_row','activity','mode_raw','mode','taxi_passengers','mode_detail','activity_time','spend','spend_field_available','travel_time','max_travel_time','offcampus_share_pct','activity_time_unit','spend_unit','travel_time_unit']
daily=[]
for r in clean:
    for key,label in daily_activities:
        p='daily_'+key+'_';mode,detail=split_detail(r[p+'mode'])
        taxi=int(detail) if mode=='打车' and detail and detail.isdigit() else None
        daily.append([r['respondent_id'],r['source_excel_row'],label,r[p+'mode'],mode,taxi,detail,r[p+'activity_time'],r.get(p+'spend'),int(p+'spend' in r),r[p+'travel_time'],r[p+'max_travel_time'],r[key+'_offcampus_pct'],'分钟（推定）','元（推定）','分钟（推定）'])
save_long_table('日常出行长表.csv',daily_headers,daily)

leisure_headers=['respondent_id','source_excel_row','alternative','distance_band','destination_raw','destination','destination_detail','choice_raw','choice_in_abc','chosen','attraction','reason','activity_time','spend','mode_raw','mode','taxi_passengers','mode_detail','travel_time','max_travel_time','travel_cost','max_travel_cost','reliability_pct','min_reliability_pct','time_unit','money_unit']
leisure=[]
for r in clean:
    in_abc=r['leisure_choice'] in ['地点A','地点B','地点C']
    for letter,band in [('a','5km以内'),('b','5–10km'),('c','10km以上')]:
        p=f'leisure_{letter}_';destination,detail=split_detail(r[p+'destination'])
        mode,mode_detail=split_detail(r[p+'mode'])
        taxi=int(mode_detail) if mode=='打车' and mode_detail and mode_detail.isdigit() else None
        leisure.append([r['respondent_id'],r['source_excel_row'],letter.upper(),band,r[p+'destination'],destination,detail,r['leisure_choice'],int(in_abc),int(r['leisure_choice']=='地点'+letter.upper()) if in_abc else None,r[p+'attraction'],r[p+'reason'],r[p+'activity_time'],r[p+'spend'],r[p+'mode'],mode,taxi,mode_detail]+[r[p+s] for s in ['travel_time','max_travel_time','travel_cost','max_travel_cost','reliability_pct','min_reliability_pct']]+['分钟（推定）','元（推定）'])
save_long_table('休闲目的地长表.csv',leisure_headers,leisure)

delivery_headers=['respondent_id','source_excel_row','location_rank','location_status','location_raw','location_type','location_detail','frequency','category','reasons_raw','mean_cost_yuan','platform','max_eta_minutes']
delivery=[]
for r in clean:
    for rank in [1,2]:
        p=f'delivery_{rank}_';location=r[p+'location'];kind,detail=split_detail(location)
        status='有订餐地点'
        if location=='不点外卖': status='不点外卖'
        elif location=='没有第二个点外卖的地点':status='无第二地点'
        elif location is None:status='问卷跳过' if rank==2 and r['delivery_1_location']=='不点外卖' else '地点信息缺失'
        delivery.append([r['respondent_id'],r['source_excel_row'],rank,status,location,kind,detail]+[r[p+s] for s in ['frequency','category','reasons','cost']]+[r['delivery_platform'],r['delivery_max_eta']])
save_long_table('外卖地点长表.csv',delivery_headers,delivery)

multi=[]
for r in clean:
    for field in ['owned_transport','mobile_operator','delivery_1_reasons','delivery_2_reasons']:
        if r[field] is None:continue
        for order,option in enumerate(r[field].split('┋'),1):
            value,detail=split_detail(option)
            multi.append([r['respondent_id'],r['source_excel_row'],field,order,option,value,detail])
save_long_table('多选选项长表.csv',['respondent_id','source_excel_row','field','option_order','option_raw','option','option_detail'],multi)

missing_counts=Counter(r[2] for r in missing)
dict_headers=['字段名','中文含义','模块','数据类型','单位','原Excel列号','原始题号','原始表头','非缺失数','缺失数','缺失率','非缺失不同值数','说明']
dictionary=[]
for i,m in enumerate(meta):
    vals=[r[m['name']] for r in clean if r[m['name']] is not None]
    question=re.match(r'^(\d+)、',headers[i])
    dictionary.append([m['name'],m['label'],m['group'],m['dtype'],m['unit'],i+1,question.group(1) if question else '',headers[i],len(vals),missing_counts[m['name']],missing_counts[m['name']]/len(clean),len(set(vals)),m['note']])
dictionary.insert(1,['source_excel_row','原始Excel行号','答卷信息','整数','行号',None,'','新增追溯字段',len(clean),0,0,len(clean),'源文件第1行为表头，数据自第2行起'])
save_csv('字段字典.csv',dict_headers,dictionary)
save_csv('缺失值记录.csv',['respondent_id','source_excel_row','field','source_header','missing_reason','source_value'],missing,audit=True)
issue_headers=['问卷序号','原Excel行号','模块','规则编码','状态','涉及字段','原值','核查原因']
save_csv('待核查记录.csv',issue_headers,issues,audit=True)

value_rows=[]
for m in meta:
    if m['dtype'] not in ['类别','有序类别','多选类别']:continue
    counts=Counter(r[m['name']] for r in clean if r[m['name']] is not None)
    for value,count in counts.most_common():
        value_rows.append([m['name'],m['label'],value,count,count/sum(counts.values())])
save_csv('类别取值字典.csv',['字段名','中文含义','实际取值','出现次数','占本字段非缺失数比例'],value_rows)

issue_counts=Counter((r[2],r[3],r[7].split('，')[0] if r[3]=='numeric_parse' else '') for r in issues)
rule_desc={
 'duplicate_id':'问卷序号重复', 'numeric_parse':'数值字段无法解析', 'negative_value':'数值小于0', 'percentage_range':'比例超出0–100',
 'share_sum_not_100':'同一活动的渠道/地点比例合计不为100%', 'not_applicable_positive':'交通方式不适用但相关时长/花费有正值',
 'time_tolerance_below_actual':'最长可接受出行时长小于实际时长', 'cost_tolerance_below_actual':'最高可接受费用小于实际费用',
 'reliability_tolerance_above_actual':'最低可接受可靠性大于实际可靠性', 'delivery_skip_conflict':'无订餐地点但后续题仍有填答'}
quality_rows=[]
for code,description in rule_desc.items():
    for group in ['答卷信息','日常活动','日常出行','休闲出行','外卖订餐']:
        matches=[r for r in issues if r[3]==code and r[2]==group]
        if matches:quality_rows.append([group,code,description,len(matches),len(set(r[0] for r in matches)),'保留原值，待核查'])
if not quality_rows:quality_rows=[['全部','none','本轮规则未发现待核查记录',0,0,'']]

dates=[r['submitted_at'] for r in clean]
stats={
 'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
 'source_rows':len(raw),'source_columns':len(headers),'clean_rows':len(clean),'clean_columns':len(wide_headers),
 'unique_ids':len(id_counts),'duplicate_ids':sum(v-1 for v in id_counts.values()),'duplicate_full_rows':len(raw)-len(set(raw)),
 'date_min':min(dates),'date_max':max(dates),'missing_cells':len(missing),'missing_reasons':dict(Counter(x[4] for x in missing)),
 'transform_counts':dict(changes),'daily_rows':len(daily),'leisure_rows':len(leisure),'delivery_rows':len(delivery),'multi_rows':len(multi),
 'choice_in_abc':sum(r['leisure_choice'] in ['地点A','地点B','地点C'] for r in clean),
 'issue_rows':len(issues),'issue_respondents':len(set(r[0] for r in issues)),
 'issue_counts':dict(Counter(r[3] for r in issues)),'no_delivery':sum(r['delivery_1_location']=='不点外卖' for r in clean),
 'second_location':sum(r['delivery_2_location'] not in [None,'没有第二个点外卖的地点','不点外卖'] for r in clean),
 'duration_min':min(r['duration_value'] for r in clean),'duration_max':max(r['duration_value'] for r in clean)}

if AUDIT_DIR is not None:
    payload={'headers':wide_headers,'rows':wide_rows,'dictionary_headers':dict_headers,'dictionary':dictionary,'quality_headers':['模块','规则编码','核查规则','触发记录数','涉及问卷数','处理'],'quality':quality_rows,'issue_headers':issue_headers,'issues':issues,'stats':stats}
    (AUDIT_DIR/'prepared.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
    (AUDIT_DIR/'stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')

assert len(clean)==2633 and len(id_counts)==len(clean)
assert len(daily)==len(clean)*4 and len(leisure)==len(clean)*3 and len(delivery)==len(clean)*2
assert len(missing)==10934
assert sum(1 for x in leisure if x[9]==1)==stats['choice_in_abc']
assert all(len(r)==len(leisure_headers) for r in leisure)
assert all(len(r)==len(delivery_headers) for r in delivery)
assert all(len(r)==len(daily_headers) for r in daily)
print(json.dumps(stats,ensure_ascii=False))
