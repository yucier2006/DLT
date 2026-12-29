"""Check only the six reproducible groups of pre-draw V2.2.2 records."""
import datetime as dt
import html
import re
import subprocess
import sys
from pathlib import Path
import ledger as l
import support as s
import feeds
import DLT_Picks as picks

LEVEL={(5,2):1,(5,1):2,(5,0):3,(4,2):3,(4,1):4,(4,0):5,
       (3,2):5,(3,1):6,(2,2):6,(3,0):7,(2,1):7,(1,2):7,(0,2):7}
LABEL=['未中奖']+[n+'等奖' for n in '一二三四五六七']
SITE='https://www.js-lottery.com'
DETAIL=re.compile(r'https://(?:api|www)\.js-lottery\.com/cms/post-[0-9]+\.html')

def tables(blob):
    for tr in re.findall(r'<tr\b[^>]*>(.*?)</tr>',blob.decode('utf8'),re.I|re.S):
        cells=[html.unescape(re.sub('<[^>]*>','',c)).strip() for c in re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>',tr,re.I|re.S)]
        if cells: yield cells,tr

def article(blob,issue,date,draw,url):
    source=blob.decode('utf8')
    if not DETAIL.fullmatch(url) or '超级大乐透第'+issue+'期开奖公告' not in source:
        raise ValueError('公告期号不符')
    match=re.search(r'开奖日期[：:]\s*(\d{4})年(\d{1,2})月(\d{1,2})日',source)
    if not match or str(dt.date(*map(int,match.groups())))!=date:
        raise ValueError('公告日期不符')
    verified=False
    values={}
    for c,_ in tables(blob):
        if '本期开奖号码' in c[0]:
            if verified or len(c)!=3 or any(len(v.split())!=k for v,k in zip(c[1:],[5,2])) or [int(x) for v in c[1:] for x in v.split()]!=draw:
                raise ValueError('公告实开号码不符')
            verified=True
        if c[0].endswith('等奖'):
            if c[0] not in LABEL[1:] or c[0] in values:
                raise ValueError('奖级有变，请核查规则')
            n=LABEL.index(c[0])
            if (n<=2 and (len(c)!=5 or c[1]!='基本')) or (n>2 and len(c)!=4):
                raise ValueError('奖级表结构变化')
            amount=c[-2].replace(',','').replace(' ','')
            if re.fullmatch(r'[1-9]\d*元',amount):
                values[c[0]]=int(amount[:-1])
            elif amount in ('---','—','0元','-'):
                values[c[0]]=None
            else:
                raise ValueError('无法确认单注奖金')
    if not verified or set(values)!=set(LABEL[1:]):
        raise ValueError('公告信息不完整')
    return dict(issue=issue,date=date,draw=draw,source=url,amounts=values)

def get_proof(issue,date,draw,index):
    if not index:
        for url in [SITE+'/wfzq/dlt/data',feeds.JS]:
            try:
                for c,tr in tables(s.get_bytes(url)):
                    if len(c)<4 or not re.fullmatch(r'\d{5}',c[1]):continue
                    link=re.search(r'href=["\x27](/cms/post-\d+\.html)',tr)
                    if link: index[c[1]]=link[1]
                if issue in index:break
            except (OSError,ValueError):continue
    if issue not in index:raise ValueError('未找到该期公告')
    for host in [SITE,'https://api.js-lottery.com']:
        url=host+index[issue]
        try: raw=s.get_bytes(url)
        except OSError:continue
        return article(raw,issue,date,draw,url)
    raise ValueError('公告暂不可用')

def inspect(out,d,logs,online=False):
    index={}
    result=[]
    positions={i:j for j,i in enumerate(d.issue)}
    for issue,record in sorted(logs[l.NEW].items()):
        if issue not in positions: continue
        row=d.iloc[positions[issue]]
        nums=list(map(int,row.iloc[2:]))
        date=str(row.date)
        path=out/'official'/f'{issue}.json'
        proof=None
        if path.exists():
            proof=l.read(path)
            digest=proof.pop('checksum')
            if (l.digest(l.enc(proof).encode())!=digest or proof['issue']!=issue
                or proof['date']!=date or proof['draw']!=nums or not DETAIL.fullmatch(proof['source'])):
                raise ValueError('奖金凭据与开奖数据不符 '+issue)
        elif online:
            try:
                proof=get_proof(issue,date,nums,index)
            except (ValueError,OSError) as err:
                print(issue,'奖金待核',err,flush=True)
            if proof:
                l.once(path,l.enc(dict(**proof,checksum=l.digest(l.enc(proof).encode()))).encode())
        rows=[]
        for j,(front,back) in enumerate(picks.groups(record),1):
            f=sorted(set(front)&set(nums[:5]))
            b=sorted(set(back)&set(nums[5:]))
            level=LEVEL.get((len(f),len(b)),0)
            amount=(proof['amounts'][LABEL[level]] if proof else None) if level else 0
            rows.append(dict(group=j,front=front,back=back,f=f,b=b,level=level,amount=amount))
        winners=[x for x in rows if x['level']]
        total=None if any(x['amount'] is None for x in winners) else sum(x['amount'] for x in winners)
        result.append(dict(issue=issue,date=date,draw=nums,source=proof['source'] if proof else None,
                           rows=rows,total=total,count=len(winners),locked_at=record['created_at']))
    return result

def message(r):
    wins=[f"第{x['group']}组 {len(x['f'])}+{len(x['b'])} {LABEL[x['level']]}" for x in r['rows'] if x['level']]
    if not wins:return f"第{r['issue']}期 · 六组均未中奖"
    amount='金额待核' if r['total'] is None else f"基本投注各1倍合计 {r['total']:,} 元"
    return f"第{r['issue']}期 · "+'，'.join(wins)+' · '+amount

def notify(out,items):
    for r in items:
        print(message(r),flush=True)
        if sys.platform!='darwin' or not r['count'] or r['total'] is None:continue
        key=out/'notified'/f"{r['issue']}.txt"
        if key.exists(): continue
        script='on run argv\n display notification (item 1 of argv) with title "大乐透 · 锁定组合中奖"\nend run'
        try:
            subprocess.run(['/usr/bin/osascript','-e',script,message(r)],check=True,timeout=10)
            l.once(key,message(r).encode())
        except (OSError,subprocess.SubprocessError) as err:
            print('Mac 通知未发送，请查看报告。',err)

def render(items,meta):
    def one(r):
        def zone(values,hits):
            return ' '.join(('<b class="hit">%02d</b>' if n in hits else '<span>%02d</span>')%n for n in values)
        parts=[]
        for x in r['rows']:
            amt='待核' if x['amount'] is None else (f"{x['amount']:,} 元" if x['amount'] else '—')
            which='won' if x['level'] else ''
            parts.append(f"""<tr class="{which}"><td>{x['group']}</td><td>{zone(x['front'],x['f'])}</td>
              <td>{zone(x['back'],x['b'])}</td><td>{len(x['f'])}+{len(x['b'])}</td><td>{LABEL[x['level']]}</td><td>{amt}</td></tr>""")
        url=f"""<a href="{r['source']}">核对官方开奖公告</a>""" if r['source'] else '奖金表待核验'
        return f"""<div class="prize"><h2>{message(r)}</h2>
        <p>{r['date']}　实开 <strong>{picks.numbers(r['draw'][:5])}　+　{picks.numbers(r['draw'][5:])}</strong></p>
        <div class="scroll"><table><thead><tr><th>组</th><th>前区</th><th>后区</th><th>命中</th><th>奖级</th><th>单注奖金</th></tr></thead>
        <tbody>{''.join(parts)}</tbody></table></div><small>深色数字为命中号码。按每组基本投注 1 倍核对，不含追加、派奖及税费。实际兑奖请核对彩票。{url}</small>
        <p><small>冻结于北京时间 {r['locked_at'][:19].replace('T',' ')}</small></p></div>"""
    if not items:return '<section>暂无开奖前锁定且已开奖的六组记录。</section>'
    newest=items[-1]
    note='' if newest['issue']==meta['last_issue'] else f"""<p>第 {meta['last_issue']} 期无提前锁定的组合，以下是最近一次有记录的核对。</p>"""
    history=''.join(f"""<details><summary>{message(r)}</summary>{one(r)}</details>""" for r in items[-11:-1][::-1])
    return """<section><style>.prize .hit{border-radius:5px;padding:3px;background:#075a59;color:white}.prize td{font-variant-numeric:tabular-nums;text-align:center;padding:9px 6px}.prize tr.won td{font-weight:bold;background:#fff0cf;color:#754000}.prize h2{color:#075a59}.prize span{color:#455b68} .prize small{color:#435b69}</style>"""+note+one(newest)+history+'</section>'
