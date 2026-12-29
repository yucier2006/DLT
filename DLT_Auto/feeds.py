"""Read only public draw pages. No local data is sent to a source."""
import re
from concurrent.futures import ThreadPoolExecutor
import ledger as l
import support as s

JS="https://api.js-lottery.com/wfzq/dlt/data"
FIVE="https://open.500.com/iframe/kaijiang/dlt.php?expect="

def js_history(blob):
    rows={}
    for tr in re.findall(r'<tr\b[^>]*>(.*?)</tr>',blob.decode('utf8'),re.S|re.I):
        cells=[re.sub('<[^>]*>',' ',c).strip() for c in re.findall(r'<td\b[^>]*>(.*?)</td>',tr,re.S|re.I)]
        if len(cells)<3 or not re.fullmatch(r'[0-9]{5}',cells[1]):
            continue
        date,i,nums=cells[:3]
        if i in rows or not re.fullmatch(r'\d{1,2}(?:\s+\d{1,2}){6}',nums):
            raise ValueError('江苏体彩表格格式异常')
        rows[i]=(date,*map(int,nums.split()))
    return rows

def five(blob):
    try: html=blob.decode('utf8')
    except UnicodeError: html=blob.decode('gb18030')
    title=re.search(r'<title>[^<]*超级大乐透\s*(\d{5})期开奖',html)
    date=re.search(r'开奖日期[：:]\s*(\d{4})年(\d{1,2})月(\d{1,2})日',html)
    balls=re.findall(r'<li\s+class="ball_(red|blue)">\s*(\d{1,2})\s*</li>',html)
    if not title or not date or [x for x,n in balls]!=['red']*5+['blue']*2:
        raise ValueError("500 页面未公布或格式变化")
    return {title[1]:('%04d-%02d-%02d'%tuple(map(int,date.groups())),*[int(n) for c,n in balls])}

def fetch(url,parse):
    data=parse(s.get_bytes(url))
    if not data or any(not re.fullmatch('[0-9]{5}',i) for i in data):
        raise ValueError('无有效期号')
    return data

def collect(d):
    last=d.issue.iloc[-1]
    jobs=[('江苏体彩',JS,js_history),('历史 CSV',s.PRIMARY,s.csv_archive),('历史 JSON',s.CHECK,s.json_archive)]
    sources={}
    notes=[]
    with ThreadPoolExecutor(5) as pool:
        def read(tasks):
            pending=[(name,url,pool.submit(fetch,url,fn)) for name,url,fn in tasks]
            for name,url,f in pending:
                try: rows=f.result()
                except Exception as e:
                    notes.append(f'{name} 未读到有效数据（{type(e).__name__}）')
                    continue
                if url.startswith(FIVE) and url[-5:] not in rows:
                    notes.append('500 期号不匹配，忽略')
                    continue
                sources[url]=rows
                notes.append(f'{name} {max(rows)}')
        read(jobs)
        issues=sorted({i for src in sources.values() for i in src if i>last})
        targets=[last]+issues[-5:]
        if l.now()>=l.cutoff(l.target(d)[1]) and not issues:
            targets.append(l.target(d)[0])
        read([('500',FIVE+i,five) for i in targets])
    return sources,' · '.join(notes)

def consensus(d,sources):
    last=d.issue.iloc[-1]
    known={r[0]:r[1:] for r in d.itertuples(index=False,name=None)}
    votes={}
    for url,rows in sources.items():
        for i,row in rows.items():
            if i in known and row!=known[i]:
                raise ValueError('与本地历史冲突 '+i)
            if i>=last:
                votes.setdefault(i,[]).append((url,row))
    a,b,proof={},{},{}
    if last not in votes:
        raise ValueError("未覆盖本地末期")
    for i,items in sorted(votes.items()):
        if len({r for url,r in items})!=1:
            raise ValueError('来源冲突 '+i)
        if len(items)<2:
            raise ValueError('缺少第二来源 '+i)
        if JS not in dict(items):
            raise ValueError('尚缺江苏体彩确认 '+i)
        if i>last and items[0][1][0]==str(l.now().date()) and l.now()<l.cutoff(l.now().date()):
            raise ValueError('当天数据早于本程序核验时限')
        a[i],b[i]=items[0][1],items[1][1]
        if i>last:
            proof[i]=[url for url,row in items]
    return a,b,proof

def refresh(out,d):
    sources,notes=collect(d)
    print(notes,flush=True)
    try:
        fresh=l.sync(out,d,*consensus(d,sources))
    except (ValueError,KeyError,TypeError,OSError) as e:
        return l.load(out),False,f'核验未完成，暂停新冻结。{e}。{notes}'
    return fresh,True,f'交叉核验至 {fresh.issue.iloc[-1]} 期，新增 {len(fresh)-len(d)} 期。{notes}'
