"""First 30 forward pairs. Called after the production snapshot passes check.py."""
import datetime as dt, html, json, os, sys, tempfile, subprocess, math
from pathlib import Path
import numpy as np
import ledger as l
import support as s

ROOT=Path(__file__).resolve().parent
U=np.repeat([5/35,2/12],[35,12])
MAIN=('V2.2.3','V2.3','Uniform')
OTHER=('LightGBM','CatBoost','PseudoBMA')
PROTOCOL='paired-30-cal100-v1'
def require(cond,reason):
    if not cond: raise ValueError(reason)
def check(p):
    a=np.array(p,float)
    require(a.shape==(47,) and np.isfinite(a).all() and min(a)>=0 and max(a)<=1 and
            abs(sum(a[:35])-5)<1e-6 and abs(sum(a[35:])-2)<1e-6,'边际概率错误')
    return a
def vec(r,m='Ensemble'):
    a=r['probabilities'][m]
    return check(a['front']+a['back'])
def labels(d):
    y=np.zeros((len(d),47))
    for i,r in enumerate(d.itertuples(index=False,name=None)):
        y[i,[int(v)-1 for v in r[2:7]]+[int(v)+34 for v in r[7:]]]=1
    return y
def shrink(series,truth,i):
    # Train strictly on past pseudo-out-of-sample probabilities.
    alphas=[]
    out=U.copy()
    for s in [slice(0,35),slice(35,47)]:
        d=series[i-100:i,s]-U[s]
        top=np.sum(d*(truth[i-100:i,s]-U[s]))
        alpha=np.clip(top/max(np.sum(d*d),1e-16),0,1)
        out[s]+=alpha*(series[i,s]-U[s])
        alphas.append(alpha)
    return out,alphas

def digest(obj):
    return l.digest(l.enc(obj).encode())

def explore(y,original):
    # Keep optional tree libraries and native processes away from production.
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        np.savez(base/'input.npz',truth=y,**original)
        py=sys.executable
        if os.environ.get('GITHUB_ACTIONS')=='true':
            subprocess.run([py,'-m','venv','--system-site-packages',str(base/'env')],check=True,timeout=60)
            py=str(base/'env/bin/python')
            subprocess.run([py,'-m','pip','install','--only-binary=:all:','--retries','1',
                'lightgbm==4.7.0','catboost==1.2.10'],check=True,timeout=150)
        subprocess.run([py,str(ROOT/'trees23.py'),str(base/'input.npz'),str(base/'extra.json')],
            cwd=tmp,check=True,timeout=150)
        obj=l.read(base/'extra.json')
        require(set(obj)==set(OTHER),'缺失实验项')
        return {m:check(obj[m]).tolist() for m in OTHER}

def make_record(d,orig,logs,out):
    i,day=l.target(d)
    require(orig['target_issue']==i and orig['data_through']==d.issue.iloc[-1],'截止期不符')
    truth=labels(d)
    with np.load(out/'predictions.npz',allow_pickle=False) as z:
        ids=z['issues'][-100:].tolist()
        require(ids==d.issue.tolist()[-100:] and len(ids)==100,'缺少校准窗口')
        series={}
        for name in orig['probabilities']:
            h=z[name][-100:].copy()
            for j,issue in enumerate(ids):
                if issue in logs:h[j]=vec(logs[issue],name)
            series[name]=np.vstack([h,vec(orig,name)])
    # Frozen forecasts take precedence over the historical warm-up cache.
    for a in series['Ensemble']:check(a)
    p,alpha=shrink(series['Ensemble'],truth[-100:],100)
    predictions={'V2.2.3':vec(orig).tolist(),'V2.3':check(p).tolist(),'Uniform':U.tolist()}
    try:predictions.update(explore(truth,series))
    except Exception as exc:
        print('::warning::附加模型不可用，仅保留主对照。',type(exc).__name__)
    created=l.now()
    if created>=l.cutoff(day):return None
    rec=dict(protocol=PROTOCOL,target_issue=i,data_through=orig['data_through'],tentative_date=str(day),
             original_checksum=orig['checksum'],dataset_sha256=orig['dataset_sha256'],
             created_at=created.isoformat(),window=[ids[0],ids[-1]],alpha=[float(v) for v in alpha],
             code=[l.digest((ROOT/file).read_bytes()) for file in ('shadow23.py','trees23.py')],
             commit=os.getenv('GITHUB_SHA','local'),probabilities=predictions)
    rec['checksum']=digest(rec)
    return rec

def verify(rec,orig,i):
    require(rec['checksum']==digest({k:v for k,v in rec.items() if k!='checksum'}),'对照记录校验失败')
    require(rec['protocol']==PROTOCOL and rec['target_issue']==i==orig['target_issue'] and
            rec['original_checksum']==orig['checksum'] and all(rec[k]==orig[k] for k in
                ('data_through','tentative_date','dataset_sha256')),'原记录不一致')
    t=dt.datetime.fromisoformat(rec['created_at'])
    require(t.tzinfo and dt.datetime.fromisoformat(orig['created_at'])<=t<=l.now()
            and t<l.cutoff(dt.date.fromisoformat(orig['tentative_date'])),'无效冻结时间')
    p=rec['probabilities']
    require(set(p) in (set(MAIN),set(MAIN+OTHER)),'对照项有误')
    for v in p.values():check(v)
    alpha=np.array(rec['alpha'])
    require(alpha.shape==(2,) and min(alpha)>=0 and max(alpha)<=1 and
            np.array_equal(p['Uniform'],U) and np.array_equal(p['V2.2.3'],vec(orig)) and
            np.allclose(p['V2.3'],U+(vec(orig)-U)*np.repeat(alpha,[35,12]),rtol=0,atol=1e-14),'校准或对照不符')
    return t

def score(rec,orig,actual,proof):
    i=actual[0]
    t=verify(rec,orig,i)
    require(t<l.cutoff(dt.date.fromisoformat(actual[1])) and proof['issue']==i and
            proof['date']==actual[1] and proof['draw']==list(actual[2:]) and proof['source']
            and proof['total'] is not None,'开奖核验不一致')
    f,b=set(actual[2:7]),set(actual[7:])
    require(len(f)==5 and len(b)==2 and 1<=min(f)<=max(f)<=35 and 1<=min(b)<=max(b)<=12,'实开异常')
    y=np.array([j in f for j in range(1,36)]+[j in b for j in range(1,13)],float)
    return dict(issue=i,date=actual[1],draw=list(actual[2:]),source=proof['source'],original_at=orig['created_at'],
       locked_at=rec['created_at'],through=rec['data_through'],checksum=rec['checksum'],
       brier={m:float(np.mean((np.array(p)-y)**2)) for m,p in rec['probabilities'].items()})

def summarize(rows):
    rows=rows[:30]
    require([r['issue'] for r in rows]==sorted({r['issue'] for r in rows}),'重复或乱序')
    stats={}
    for name in MAIN+OTHER:
        pairs=[r['brier'] for r in rows if name in r['brier']]
        if not pairs:continue
        mean=lambda m:math.fsum(x[m] for x in pairs)/len(pairs)
        stats[name]=dict(n=len(pairs),brier=mean(name),skill_pct=100*(1-mean(name)/mean('Uniform')),
                         vs_old_pp=100*(mean('V2.2.3')-mean(name))/mean('Uniform'))
    delta=[r['brier']['V2.2.3']-r['brier']['V2.3'] for r in rows]
    return dict(protocol=PROTOCOL,n=len(rows),goal=30,complete=len(rows)==30,
                better=sum(v>1e-14 for v in delta),tied=sum(abs(v)<=1e-14 for v in delta),
                worse=sum(v< -1e-14 for v in delta),stats=stats,rows=rows)

def render(data,public):
    n=data['n']
    state='首批 30 期已完成' if data['complete'] else ('已锁定第 '+data['pending']+' 期' if data['pending'] else '等待下一次有效锁定')
    title=f'双版本验证　{n} / 30　·　{state}'
    models={'Uniform':'均匀基准','PseudoBMA':'动态加权'}
    stats=''.join(f"<tr><th scope='row'>{models.get(m,m)}</th><td>{r['n']}</td><td>{r['brier']:.8f}</td><td>{r['skill_pct']:+.5f}%</td><td>{r['vs_old_pp']:+.5f}</td></tr>" for m,r in data['stats'].items())
    rows=''.join(f"<tr><th scope='row'>{r['issue']}</th><td>{r['brier']['V2.2.3']:.8f}</td><td>{r['brier']['V2.3']:.8f}</td><td>{html.escape(r['locked_at'][:16].replace('T',' '))}</td></tr>" for r in reversed(data['rows']))
    note='两版都在开奖前锁定，开奖并核验后才计分。'
    if data['complete']:
        gap=data['stats']['V2.3']['vs_old_pp']
        note=('V2.3 平均得分更好' if gap>1e-10 else 'V2.2.3 平均得分更好' if gap< -1e-10 else '两版平均得分持平')+'。30 期仅作初步比较，不自动升级。'
    if n:
        body=f"""
<div class="metrics">
<div><small>V2.3 较好</small><strong>{data['better']} 期</strong></div>
<div><small>两版持平</small><strong>{data['tied']} 期</strong></div>
<div><small>V2.2.3 较好</small><strong>{data['worse']} 期</strong></div>
</div>
<h3>平均表现</h3>
<div class="scores" tabindex="0"><table aria-label="模型平均表现"><thead><tr><th>模型</th><th>期数</th><th>Brier ↓</th><th>相对均匀 ↑</th><th>较原版 ↑（百分点）</th></tr></thead><tbody>{stats}</tbody></table></div>
<details><summary>逐期评分 · 共 {n} 期</summary>
<div class="scores" tabindex="0"><table aria-label="逐期评分"><thead><tr><th>期号</th><th>V2.2.3</th><th>V2.3</th><th>V2.3 锁定时间（北京）</th></tr></thead><tbody>{rows}</tbody></table></div></details>"""
    else:
        body='<p class="waiting">等待首期核验。这里将显示平均表现和逐期评分。</p>'
    block=f"""<section id="paired23" aria-labelledby="compare-title">
<div class="cap"><h2 id="compare-title">V2.3 双版本对比</h2><a href="#top">返回顶部 ↑</a></div>
<div class="cap track-head"><b>V2.2.3 与 V2.3</b><strong>{n} / 30 期</strong></div>
<progress aria-label="已核验期数" max="30" value="{n}"></progress>
<p><b>{state}</b>　{note}</p><p>V2.3 验证每个号码的预测概率。六组参考号码仍由 V2.2.3 提供。</p>{body}
<details><summary>评分方法与核验数据</summary>
<p>V2.2.3 使用原集成模型。V2.3 根据过去 100 期分别校准前区和后区概率。每期对 47 个号码计算预测概率与实际出现标记的均方差（Brier），越小越好。均匀基准为 0.12664640。相对得分越高越好。树模型和动态加权仅作辅助观察，按各自可用的相同期次比较。</p>
<p>两版均须在北京时间开奖日 19 点前锁定。缺少预先记录的期次跳过，保留首批 30 期结果。评分不代表中奖收益。</p>
<a href="v23.json">查看核验数据（JSON）</a></details></section>"""
    index=public/'index.html'
    original=index.read_text()
    require('<!-- comparison -->' in original,'首页模板变化')
    entry=f"""<a class="compare-jump" href="#paired23">
<span class="v23-name">V2.3 对比 <span>{n}/30 期</span></span>
<span class="v23-link">查看详情 ↓</span>
<span class="v23-state">{state} · 与 V2.2.3 同期验证</span></a>"""
    s.atomic_text(public/'v23.json',l.enc(data))
    s.atomic_text(index,original.replace('<!-- comparison -->',block,1).replace('<!-- jump -->',entry,1))
    if os.getenv('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
            print('### '+title+'\n\n'+note+'\n\n[查看报告](https://yucier2006.github.io/DLT/#paired23)',file=f)

def run(root):
    out=s.OUT
    d=l.load(out)
    records=l.logs(out,d)[l.NEW]
    actual={r[0]:r for r in d.itertuples(index=False,name=None)}
    proofs={a['issue']:a for a in l.read(out/'awards.json')}
    db=out/'shadow23'
    files=sorted((db/'locked').glob('*.json'))
    i,day=l.target(d)
    pending=None
    pairs=[]
    for f in files:
        r=l.read(f)
        key=f.stem
        verify(r,records[key],key)
        if key in actual:pairs.append(score(r,records[key],actual[key],proofs[key]))
        else:
            require(key==i,'未知期次')
            pending=key
    changed=False
    if not pending and i in records and l.now()<l.cutoff(day) and not (out/'pending.json').exists():
        rec=make_record(d,records[i],records,out)
        if rec:
            verify(rec,records[i],i)
            if l.now()<l.cutoff(day):
                l.once(db/'locked'/(i+'.json'),l.enc(rec).encode())
                changed=True
                pending=i
    summary=summarize(pairs)
    if summary['complete']:
        marker=db/'first30.json'
        if marker.exists():
            fixed=l.read(marker)
            require([r['checksum'] for r in fixed['rows']]==[r['checksum'] for r in summary['rows']]
                 and all(x['draw']==y['draw'] for x,y in zip(fixed['rows'],summary['rows'])),'首批结果异常')
            summary=fixed
        else:
            l.once(marker,l.enc(summary).encode())
            changed=True
    summary.update(through=d.issue.iloc[-1],pending=pending,total_paired=len(pairs))
    render(summary,root/'public')
    print('V2.3 已核对',summary['n'],'/ 30，待验证',pending or '无')
    return changed
