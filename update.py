"""Apply only confirmed draws, preserving every pre-draw record."""
import os,sys,subprocess,json
from pathlib import Path
root=Path(__file__).resolve().parent
app=root/'DLT_Auto'
sys.path.insert(0,str(app))
import ledger as l, support as s, feeds, awards, train, Run_DLT_V222 as project,report

def refresh():
    d=l.load(s.OUT)
    logs=l.logs(s.OUT,d)
    old={p:p.read_bytes() for p in (s.OUT/'frozen').glob('*/*.json')}
    prev=d.issue.iloc[-1]
    fresh,ok,status=feeds.refresh(s.OUT,d)
    print(status,flush=True)
    if not ok: raise RuntimeError('未通过多来源核验，本次不提交。')
    issue,day=l.target(fresh)
    records={**logs[l.PREV],**logs[l.NEW]}
    forward=issue not in records and l.now()<l.cutoff(day)
    if prev==fresh.issue.iloc[-1] and not forward:
        print('暂无新开奖。保留快照。')
        return False
    if (s.OUT/'pending.json').exists(): raise ValueError('拒绝使用手录')
    result=train.run(fresh,records,forward)
    meta,tables=project.complete(fresh,result,status,True)
    if any(not row['source'] or row['total'] is None for row in meta['awards']):
        raise ValueError('官方奖金表仍未核实。')
    if not all(p.read_bytes()==blob for p,blob in old.items()): raise ValueError('冻结记录有变化')
    if forward and issue not in l.logs(s.OUT,fresh)[l.NEW]:raise ValueError('错过时限，暂停提交')
    s.atomic_text(project.REPORT,report.render(meta,tables))
    return True

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--snapshot':
        changed=False
    else:
        changed=refresh()
    subprocess.run([sys.executable,'check.py'],cwd=app,check=True)
    subprocess.run([sys.executable,'build.py'],cwd=root,check=True)
    # V2.3 writes only the independent comparison directory and Pages files.
    try:
        import shadow23
        changed=shadow23.run(root) or changed
    except Exception:
        import traceback
        traceback.print_exc()
        print('::warning::V2.3 暂停。本次仅保留正式版。请检查运行日志。')
        index=root/'public/index.html'
        note='<p>V2.3 对照验证暂停，请查看 Actions 日志。</p>'
        s.atomic_text(index,index.read_text().replace('<div class="columns">',note+'<div class="columns">',1))
    if 'GITHUB_OUTPUT' in os.environ:
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:print('changed='+str(changed).lower(),file=f)
