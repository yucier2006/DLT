import ledger as l
import support as s
import scores
import pandas as pd
import numpy as np
from engine import sha

d=l.load(s.OUT)
m=l.read(s.OUT/'summary.json')
assert sha(s.DATA)==m['history_sha256']
assert sha(s.ROOT/'engine.py')==m['engine_sha256']
if sha(s.ROOT/'worker.py') != m.get('worker_sha256'):
    raise ValueError('训练代码有变化，请运行完整回测。')
logs=l.logs(s.OUT,d)
daily=pd.read_csv(s.OUT/'daily_backtest.csv',dtype={'issue':str})
with np.load(s.OUT/'predictions.npz',allow_pickle=False) as f:
    assert f['issues'].tolist()==d.issue.tolist()[2463:]
    assert set(f.files)==set(m['models'])|{'issues'} and len(m['models'])==21
    r=dict(pred={k:f[k] for k in m['models']},importance=[],weights=[])
    tables=scores.backtest(d,r)
    tables.update(scores.forward(d,logs))
    for name in ['daily_backtest','backtest','recent','comparison','forecast_scores','forecast_paired','pick_scores','forecast_windows','forecast_cumulative','reference_scores']:
        a=tables[name].reset_index(drop=True)
        b=pd.read_csv(s.OUT/(name+'.csv'),dtype={'issue':str,'start':str,'end':str})
        if a.empty and b.empty and list(a)==list(b): continue
        pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-12,rtol=1e-12)
import awards
assert awards.inspect(s.OUT,d,logs)==m['awards']==l.read(s.OUT/"awards.json")
for a in m['awards']:
    sub=tables['pick_scores'].loc[lambda q:q.issue==a['issue']]
    assert sub[['front_hits','back_hits']].values.tolist()==[[len(x['f']),len(x['b'])] for x in a['rows']]
print(f"校验通过，{len(d)} 期历史，21 项模型与基准，{len(daily)} 条回测记录。")

from DLT_Picks import groups,html
if m['picks']:
    rec=logs[l.NEW][m['upcoming']]
    assert l.enc(groups(rec))==l.enc(m['picks'])
    assert (s.OUT/'picks'/('DLT_'+m['upcoming']+'.html')).read_bytes()==html(rec,groups(rec)).encode()
print("分区评分、冻结概率和参考组合已核对。")
