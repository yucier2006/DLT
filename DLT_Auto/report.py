"""Standalone report for Mac and mobile."""
from html import escape
from datetime import datetime
import pandas as pd
import support as s
import ledger as l
import awards


def pct(v):
    return '0.00000%' if abs(v)<1e-10 else f'{v:+.5f}%'


def table(head, rows):
    cols=''.join(f'<th>{escape(x)}</th>' for x in head)
    body=''
    for row in rows:
        cls='focus' if row[0] in ('V2.2.2','Ensemble') else ''
        cells=''.join(f'<td>{escape(str(x))}</td>' for x in row)
        body+=f'<tr class="{cls}">{cells}</tr>'
    return f'<div class="scroll"><table><thead><tr>{cols}</tr></thead><tbody>{body}</tbody></table></div>'


def panel(m,t):
    from DLT_Picks import numbers
    last=m['last_numbers']
    result=numbers(last[:5])+'　+　'+numbers(last[5:])
    scores=t['forecast_scores']
    sub=scores[scores.version.isin([l.PREV,l.NEW])]
    headline=table(['期号','版本','集成 Brier ↓','相对基准','前区改善','后区改善'],[
        [a.issue,a.version,format(a.brier,'.9f'),pct(a.skill_pct),pct(a.front_skill_pct),pct(a.back_skill_pct)]
        for a in sub[sub.model=='Ensemble'].tail(10).itertuples()])
    detail=table(['期号','模型','Brier ↓','改善率','前区 Brier','后区 Brier'],[
        [a.issue,a.model,format(a.brier,'.9f'),pct(a.skill_pct),format(a.front_brier,'.9f'),format(a.back_brier,'.9f')]
        for a in sub.tail(210).itertuples()])
    w=t['forecast_windows']
    def scorecell(a):
        return f'{a.available}/{a.window} 期' if pd.isna(a.skill_pct) else pct(a.skill_pct)
    windows=table(['版本','近 30 期','近 50 期','近 100 期'],[[v]+[scorecell(a) for a in w[(w.model=='Ensemble')&(w.version==v)].itertuples()] for v in (l.PREV,l.NEW)])
    picks=''
    if m['picks']:
        sample=table(['组别','前区','后区'],[[str(n),numbers(f),numbers(b)] for n,(f,b) in enumerate(m['picks'],1)])
        picks=f"""<section><h2>第 {m['upcoming']} 期 · 六组参考组合</h2>
        <p>暂定日期 {m['next_day']}。概率于北京时间 {m['frozen_time'][:19].replace('T',' ')} 冻结，Python {m['frozen_python']}。仅使用截至第 {m['last_issue']} 期的数据。</p>
        {sample}<p>前区按集成概率排序后分成六组，后区取前六个号码依次配对。同分时按期号固定顺序。组别不代表中奖机会，开奖后按同一规则复核。</p></section>"""
    prior=t['pick_scores']
    hits=table(['期号','组别','前区命中','后区命中'],prior.tail(60).values.tolist()) if len(prior) else 'V2.2.2 尚无可核对的已开奖组合。'
    completed=sub[(sub.version==l.NEW)&(sub.model=='Ensemble')]
    analysis="尚无已开奖的 V2.2.2 冻结记录。"
    if not completed.empty:
        a=completed.iloc[-1]
        direction='低于' if a.skill_pct>1e-10 else ('高于' if a.skill_pct< -1e-10 else '等于')
        delta=f"{abs(a.skill_pct):.5f}%" if direction!='等于' else ''
        analysis=f"第 {a.issue} 期集成模型的概率误差{direction}均匀基准{delta}。累计已核对 {len(completed)} 期，平均改善率 {pct(completed.skill_pct.mean())}。"
    return f"""<section><h2>自动分析 · 截至第 {m['last_issue']} 期</h2><p class="note">{analysis} 组合是否中奖和 47 个号码的概率评分分开计算。</p>
    <p>{m['last_date']}　·　均匀基准 Brier {l.U:.9f}。正值代表概率误差减少，负值代表增加。</p>
    <h2>逐期核分 · 冻结集成</h2>{headline}
    <p>按各版本的原始概率计分。第 26148 期来自上传的 V2.2.1 文件，文件内记录的生成时间早于开奖，未取得独立时间戳。仅有概率，未将事后组合计作原始选号。</p>
    <details><summary>查看各模型逐期成绩（最多 10 期）</summary>{detail}</details>
    <h2 style="margin-top:1em">前瞻验证进度</h2>{windows}
    <p>按版本独立累计。未满窗口时仅显示已评期数，满窗后显示最近相应期数的平均改善率。单期好坏不能证明预测能力。</p>
    <details><summary>新版六组命中记录</summary>{hits}</details></section>{picks}"""


def render(m,t):
    localtime=datetime.fromisoformat(m['generated_at']).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
    system=escape(m['platform'])
    py=escape(m['versions']['python'])
    c=t['comparison'].sort_values('brier',kind='stable')
    recent=t['recent'].query('periods==500').set_index('model')
    e=c[c.model=='Ensemble'].iloc[0]
    u=c[c.model=='Uniform'].iloc[0]
    r=recent.loc['Ensemble']
    rows=[['均匀基准',f'{u.brier:.9f}',pct(0)]]
    for label,key in [('V2.1','v21'),('Claude V2.2','claude'),('原 V2.2','v22')]:
        rows.append([label,format(e[key+'_brier'],'.9f'),pct(e[key+'_skill'])])
    rows.append(['V2.2.1 · Mac 存档','0.126658504','-0.00955%'])
    rows.append(['V2.2.2',f'{e.brier:.9f}',pct(e.skill_pct)])
    versions=table(['版本或对照','Brier ↓','相对基准 ↑'],rows)
    models=table(['模型','固定 500 期','最近 500 期','固定窗 95% 区间','平均命中','同分期望命中'],[
        [a.model,pct(a.skill_pct),pct(recent.loc[a.model].skill_pct),f'{pct(a.low)} 至 {pct(a.high)}',f'{a.mean_matches:.3f}',f'{a.expected_hits:.3f}'] for a in c.itertuples()])
    cum=t['forecast_cumulative']
    rows=[]
    for v,issues in m['logged'].items():
        pending=[i for i in issues if i>m['last_issue']]
        sub=cum[(cum.version==v)&(cum.model=='Ensemble')]
        rows.append([v,'、'.join(pending) or '—',0 if sub.empty else sub.periods.iloc[0],'—' if sub.empty else pct(sub.skill_pct.iloc[0])])
    frozen=table(['版本','待开奖','已评期数','集成相对基准'],rows)
    full=table(['版本','模型','期数','平均 Brier','相对基准'],[[a.version,a.model,a.periods,f'{a.avg_brier:.9f}',pct(a.skill_pct)] for a in cum.itertuples()])
    pairs=t['forecast_paired']
    paired='尚无共同开奖期次，不能比较前瞻成绩。' if pairs.empty else table(['版本 A','版本 B','模型','共同期数','B 减 A（百分点）'],[[a.version_x,a.version_y,a.model,a.periods,round(a.avg_delta_pp,6)] for a in pairs.itertuples()])
    refs=table(['旧档期号','组别','前区','后区'],t['reference_scores'].values.tolist())
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>超级大乐透 V2.2.2 · 截至第 {m['last_issue']} 期</title>
<style>
*{{box-sizing:border-box}}body{{background:#f2f6f7;margin:auto;max-width:1030px;padding:16px;color:#183447;font:15px/1.7 -apple-system,'PingFang SC',sans-serif;font-variant-numeric:tabular-nums}}
header,section{{background:white;padding:clamp(14px,3vw,30px);border:1px solid #dce5e8;border-radius:16px;margin-bottom:16px}}header{{background:#12384a;color:white}}h1,h2,p{{margin:0 0 10px}}h1{{font-size:clamp(22px,4vw,34px)}}h2{{font-size:20px}}header small{{color:#99e0d4}}.scroll{{overflow:auto;margin:12px 0}}table{{white-space:nowrap;text-align:right;width:100%;border-collapse:separate;border-spacing:0;font-size:14px}}th,td{{padding:8px 10px;border-bottom:1px solid #e2e9ee;background:white}}th{{background:#edf3f5}}td:first-child,th:first-child{{position:sticky;left:0;text-align:left}}.focus td{{background:#e4f7f2;color:#005a54;font-weight:bold}}summary{{cursor:pointer;color:#006b62;font-weight:bold;margin-top:12px}}.note{{background:#edf6f6;padding:12px;border-left:3px solid #137970}}p{{overflow-wrap:anywhere}}@media(max-width:580px){{body{{padding:8px}}td,th{{padding:7px;font-size:13px}}}}
.draw{{font-weight:700;color:#006a68;font-size:clamp(16px,3vw,25px);word-spacing:.15em}}a{{color:#006a68}}h2{{line-height:1.4}} </style><header><small>超级大乐透　/　量化研究　/　V2.2.2 自动核奖版</small><p>本次生成时间　{localtime}<br>{system} · Python {py} · 21 项</p>
<h1>截至第 {m['last_issue']} 期 · {m['history_count']:,} 期历史</h1><p>固定 500 期集成改善率　<b>{pct(e.skill_pct)}</b><br>最近 500 期集成改善率　<b>{pct(r.skill_pct)}</b></p>
<small>{escape(m['status'])}　{escape(m['freeze_status'])}</small></header>{awards.render(m.get("awards",[]),m)}{panel(m,t)}
<section><h2>同一段历史的版本比较</h2><p>第 23098–26145 期。Brier 分数越低越好。改善率为正才表示概率误差低于均匀基准。</p>{versions}
<p class="note">融合版集成改善率的 95% 区间为 {pct(e.low)} 至 {pct(e.high)}。历史回测未证实可重复的预测优势。</p>
<p>相同 500 期的 10,500 条评分与原 V2.2 对照，最大绝对差为 {c.max_daily_delta.max():.2e}。V2.2.1 取用户上次 Mac 报告的固定窗结果。运行环境不同，微小差异不能归因于升级。Claude 版沿用存档。V2.1 和原 V2.2 取存档评分。</p></section>
<section><h2>全部 21 项模型与基准</h2><p>最近窗口为第 {int(r.start)}–{int(r.end)} 期。两组窗口有 {max(0,500-(m['history_count']-2963))} 期重合。手机可横向滑动。</p>{models}
<p>固定窗按前区前 5 名与后区前 2 名合计命中。均匀基准原先偏向小号，平均命中 {u.legacy_hits:.3f}。随机解同分后为 {u.mean_matches:.3f}，对全部同分排法取期望为 {u.expected_hits:.3f}。改变同分排序不会改变 Brier。</p></section>
<section><h2>开奖前冻结，开奖后评分</h2>{frozen}<p>{paired}</p><details><summary>分模型累计成绩</summary>{full}</details><details><summary>旧版六组随机参考号命中</summary>{refs}旧档缺少独立时间戳，仅作核对，不纳入概率评分。</details></section>
<section><h2>方法与限制</h2><p>从第 07001 期开始，初始历史 2,163 期，含 500 期预热。验证集 300 期，按时间顺序回测，每 100 期重训。LSTM 处理单个样本时用同一组权重逐步计算，保留全部期次。截至 26148 期的历史模拟均与真实冻结记录分开。已重复研究的历史窗口不能替代未来验证。</p>
<p>每期对 47 个号码的边际概率与实际出现标记计算均方误差。均匀基准分别为 5/35 和 2/12。改善率为 100% × (1 − 模型误差 / 基准误差)。区间使用 3,000 次、每块 20 期的循环分块重采样。指标不代表中奖率。</p>
<p>前 2,962 期使用原项目的多档核对记录。第 26145、26146 期沿用原项目核验记录，未逐期重查官方公告。LagMLP 沿用原版 50 轮上限，本轮有 {m['convergence_warnings']} 次未收敛警告，相关结果需谨慎解释。</p>
<p>第 26147 期核对了 <a href="https://api.js-lottery.com/cms/post-148456.html">江苏体彩</a> 与 <a href="https://open.500.com/iframe/kaijiang/dlt.php?expect=26147">500 彩网</a>。第 26148 期核对了 <a href="https://api.js-lottery.com/cms/post-148472.html">江苏体彩</a> 与 <a href="https://sports.sina.com.cn/l/2026-12-26/doc-inkfnrfk0221559.shtml">新浪体育</a>。后续核验来源保存在 verified 文件夹。</p>
<small>北京时间 {escape(m['generated_at'][:19].replace('T',' '))}　·　静态报告随程序运行更新</small></section></html>"""


if __name__=='__main__':
    names=['forecast_scores','forecast_windows','pick_scores','comparison','recent','forecast_cumulative','forecast_paired','reference_scores']
    tables={n:pd.read_csv(s.OUT/(n+'.csv'),float_precision='round_trip',dtype={'issue':str}) for n in names}
    s.atomic_text(s.OUT/'DLT_V222_Report.html',render(l.read(s.OUT/'summary.json'),tables))
