"""Build a static Chinese dashboard using only the verified result snapshot."""
from pathlib import Path
import csv,json,html,datetime as dt,re,sys
root=Path(__file__).resolve().parent
data=root/'DLT_Auto/v222_results'
public=root/'public'
public.mkdir(exist_ok=True)
def read(p):return json.loads((data/p).read_text())
m=read('summary.json')
def rows(p):
    with (data/p).open() as f:return list(csv.DictReader(f))
def esc(a):return html.escape(str(a))
issue=m['last_issue']
assert re.fullmatch(r'[0-9]{5}',issue)
last=m['last_numbers']
awards=m['awards']
latest=next((a for a in awards if a['issue']==issue),None)
assert len(m['models'])==21 and (latest is None or latest['draw']==last)
def balls(f,b,match=None):
    def cell(n,z):
        assert 1<=n<=(35 if z=='f' else 12)
        state=' on' if match and n in match[z] else ''
        return f'<span class="{z}{state}">{n:02d}</span>'
    return '<div class="balls">'+''.join(cell(n,'f') for n in f)+'<i>+</i>'+''.join(cell(n,'b') for n in b)+'</div>'
def signed(x):return f'{float(x):+.5f}%' if abs(float(x))>1e-9 else '0.00000%'
def label(r):
    grade='一二三四五六七'[r['level']-1]+'等奖' if r['level'] else '未中'
    amount=f" · {r['amount']:,} 元" if r['amount'] else ''
    return f"{len(r['f'])}+{len(r['b'])}　{grade}{amount}"
def details(a):
    return ''.join('<div class="g '+('win' if r['level'] else '')+'"><small>%02d</small>'%r['group']+balls(r['front'],r['back'],r)+'<em>'+label(r)+'</em></div>' for r in a['rows'])
def source(a):
    if a and a.get('source') and re.fullmatch(r'https://(?:www|api)\.js-lottery\.com/cms/post-\d+\.html',a['source']):
        return esc(a['source'])
    return 'https://www.js-lottery.com/wfzq/dlt/data'
def headline(a):
    if not a:return '本期没有提前锁定的组合'
    if not a['count']:return '本期六组均未中奖'
    return '　'.join(f"第 {r['group']} 组　"+label(r) for r in a['rows'] if r['level'])
assert all(a['total'] is not None for a in awards)
spent=sum(len(a['rows'])*2 for a in awards)
paid=sum(a['total'] for a in awards)
num=sum(a['count'] for a in awards)
old=''.join(f"""<details><summary>第 {a['issue']} 期　{a['date']}　·　{a['count']} 组中奖　¥{a['total']:,}</summary>
{details(a)}<a href="{source(a)}">官方开奖公告 ↗</a></details>""" for a in awards[::-1])
up=m['upcoming']
nextgroups=''.join(f'<div class="g"><small>{i:02d}</small>{balls(*g)}</div>' for i,g in enumerate(m['picks'],1))
stamp=m.get('frozen_time','')[:16].replace('T',' ')
pending= f"""<div class="cap"><b>第 {up} 期</b><code>已锁定</code></div>
<p>预计 {m['next_day']} 开奖</p>{nextgroups}<p class="foot">锁定时间　{esc(stamp)} 北京时间<br>同一期沿用原记录，组号不代表中奖概率。</p>""" if nextgroups else '<b>暂无下一期锁定组合</b>'
sc=[r for r in rows('forecast_scores.csv') if r['version']=='V2.2.2' and r['model']=='Ensemble']
current=next((r for r in sc if r['issue']==issue),None)
recent=next(r for r in rows('recent.csv') if r['model']=='Ensemble' and r['periods']=='500')
def measure(name,value):return f'<div><small>{name}</small><strong>{value}</strong></div>'
measures=measure('本期 Brier',f"{float(current['brier']):.7f}" if current else '—')+measure('本期相对基准',signed(current['skill_pct']) if current else '—')+measure('近 500 期回测',signed(recent['skill_pct']))
cost=measure('模拟投入',f'¥{spent:,}')+measure('累计奖金',f'¥{paid:,}')+measure('模拟盈亏',f'{paid-spent:+,} 元')
full=(data/'DLT_V222_Report.html').read_text()
assert '第 '+issue+' 期' in full and ('第 '+up+' 期' in full or not nextgroups)
# Use an isolated local document so a downloaded preview also contains the full analysis.
css=(root/'style.css').read_text()
page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<title>大乐透研究室 · 第 {issue} 期</title><style>{css}</style></head><body>
<header><nav><a class="brand" href="#top"><svg width="32" height="32" viewBox="0 0 32 32"><rect width="32" height="32" rx="10" fill="#063f42"/><circle cx="11" cy="11" r="4" fill="#9ef0dc"/><circle cx="21" cy="11" r="4" fill="white"/><circle cx="11" cy="21" r="4" fill="white"/><circle cx="21" cy="21" r="4" fill="#ffc95c"/></svg>大乐透研究室</a><a href="#past">历史</a><a href="#research">分析</a><a href="#full">完整报告</a></nav></header>
<main id="top"><!-- jump -->
<a class="yi-entry" href="yijing.html" aria-label="易经打卦，打开工具与使用说明">
<span class="yi-coin" aria-hidden="true"></span>
<span><strong>易经打卦</strong><small>三枚硬币 · 白话解卦 · 使用说明</small></span>
<span class="yi-open">打开 →</span></a>
<div class="columns"><div><section class="hero"><div class="cap"><h1>第 {issue} 期</h1><a href="{source(latest)}">官方公告 ↗</a></div>
<p>{m['last_date']}　·　{m['history_count']:,} 期历史</p>{balls(last[:5],last[5:])}
<div class="banner">{headline(latest)}</div></section>
<section><div class="cap"><h2>本期对照</h2><small>深色为命中号码</small></div>
{details(latest) if latest else '<p>仅记录实开，不补做预测。</p>'}
<p class="foot">每组按基本投注 1 倍模拟，未计追加、派奖或税费。实际兑奖请核对彩票。</p></section></div>
<div><section class="next"><h2>下一期 · 六组参考 <small>V2.2.3</small></h2>{pending}<p id="deadline" hidden>已过暂定开奖时间，请先核对官方公告，等待下一次更新。</p></section>
<section><h2>累计模拟结果</h2><p>{len(awards)} 期已核对　·　累计 {num} 组中奖</p><div class="metrics">{cost}</div><p class="foot">仅统计有提前锁定记录的六组，按每组 2 元计算。没有记录实际购票。</p></section></div></div>
<!-- comparison -->
<section id="research"><div class="cap"><h2>集成模型表现</h2><a href="#full">查看 21 项评分 ↓</a></div><div class="metrics">{measures}</div>
<p>已核对 {len(sc)} 期冻结预测。Brier 越低，概率误差越小。相对基准为正表示当期误差较低。历史回测尚未证实稳定优势。</p></section>
<section id="past"><h2>历史核奖</h2>{old}</section>
<details id="full"><summary>完整报告　·　模型、分区与回测</summary><iframe sandbox="allow-popups allow-popups-to-escape-sandbox" title="完整分析报告" loading="lazy" srcdoc="{esc(full)}"></iframe></details>
<footer>数据截至第 {issue} 期　·　北京时间 {m['generated_at'][:16].replace('T',' ')} 生成<br>独立统计研究，非官方站点。结果以中国体育彩票公告为准。</footer>
</main><script>
const more=document.querySelector('#full');
function show(){{if(location.hash==='#full')more.open=true}}
window.addEventListener('hashchange',show);show();
document.querySelectorAll('a[href="#full"]').forEach(a=>a.onclick=()=>more.open=true);
if(Date.now()>=Date.parse('{m["next_day"]}T21:30:00+08:00'))document.querySelector('#deadline').hidden=false;
</script></body></html>'''
(public/'index.html').write_text(page)
(public/'yijing.html').write_bytes((root/'yijing.html').read_bytes())
(public/'.nojekyll').touch()
(public/'status.json').write_text(json.dumps(dict(through=issue,upcoming=up if nextgroups else None,updated=m['generated_at'],picks=m['picks'])))

# Old bookmarks take the reader straight to the comparison in the main dashboard.
(public/'v23.html').write_text("""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="0;url=./#paired23">
<title>双版本对比 · 大乐透研究室</title></head>
<body><a href="./#paired23">查看大乐透研究室的双版本对比</a></body></html>""")
