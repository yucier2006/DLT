import awards, feeds, DLT_Picks
import argparse, os, fcntl, webbrowser

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
import numpy as np
import ledger as l, support as s, scores, train
from engine import OUT

REPORT = OUT / "DLT_V222_Report.html"


def complete(d, r, status, verified):
    tables = scores.backtest(d, r)
    msg = l.freeze(OUT, d, verified, r)
    logs = l.logs(OUT, d)
    tables.update(scores.forward(d, logs))
    meta = r["meta"]
    meta["awards"]=awards.inspect(OUT,d,logs,online=verified)
    s.atomic_text(OUT/"awards.json",l.enc(meta["awards"]))
    meta.update(
        status=status,
        freeze_status=msg,
        logged={v: list(rr) for v, rr in logs.items()},
        generated_at=l.now().isoformat(),
    )
    i,day=l.target(d)
    meta['last_numbers']=list(map(int,d.iloc[-1,2:]))
    meta['upcoming']=i
    meta['next_day']=str(day)
    meta['picks']=[]
    if (verified or status.startswith("离线模式")) and i in logs[l.NEW] and l.now()<l.cutoff(day) and not (OUT/"pending.json").exists():
        saved=logs[l.NEW][i]
        meta['picks']=DLT_Picks.groups(saved)
        meta['frozen_time']=saved['created_at']
        meta['frozen_python']=saved['versions']['python']
        path=OUT/'picks'/('DLT_'+i+'.html')
        body=DLT_Picks.html(saved,meta['picks']).encode()
        if not path.exists(): l.once(path,body)
        if path.read_bytes()!=body: raise ValueError('已有参考号文件与冻结记录不一致')
    for name, t in tables.items():
        s.atomic_csv(t, OUT / (name + ".csv"))
    tmp = OUT / "new.npz"
    np.savez_compressed(tmp, issues=np.array(d.issue.tolist()[2463:]), **r["pred"])
    os.replace(tmp, OUT / "predictions.npz")
    s.atomic_text(OUT / "summary.json", l.enc(meta))
    print(msg, flush=True)
    print(
        tables["comparison"][["model", "skill_pct", "max_daily_delta"]].to_string(
            index=False
        )
    )
    return meta, tables


def main():
    ap = argparse.ArgumentParser(description="大乐透 V2.2.2 全量回测")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--open", action="store_true")

    g = ap.add_mutually_exclusive_group()
    g.add_argument("--add", nargs=9, metavar="VALUE")
    g.add_argument("--discard-pending")
    a = ap.parse_args()
    d = l.load(OUT)
    l.logs(OUT, d)
    if a.add:
        l.manual(OUT, d, a.add)
    if a.discard_pending:
        l.clear(OUT, a.discard_pending, "withdrawn")
    verified = False
    if a.offline:
        status = "离线模式，仅使用已存档数据，未检查最新开奖。"
    else:
        d,verified,status = feeds.refresh(OUT,d)
    i,day=l.target(d)
    if l.now()>=l.cutoff(day):
        verified=False
        status+=f" 已过 {i} 期暂定冻结时间，数据可能滞后或遇休市。暂停新冻结。"
    if (OUT / "pending.json").exists():
        verified = False
        status += " 手录仍待核，未纳入。"
    print(status, flush=True)
    print("历史截至", d.issue.iloc[-1], "，共",len(d),"期。",flush=True)
    logs = l.logs(OUT,d)
    records = {**logs[l.PREV], **logs[l.NEW]}
    i, day = l.target(d)
    result = train.run(
        d, records, verified and i not in records and l.now() < l.cutoff(day)
    )
    import report

    meta, tables = complete(d, result, status, verified)
    s.atomic_text(REPORT, report.render(meta, tables))
    print("完成", REPORT)
    if a.open:
        webbrowser.open(REPORT.as_uri())


if __name__ == "__main__":
    with (OUT / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
