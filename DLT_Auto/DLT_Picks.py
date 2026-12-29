#!/usr/bin/env python3
"""只读 V2.2.2 冻结文件。例：python3 DLT_Picks.py 26147"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

VERSION = "V2.2.2"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read_record(folder, requested):
    paths = folder / "frozen" / VERSION
    if requested is None:
        choices = sorted(p.stem for p in paths.glob("*.json") if re.fullmatch(r"[0-9]{5}", p.stem))
        require(choices, "没有找到冻结记录，请确认新版的文件夹位置。")
        requested = choices[-1]
    require(re.fullmatch(r"[0-9]{5}", requested), "期号应为五位数字。")
    path = paths / (requested + ".json")
    require(path.is_file(), f"未找到第 {requested} 期的冻结文件 {path}。请核对期号和程序目录。")
    record = json.loads(path.read_text(encoding="utf-8"))
    require(record["version"] == VERSION and record["target_issue"] == requested, "期号或模型版本不符。")
    msg = json.dumps({k: v for k, v in record.items() if k != "checksum"},
                     indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    require(hashlib.sha256(msg).hexdigest() == record["checksum"], "冻结记录校验失败，已停止。")
    rows = (folder / "dlt_history.csv").read_bytes().splitlines(keepends=True)
    stop = record["data_through"]
    require(re.fullmatch(r"[0-9]{5}", stop) and stop < requested, "冻结数据截止期号错误。")
    indices = [i for i, row in enumerate(rows) if row.startswith(stop.encode("ascii") + b",")]
    require(len(indices) == 1, "历史档案缺少对应截止期，或截止期重复。")
    j = indices[0]
    require(hashlib.sha256(b"".join(rows[:j+1])).hexdigest() == record["dataset_sha256"],
            "冻结时使用的历史数据与该目录中的历史数据不一致。")
    lastday = dt.date.fromisoformat(next(csv.reader([rows[j].decode("utf-8")]))[1])
    day = dt.date.fromisoformat(record["tentative_date"])
    expected = f"{int(stop)+1:05d}" if day.year == lastday.year else day.strftime("%y") + "001"
    require(day > lastday and requested == expected and day.strftime("%y") == requested[:2],
            "冻结记录的日期或目标期号不一致。")
    previous = j+1 < len(rows)
    if previous:
        require(rows[j+1].startswith(requested.encode("ascii")+b","), "历史档案的下一期与冻结期号不符。")
    forecasts = record["probabilities"]
    require(len(forecasts) == 21 and "Ensemble" in forecasts, "缺少完整的 21 项结果。")
    for name, forecast in forecasts.items():
        for area, count, total in (("front", 35, 5), ("back", 12, 2)):
            vals = forecast[area]
            require(len(vals) == count and all(math.isfinite(v) and 0 <= v <= 1 for v in vals)
                    and abs(math.fsum(vals)-total) < 1e-6, f"{name} 的 {area} 概率无效。")
    return record, previous


def groups(record):
    # Rank by marginal probability. Use the issue as a reproducible tiebreak seed.
    rng = random.Random(int(record["target_issue"]))
    def rank(area):
        p = record["probabilities"]["Ensemble"][area]
        return sorted(range(1, len(p)+1), key=lambda i: (-p[i-1], rng.random()))
    front = rank("front")
    back = rank("back")[:6]
    return [(sorted(front[5*i:5*i+5]), sorted([back[i], back[(i+1)%6]])) for i in range(6)]


def numbers(seq):
    return " ".join(f"{i:02d}" for i in seq)


def html(record, picks):
    issue = record["target_issue"]
    stop = record["data_through"]
    q = record["probabilities"]["Ensemble"]
    f, b = q["front"], q["back"]
    front_note = (f"35 个号码的估计值相同，均为 {f[0]:.2%}。用期号固定随机顺序，取前 30 个分成六组。"
                  if len(set(f)) == 1 else "按模型估计值从高到低取 30 个号码，每五个一组。同分时用期号固定随机顺序。")
    back_note = (f"12 个号码的估计值为 {min(b):.2%} 至 {max(b):.2%}。按估计值排列，取前六个首尾相接，相邻两个组成一对。同分时用期号固定随机顺序。")
    def balls(seq):
        return ''.join(f'<span>{n:02d}</span>' for n in seq)
    lines = ''.join(f'<div class="line"><i>{i:02d}</i><div class="f">{balls(a)}</div><div class="b">{balls(balls_b)}</div></div>'
                    for i, (a,balls_b) in enumerate(picks,1))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>大乐透 · 第 {issue} 期参考组合</title>
<style>
*{{box-sizing:border-box}}body{{background:#edf2f5;color:#142e40;margin:0;padding:clamp(8px,3vw,28px);font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:670px;margin:auto;background:white;border-radius:18px;overflow:hidden;box-shadow:0 8px 32px #1933440f}}
header{{background:#10384b;color:white;padding:22px clamp(14px,5vw,36px)}}header div{{display:flex;justify-content:space-between;align-items:center;color:#a6e1da;font-size:14px;font-weight:600;letter-spacing:.06em}}
h1{{font-size:clamp(23px,5.7vw,33px);margin:16px 0 4px;line-height:1.3}}header p{{font-size:14px;color:#dce9ef;margin:0}}
section,footer{{padding:12px clamp(8px,3vw,30px)}}.line{{display:grid;grid-template-columns:8fr 63fr 27fr;gap:2%;align-items:center;padding:12px 0;border-bottom:1px solid #e7edf0}}
.line:first-child{{padding:1px 0 9px;font-size:13px;text-align:center;color:#536b7a}}.line:last-child{{border:0}}i{{font:600 13px Arial;text-align:center;color:#607783}}
.f,.b{{display:flex;justify-content:space-evenly;gap:3px}}.b{{border-left:1px solid #e0e6e8;padding-left:5%}}
span{{display:grid;place-items:center;border-radius:50%;width:min(9vw,48px);aspect-ratio:1;font:bold clamp(13px,4vw,21px)/1 Arial;background:#e2effd;color:#1053a0}}
.b span{{background:#ffebc3;color:#814600}}footer{{background:#f6f9fa;color:#445f6e;padding:18px clamp(14px,5vw,36px);font-size:14px}}footer p{{margin:0 0 9px}}b{{color:#19394d}}small{{border-top:1px solid #dfe7eb;display:block;padding-top:10px;font-size:13px}}
@media print{{body{{background:white;padding:0}}main{{box-shadow:none}}*{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style></head><body><main>
<header><div>超级大乐透 <strong>V2.2.2</strong></div><h1>第 {issue} 期 · 六组参考号</h1>
<p>使用截至第 {stop} 期的冻结概率生成</p></header>
<section><div class="line"><div>组</div><div>前区 · 5 个</div><div>后区 · 2 个</div></div>{lines}</section>
<footer><p><b>前区　</b>{front_note}</p><p><b>后区　</b>{back_note}</p>
<small>原模型冻结了单个号码的边际概率。这六组由独立工具组合，组号不表示中奖机会。历史回测尚未证实预测优势。</small></footer>
</main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description="从 V2.2.2 冻结概率生成 6 组参考号码，不联网或重训。")
    parser.add_argument("issue", nargs="?", help="五位期号，省略时使用本地最新的未评分记录")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="新版程序文件夹")
    parser.add_argument("--no-open", action="store_true", help="只生成报告，不打开浏览器")
    args = parser.parse_args()
    folder = args.root.expanduser().resolve() / "v222_results"
    rec, previous = read_record(folder, args.issue)
    issue = rec["target_issue"]
    if previous and args.issue is None:
        raise ValueError("最新冻结期号已在本地历史中。请先更新模型，或指定期号回看。")
    print(f"第 {issue} 期 · 参考组合  |  数据截止 {rec['data_through']} 期")
    if previous:
        print("本期已在本地历史中，以下为按冻结概率重建的参考号，仅供回看。")
    picks = groups(rec)
    for n,(front,back) in enumerate(picks,1):
        print(f"{n:02d}   {numbers(front)}  +  {numbers(back)}")
    print("同一期重复运行结果相同。回测尚未证实优于均匀基准。")
    path = folder / "picks" / f"DLT_{issue}.html"
    path.parent.mkdir(exist_ok=True)
    body = html(rec, picks).encode("utf-8")
    try:
        with path.open("xb") as out:
            out.write(body)
    except FileExistsError:
        require(path.read_bytes()==body, f"已有同名文件且内容不同，已保留原件。{path}")
    print("报告", path)
    if sys.platform == "darwin" and not args.no_open:
        subprocess.run(["/usr/bin/open", str(path)], check=False)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, IndexError, TypeError, OSError, csv.Error) as exc:
        raise SystemExit(f"无法生成参考号。{exc}") from None
