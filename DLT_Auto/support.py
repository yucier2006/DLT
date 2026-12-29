"""Shared source readers and atomic writes."""

from __future__ import annotations

import io
import json
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import dlt_model as v1

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v222_results"
DATA = OUT / "dlt_history.csv"
COLS = ["issue", "date", "f1", "f2", "f3", "f4", "f5", "b1", "b2"]
PRIMARY = "https://raw.githubusercontent.com/ashin005/chinese-lottery-open-data/main/data/dlt-history.csv"
CHECK = "https://raw.githubusercontent.com/gudaoxuri/lottery_history/main/data/dlt.json"
ZONE = ZoneInfo("Asia/Shanghai")
LABELS = {
    "Uniform": "等概率基准",
    "Bayes_all": "贝叶斯历史频率",
    "Hot30": "30期热号",
    "Cold30": "30期冷号",
    "Omission": "遗漏假设",
    "Markov": "马尔可夫",
    "Logistic": "逻辑回归",
    "RandomForest": "随机森林",
    "HistGradientBoosting": "直方图梯度提升",
    "LagMLP": "滞后序列MLP",
    "XGBoost": "XGBoost（可选）",
    "LSTM": "LSTM（可选）",
    "Ensemble": "验证集收缩集成",
}


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as fh:
        tmp = Path(fh.name)
        fh.write(text)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_csv(df, path):
    atomic_text(path, df.to_csv(index=False))


def validate(path):
    d = v1.load(path)
    if list(d.columns) != COLS:
        raise ValueError("数据字段必须为 " + ",".join(COLS))
    if not d.issue.str.fullmatch(r"\d{5}").all():
        raise ValueError("非法期号")
    dates = pd.to_datetime(d.date, format="%Y-%m-%d", errors="raise")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("日期顺序错误")
    if not (dates.dt.year.mod(100).astype(str).str.zfill(2) == d.issue.str[:2]).all():
        raise ValueError("期号年份与日期不一致")
    if not d.issue.is_monotonic_increasing:
        raise ValueError("期号顺序错误")
    years = sorted(d.issue.str[:2].unique().astype(int))
    if years != list(range(years[0], years[-1] + 1)):
        raise ValueError("缺失开奖年份")
    return d


def get_bytes(url):
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "DLTResearch/2.0"}),
        timeout=12,
    ) as f:
        return f.read()


def csv_archive(a):
    t = pd.read_csv(io.BytesIO(a), dtype=str)
    if not t["期号"].is_unique:
        raise ValueError("主档期号重复")
    return {r["期号"]: (r["开奖日期"], *[int(r[f"前区{i}"]) for i in range(1,6)], *[int(r[f"后区{i}"]) for i in range(1,3)]) for _,r in t.iterrows()}


def json_archive(b):
    rr = json.loads(b)
    data = {}
    for r in rr:
        issue=str(r["issueNumber"])
        if issue in data or len(r["frontBalls"])!=5 or len(r["backBalls"])!=2:
            raise ValueError("对照档期号重复或球数错误")
        nums=r["frontBalls"]+r["backBalls"]
        if any(not str(v).isdigit() for v in nums):
            raise ValueError("号码非整数")
        data[issue]=(str(r["drawDate"]), *map(int,nums))
    return data
