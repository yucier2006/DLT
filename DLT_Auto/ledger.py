"""Append only, version-separated records. No use of pending outcomes for training."""

import datetime as dt, hashlib, json, re, os, tempfile
import numpy as np
import pandas as pd
import support as s
from engine import sha, SNAPSHOT

ARCH = s.ROOT / "archive"
PREV = "V2.2.1"
NEW = "V2.2.2"
U = (5 * (1 - 5 / 35) + 2 * (1 - 2 / 12)) / 47


def now():
    return dt.datetime.now(s.ZONE)


def enc(x):
    return json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def csv(d):
    return d.to_csv(index=False, lineterminator="\n").encode()


def once(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.link(tmp.name, p)
    finally:
        os.unlink(tmp.name)


def target(d):
    t = dt.date.fromisoformat(d.date.iloc[-1]) + dt.timedelta(days=1)
    while t.weekday() not in (0, 2, 5):
        t += dt.timedelta(days=1)
    i = d.issue.iloc[-1]
    return (f"{int(i) + 1:05d}" if i[:2] == str(t)[2:4] else str(t)[2:4] + "001"), t


def cutoff(day):
    return dt.datetime.combine(day, dt.time(19), tzinfo=s.ZONE)


def parse(d, row):
    i, date, *nums = map(str, row)
    day = dt.date.fromisoformat(date)
    if (
        not re.fullmatch("[0-9]{5}", i)
        or str(day) != date
        or i[:2] != date[2:4]
        or day.weekday() not in (0, 2, 5)
        or date <= d.date.iloc[-1]
        or day > now().date()
    ):
        raise ValueError("日期或期号错误")
    prev = d.issue.iloc[-1]
    if not (
        (i[:2] == prev[:2] and int(i) == int(prev) + 1)
        or (
            i[2:] == "001"
            and int(i[:2]) == int(prev[:2]) + 1
            and date[5:7] == "01"
            and d.date.iloc[-1][5:7] == "12"
        )
    ):
        raise ValueError("期号不连续或已录入")
    if len(nums) != 7 or not all(re.fullmatch("[0-9]{1,2}", n) for n in nums):
        raise ValueError("号码必须为7个整数")
    nums = list(map(int, nums))
    for a, m in [(nums[:5], 35), (nums[5:], 12)]:
        if a != sorted(set(a)) or min(a) < 1 or max(a) > m:
            raise ValueError("区内须升序、不重复且在范围内")
    return [i, date, *nums]


def load(out):
    for line in (ARCH / "manifest").read_text().splitlines() + (s.ROOT / "frozen_manifest.txt").read_text().splitlines():
        value, path = line.split()
        if sha(s.ROOT / path) != value:
            raise ValueError("归档校验失败 " + path)
    path = out / "dlt_history.csv"
    blob = path.read_bytes()
    d = s.validate(path)
    if (
        csv(d) != blob
        or not blob.startswith((ARCH / "dlt_history_26146.csv").read_bytes())
        or d.date.iloc[-1] > str(now().date())
    ):
        raise ValueError("历史内容或顺序有误")
    if (
        sha(path) != SNAPSHOT
        and read(out / "verified" / (sha(path) + ".json"))["through"]
        != d.issue.iloc[-1]
    ):
        raise ValueError("无有效核验凭据")
    return d


def manual(out, d, row):
    once(
        out / "pending.json",
        enc(dict(row=parse(d, row), at=now().isoformat())).encode(),
    )


def clear(out, i, status):
    p = out / "pending.json"
    if read(p)["row"][0] != i:
        raise ValueError("待核期号不符")
    dest = out / "manual_log" / (i + "_" + status + sha(p)[:12] + ".json")
    if not dest.exists():
        once(dest, p.read_bytes())
    p.unlink()


def sync(out, d, a, b, sources):
    last = d.issue.iloc[-1]
    for r in d.itertuples(index=False, name=None):
        if any(x.get(r[0], r[1:]) != r[1:] for x in (a, b)):
            raise ValueError("历史冲突 " + r[0])
    if last not in a or last not in b:
        raise ValueError("两份档案未同时覆盖本地末期")
    p = out / "pending.json"
    pending = read(p)["row"] if p.exists() else None
    if pending and not (a.get(pending[0]) == b.get(pending[0]) == tuple(pending[1:])):
        raise ValueError("手录未获双档确认")
    fresh = sorted(i for i in a.keys() | b.keys() if i > last)
    trial = d.copy()
    for i in fresh:
        if i not in a or a[i] != b.get(i):
            raise ValueError("新增档案不同步 " + i)
        trial.loc[len(trial)] = parse(trial, [i, *a[i]])
    if fresh:
        blob = csv(trial)
        path = out / "dlt_history.csv"
        if csv(d) != path.read_bytes():
            raise ValueError("文件有变化")
        backup = out / "backups" / ("history_" + last + ".csv")
        if not backup.exists():
            once(backup, csv(d))
        if backup.read_bytes() != csv(d):
            raise ValueError("备份冲突")
        receipt = out / "verified" / (digest(blob) + ".json")
        if not receipt.exists():
            once(
                receipt,
                enc(
                    dict(
                        through=fresh[-1],
                        issues=fresh,
                        at=now().isoformat(),
                        previous=sha(path),
                        sources=sources,
                    )
                ).encode(),
            )
        s.atomic_text(path, blob.decode())
    if pending:
        clear(out, pending[0], "verified")
    return trial


def validate(v, i, r, d):
    j = d.issue.tolist().index(r["data_through"]) + 1
    end, day = target(d.iloc[:j])
    t = dt.datetime.fromisoformat(r["created_at"])
    if (
        i != end
        or i != r["target_issue"]
        or str(day) != r["tentative_date"]
        or not t.tzinfo
        or t >= cutoff(day)
        or t > now()
        or t.astimezone(s.ZONE).date() < dt.date.fromisoformat(d.date.iloc[j - 1])
    ):
        raise ValueError("冻结时间或期号异常")
    if j < len(d) and (
        i != d.issue.iloc[j] or t >= cutoff(dt.date.fromisoformat(d.date.iloc[j]))
    ):
        raise ValueError("开奖日不符")
    if digest(csv(d.iloc[:j])) != r["dataset_sha256"]:
        raise ValueError("冻结数据指纹错误")
    if v in (PREV,NEW) and (
        r["version"] != v
        or r["checksum"]
        != digest(enc({k: x for k, x in r.items() if k != "checksum"}).encode())
    ):
        raise ValueError("冻结校验错误")
    models = set(
        pd.read_csv(
            ARCH / ("v21_benchmark.csv" if v == "V2.1" else "v22_benchmark.csv")
        ).model
    )
    if set(r["probabilities"]) != models:
        raise ValueError("模型不全")
    for name, q in r["probabilities"].items():
        for z, m, k in [("front", 35, 5), ("back", 12, 2)]:
            x = np.asarray(q[z])
            if (
                x.shape != (m,)
                or not np.isfinite(x).all()
                or min(x) < 0
                or max(x) > 1
                or abs(sum(x) - k) > 1e-6
                or (name == "Uniform" and max(abs(x - k / m)) > 1e-12)
            ):
                raise ValueError("非法概率 " + name)


def logs(out, d):
    data = {
        "V2.1": read(ARCH / "v21_frozen.json")["records"],
        "V2.2": read(ARCH / "v22_frozen.json")["records"],
        PREV: {}, NEW: {},
    }
    for version in (PREV,NEW):
        for p in sorted((out / "frozen" / version).glob("*.json")):
            data[version][p.stem] = read(p)
    if data[NEW].keys() & data[PREV].keys():
        raise ValueError("同一期出现不同版本的冻结记录，请核查")
    for v, rr in data.items():
        for i, r in rr.items():
            validate(v, i, r, d)
    return data


def freeze(out, d, verified, result):
    i, day = target(d)
    if any(i in r for r in logs(out, d).values()):
        return i + " 已冻结，沿用原记录。"
    if (
        not verified
        or now() >= cutoff(day)
        or not result["future"]
        or (out / "pending.json").exists()
    ):
        return "未新增冻结记录。"
    m = result["meta"]
    if (
        not sha(out / "dlt_history.csv") == digest(csv(d)) == m["history_sha256"]
        or m["last_issue"] != d.issue.iloc[-1]
    ):
        raise ValueError("历史数据变化")
    r = dict(
        target_issue=i,
        tentative_date=str(day),
        version=NEW,
        created_at=now().isoformat(),
        dataset_sha256=m["history_sha256"],
        data_through=m["last_issue"],
        engine_sha256=m["engine_sha256"],
        worker_sha256=m["worker_sha256"],
        versions=m["versions"],
        notes=m["notes"],
        probabilities=result["future"],
    )
    r["checksum"] = digest(enc(r).encode())
    validate(NEW, i, r, d)
    once(out / "frozen" / NEW / (i + ".json"), enc(r).encode())
    return i + " 已独立冻结 21 项概率。"
