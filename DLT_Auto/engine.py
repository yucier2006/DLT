#!/usr/bin/env python3
"""DLT V2.2.2 causal walk-forward research. No purchase or predictive advantage claims."""

import hashlib
import isolated
import time
import faulthandler
import importlib.metadata as md
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import dlt_model as base
import support as support

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v222_results"
DATA = OUT / "dlt_history.csv"
support.OUT = OUT
support.DATA = DATA
ZONE = ZoneInfo("Asia/Shanghai")
SEED = 20261222
WINDOWS = (30, 50, 100, 200, 500)
WARM = 500
BLOCK = 100
FIXED_END = "26145"
SNAPSHOT = "701510a5b66cf586fb65e9eaef059b994188473f06a64017fcc32eead97e28c1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(name, rows):
    support.atomic_csv(pd.DataFrame(rows), OUT / name)


def write_json(name, data):
    support.atomic_text(OUT / name, json.dumps(data, ensure_ascii=False, indent=2))


def load_json(name):
    return json.loads((OUT / name).read_text())


def features(x, k):
    f, r = base.features(x, k)
    n, m = x.shape
    cs = np.vstack([np.zeros(m), x.cumsum(axis=0)])
    extra = []
    rules = {}
    for w in WINDOWS:
        v = (cs[:n] - cs[np.maximum(0, np.arange(n) - w)]) / np.maximum(
            1, np.minimum(np.arange(n), w)
        )[:, None]
        rules["Window" + str(w)] = 0.8 * k / m + 0.2 * v
        extra.append(v)
    f = np.concatenate([f, np.stack(extra, axis=-1)], axis=-1)
    # Rules are past-only, and each state's marginal sums are calibrated.
    r.update(rules)
    r["Uniform"] = np.full((n, m), k / m)
    return f, {
        key: base.calibrate(v, k) if key != "Uniform" else v for key, v in r.items()
    }


def factory(name, config):
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=36,
            max_depth=3 if config == 0 else 5,
            min_samples_leaf=160 if config == 0 else 100,
            n_jobs=1,
            random_state=SEED,
        )
    if name == "Logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.03, max_iter=150, random_state=SEED),
        )
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            max_iter=35,
            max_leaf_nodes=6,
            min_samples_leaf=150,
            l2_regularization=20,
            learning_rate=0.045,
            early_stopping=False,
            random_state=SEED,
        )
    if name == "LagMLP":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(12,),
                alpha=8,
                max_iter=50,
                batch_size=512,
                random_state=SEED,
                early_stopping=False,
            ),
        )
    raise ValueError(name)


def fit(name, config, f, x, k, start, end, importance, zone):
    label='前区' if zone=='front' else '后区'
    phase='下期拟合' if start==len(x)-1 else ('参数验证' if start<2463 else '历史回测')
    print(f'[{label} · {name}] {phase}  配置 {config}  第 {start+1}–{end} 行，训练用至第 {start} 行',flush=True)
    tic=time.monotonic()
    faulthandler.dump_traceback_later(105,repeat=False)
    try:
        result=_fit(name,config,f,x,k,start,end,importance,zone)
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(f'  本批完成，用时 {time.monotonic()-tic:.1f} 秒',flush=True)
    return result

def _fit(name, config, f, x, k, start, end, importance, zone):
    if name in ("LSTM", "Transformer"):
        values=isolated.pool.request('torch',dict(x=x[:end]),name=name,k=k,config=config,start=start,end=end)
        return base.calibrate(values['pred'],k)
    m=x.shape[1]
    features=f[WARM:start].reshape(-1,f.shape[-1])
    labels=x[WARM:start].reshape(-1)
    test=f[start:end].reshape(-1,f.shape[-1])
    if name=="XGBoost":
        values=isolated.pool.request('xgboost',dict(train=features,y=labels,test=test),config=config)
        imp=values['importance']
        pred=values['pred']
    else:
        model=factory(name,config)
        model.fit(features,labels)
        imp=getattr(model,'feature_importances_',None)
        pred=model.predict_proba(test)[:,1]
    if imp is not None:
        names = [
            "freq10",
            "freq30",
            "freq50",
            "freq100",
            "freq300",
            "bayes",
            "markov",
            "omission",
            "lag1",
            "lag2",
            "lag3",
            "lag4",
            "lag5",
            "lag10",
            "lag20",
        ] + ["window" + str(w) for w in WINDOWS]
        assert len(names) == f.shape[-1]
        importance.extend(
            dict(
                zone=zone,
                model=name,
                config=config,
                train_end_exclusive=start,
                feature=n,
                importance=float(v),
            )
            for n, v in zip(names, imp)
        )
    return base.calibrate(pred.reshape(end-start,m),k)


def past_weights(result, x, split, hold_end, zone, issues, records):
    names = list(result)
    # All historical predictions in this interval were generated before their outcomes.
    losses = {
        name: list(np.mean((p - x[split:hold_end]) ** 2, axis=1)[-100:])
        for name, p in result.items()
    }
    ix = {issue: i for i, issue in enumerate(issues)}
    for issue, rec in sorted(records.items()):
        i = ix.get(issue)
        if (
            i is None
            or i < hold_end - 100
            or i >= hold_end
            or rec.get("data_through", "") >= issue
        ):
            continue
        if not all(name in rec.get("probabilities", {}) for name in names):
            continue
        for name in names:
            p = np.asarray(rec["probabilities"][name][zone])
            if p.shape != x[i].shape or not np.isfinite(p).all():
                raise ValueError("非法冻结概率")
            losses[name][i - hold_end] = float(np.mean((p - x[i]) ** 2))
    u = np.mean(losses["Uniform"][-100:])
    improve = {
        name: max(0.0, u - np.mean(vals[-100:]))
        for name, vals in losses.items()
        if name != "Uniform"
    }
    total = sum(improve.values())
    weights = {
        name: (0.2 * improve[name] / total if total else 0.0) for name in improve
    }
    weights["Uniform"] = 1 - sum(weights.values())
    return weights


def zone_run(
    x,
    k,
    split,
    test_start,
    hold_end,
    advanced,
    zone,
    notes,
    importance,
    forward,
    issues,
    records,
):
    n, m = x.shape
    f, r = features(x, k)
    result = {name: p[split:hold_end].copy() for name, p in r.items()}
    chosen = {}
    configs = {
        "Logistic": [0],
        "HistGradientBoosting": [0],
        "LagMLP": [0],
        "RandomForest": [0, 1],
    }
    if advanced:
        configs.update({"XGBoost": [0, 1], "LSTM": [0, 1], "Transformer": [0, 1]})
    for name, options in configs.items():
        val = {}
        for c in options:
            parts = []
            for start in range(split, test_start, BLOCK):
                end = min(test_start, start + BLOCK)
                parts.append(fit(name, c, f, x, k, start, end, importance, zone))
            val[c] = np.concatenate(parts)
        best = min(options, key=lambda c: np.mean((val[c] - x[split:test_start]) ** 2))
        chosen[name] = best
        print(zone, name, "validation config", best, flush=True)
        parts = [val[best]]
        for start in range(test_start, hold_end, BLOCK):
            end = min(start + BLOCK, hold_end)
            parts.append(fit(name, best, f, x, k, start, end, importance, zone))
        result[name] = np.concatenate(parts)
    # Select window by validation only; dynamic rule selects using strictly earlier outcomes.
    best = min(
        WINDOWS,
        key=lambda w: np.mean(
            (result["Window" + str(w)][: test_start - split] - x[split:test_start]) ** 2
        ),
    )
    selected = []
    dynamic = []
    for t in range(split, hold_end):
        candidates = [str(w) for w in WINDOWS]
        # Use past 100 outcomes only; before sample availability use raw prior-only rule features.
        low = max(WARM, t - 100)
        w = min(
            candidates, key=lambda w: np.mean((r["Window" + w][low:t] - x[low:t]) ** 2)
        )
        selected.append(int(w))
        dynamic.append(r["Window" + w][t])
    result["WindowDynamic"] = np.array(dynamic)
    result["WindowSelected"] = result["Window" + str(best)].copy()
    chosen["WindowSelected"] = best
    # Shrunk weights from previous 100 causally generated out-of-sample predictions.
    names = list(result)
    weights = []
    ensemble = []
    for j, t in enumerate(range(split, hold_end)):
        wt = {key: 0.0 for key in names}
        wt["Uniform"] = 1.0
        if j >= 100:
            lo = j - 100
            actual = x[split + lo : t]
            u = np.mean((result["Uniform"][lo:j] - actual) ** 2)
            improvement = {
                key: max(0.0, u - np.mean((p[lo:j] - actual) ** 2))
                for key, p in result.items()
                if key != "Uniform"
            }
            s = sum(improvement.values())
            if s:
                wt.update({key: 0.2 * v / s for key, v in improvement.items()})
                wt["Uniform"] = 0.8
        weights.append(wt)
        ensemble.append(sum(wt[key] * result[key][j] for key in names))
    result["Ensemble"] = np.array(ensemble)
    for key, p in result.items():
        assert (
            p.shape == (hold_end - split, m)
            and np.isfinite(p).all()
            and np.max(np.abs(p.sum(axis=1) - k)) < 1e-6
        )
    # Forward fit only after historic test has been calculated; no scoring of these probabilities until later.
    fp = {}
    if forward:
        t = n - 1
        fp = {key: p[t] for key, p in r.items()}
        for name in configs:
            fp[name] = fit(name, chosen[name], f, x, k, t, t + 1, importance, zone)[0]
        w = min(
            WINDOWS,
            key=lambda w: np.mean(
                (r["Window" + str(w)][t - 100 : t] - x[t - 100 : t]) ** 2
            ),
        )
        fp["WindowDynamic"] = r["Window" + str(w)][t]
        fp["WindowSelected"] = r["Window" + str(best)][t]
        wt = past_weights(
            {name: result[name] for name in names},
            x,
            split,
            hold_end,
            zone,
            issues,
            records,
        )
        fp["Ensemble"] = sum(wt[key] * fp[key] for key in names)
    notes[zone] = {
        "selected": chosen,
        "last_weights": weights[-1],
        "forward_weights": wt if forward else None,
        "dynamic_window_counts": pd.Series(selected[test_start - split :])
        .value_counts()
        .to_dict(),
    }
    return result, fp, weights, selected


def evaluate(d, records, forward):
    advanced = True
    idx = np.flatnonzero(d.issue.values == FIXED_END)
    if len(idx) != 1:
        raise ValueError("缺少固定比较截止期26145")
    hold_end = int(idx[0]) + 1
    split = hold_end - 800
    test_start = hold_end - 500
    hold_end = len(d)
    f = base.indicator(d[support.COLS[2:7]].to_numpy(), 35)
    b = base.indicator(d[support.COLS[7:]].to_numpy(), 12)
    ef = np.vstack([f, np.zeros((1, 35), dtype=np.int8)])
    eb = np.vstack([b, np.zeros((1, 12), dtype=np.int8)])
    importance = []
    notes = {}
    issues = d.issue.tolist()
    with threadpool_limits(limits=1):
        pf, ff, wf, sf = zone_run(
            ef,
            5,
            split,
            test_start,
            hold_end,
            advanced,
            "front",
            notes,
            importance,
            forward,
            issues,
            records,
        )
        pb, fb, wb, sb = zone_run(
            eb,
            2,
            split,
            test_start,
            hold_end,
            advanced,
            "back",
            notes,
            importance,
            forward,
            issues,
            records,
        )

    pred = {n: np.hstack([pf[n][300:], pb[n][300:]]) for n in pf}
    future = {n: dict(front=ff[n].tolist(), back=fb[n].tolist()) for n in ff}
    weights = [
        dict(issue=issues[split + j], zone=zone, selected_dynamic_window=ss[j], **ww[j])
        for zone, ww, ss in [("front", wf, sf), ("back", wb, sb)]
        for j in range(300, len(ww))
    ]
    import platform

    def package_version(*names):
        for name in names:
            try:return md.version(name)
            except md.PackageNotFoundError:pass
        return 'unknown' 

    versions = {
        n: md.version(n)
        for n in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")
    }
    versions.update(
        xgboost=package_version("xgboost","xgboost-cpu"),
        torch=package_version("torch"),
        python=platform.python_version(),
    )
    meta = dict(
        runtime="独立进程 / 单线程",
        platform=platform.system()+" "+platform.machine(),
        worker_sha256=sha(ROOT/"worker.py"),
        history_count=len(d),
        last_issue=issues[-1],
        last_date=d.date.iloc[-1],
        test_start=issues[test_start],
        test_end=FIXED_END,
        models=list(pred),
        notes=notes,
        versions=versions,
        engine_sha256=sha(Path(__file__)),
        history_sha256=sha(DATA),
    )
    return dict(
        pred=pred, future=future, weights=weights, importance=importance, meta=meta
    )
