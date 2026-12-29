import numpy as np, pandas as pd
import dlt_model as base
import ledger as l
from ledger import U, ARCH
from engine import SEED


def skill(x):
    return 100 * (1 - x / U)


def actual(d):
    return np.hstack(
        [
            base.indicator(d.iloc[:, 2:7].to_numpy(), 35),
            base.indicator(d.iloc[:, 7:].to_numpy(), 12),
        ]
    )


def fair(p, y, k, keys):
    q = p.round(12)
    ix = np.lexsort((keys, -q), axis=1)[:, :k]
    hits = np.take_along_axis(y, ix, 1).sum(1)
    cut = np.sort(q, axis=1)[:, -k, None]
    gt = q > cut
    eq = q == cut
    exp = (gt * y).sum(1) + (k - gt.sum(1)) * (eq * y).sum(1) / eq.sum(1)
    return hits, exp, base.hit(p, y, k)


def backtest(d, r):
    issues = d.issue.tolist()[2463:]
    if (
        issues[0] != "23098"
        or issues[499] != "26145"
        or set(r["pred"]) != set(pd.read_csv(ARCH / "v22_benchmark.csv").model)
    ):
        raise ValueError("回测范围或模型错误")
    y = actual(d)[2463:]
    keys = {
        m: np.stack(
            [np.random.default_rng([SEED, m, int(i)]).random(m) for i in issues]
        )
        for m in [35, 12]
    }
    rng = np.random.default_rng(SEED)
    ix = (
        (rng.integers(0, 500, size=(3000, 25))[:, :, None] + np.arange(20)) % 500
    ).reshape(3000, 500)
    sim = base.baseline_sim(500, 50000)
    daily = []
    tables = {"backtest": [], "recent": []}
    for name, p in r["pred"].items():
        if (
            p.shape != y.shape
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
            or np.max(abs(p[:, :35].sum(1) - 5)) > 1e-6
            or np.max(abs(p[:, 35:].sum(1) - 2)) > 1e-6
        ):
            raise ValueError("概率错误")
        a, e, o = fair(p[:, :35], y[:, :35], 5, keys[35])
        b, f, h = fair(p[:, 35:], y[:, 35:], 2, keys[12])
        loss = ((p - y) ** 2).mean(1)
        if name == "Uniform":
            if max(abs(loss - U)) > 1e-12:
                raise ValueError("基准错误")
            loss[:] = U
        daily.append(
            pd.DataFrame(
                dict(
                    issue=issues,
                    model=name,
                    brier=loss,
                    front_hits=a,
                    back_hits=b,
                    expected_hits=e + f,
                    legacy_hits=o + h,
                )
            )
        )
        for label, end in [("backtest", 500), ("recent", len(y))]:
            for w in (100, 300, 500):
                sl = slice(end - w, end)
                z = loss[sl]
                avg = U if name == "Uniform" else z.mean()
                lo, hi = (
                    np.quantile(skill(z)[ix].mean(1), [0.025, 0.975])
                    if w == 500
                    else [np.nan] * 2
                )
                match = (a + b)[sl].mean()
                mp = (
                    (1 + (sim >= match).sum()) / (1 + len(sim))
                    if w == 500 and name != "Uniform"
                    else np.nan
                )
                tables[label].append(
                    dict(
                        model=name,
                        periods=w,
                        start=issues[end - w],
                        end=issues[end - 1],
                        brier=avg,
                        skill_pct=skill(avg),
                        low=lo,
                        high=hi,
                        mean_matches=match,
                        expected_hits=(e + f)[sl].mean(),
                        legacy_hits=(o + h)[sl].mean(),
                        match_p=mp,
                    )
                )
    for label, x in tables.items():
        t = pd.DataFrame(x)
        mask = t.match_p.notna()
        t.loc[mask, "holm_p"] = base.holm(t.loc[mask, "match_p"].to_numpy())
        tables[label] = t
    daily = pd.concat(daily, ignore_index=True)
    old = pd.read_csv(ARCH / "v22_daily.csv", dtype={"issue": str}).query(
        "phase=='test'"
    )
    check = old.merge(daily, on=["issue", "model"], validate="one_to_one")
    if len(check) != 10500:
        raise ValueError("配对记录错误")
    check["diff"] = (check.brier_x - check.brier_y).abs()
    c = tables["backtest"].query("periods==500").copy()
    c["max_daily_delta"] = c.model.map(check.groupby("model")["diff"].max())
    for v in ["v21", "claude", "v22"]:
        ref = (
            pd.read_csv(ARCH / (v + "_benchmark.csv"), float_precision="round_trip")
            .query("periods==500")
            .set_index("model")
        )
        c[v + "_skill"] = c.model.map(ref.skill_pct)
        c[v + "_brier"] = c.model.map(ref.brier)
        c["delta_pp_" + v] = c.skill_pct - c[v + "_skill"]
    tables.update(
        comparison=c,
        daily_backtest=daily,
        feature_importance=pd.DataFrame(r["importance"]),
        rolling_weights=pd.DataFrame(r["weights"]),
    )
    return tables


def forward(d, logs):
    y = actual(d)
    idx = {i: j for j, i in enumerate(d.issue)}
    rows = []
    for v, rr in logs.items():
        for i, r in rr.items():
            l.validate(v, i, r, d)
            if i not in idx:
                continue
            for n, q in r["probabilities"].items():
                b = np.mean((np.r_[q["front"], q["back"]] - y[idx[i]]) ** 2)
                errors=(np.r_[q["front"],q["back"]]-y[idx[i]])**2
                f,g=errors[:35].mean(),errors[35:].mean()
                rows.append([v,i,n,b,skill(b),r["created_at"],f,g,100*(1-f/(5/35*(1-5/35))),100*(1-g/(2/12*(1-2/12)))])
    scores = pd.DataFrame(
        rows, columns=["version", "issue", "model", "brier", "skill_pct", "frozen_at","front_brier","back_brier","front_skill_pct","back_skill_pct"]
    )
    cum = (
        scores.groupby(["version", "model"])
        .agg(periods=("issue", "nunique"), avg_brier=("brier", "mean"))
        .reset_index()
    )
    cum["skill_pct"] = skill(cum.avg_brier)
    pair = (
        scores.merge(scores, on=["issue", "model"]).query("version_x<version_y").copy()
    )
    pair["delta_pp"] = pair.skill_pct_y - pair.skill_pct_x
    paired = (
        pair.groupby(["version_x", "version_y", "model"])
        .agg(periods=("issue", "size"), avg_delta_pp=("delta_pp", "mean"))
        .reset_index()
    )
    refs = []
    for i, r in l.read(ARCH / "v21_reference.json")["records"].items():
        row = d.iloc[idx[i]]
        for j, g in enumerate(r["groups"], 1):
            refs.append(
                [
                    i,
                    j,
                    len(set(row.iloc[2:7]) & set(g["front"])),
                    len(set(row.iloc[7:]) & set(g["back"])),
                ]
            )
    windows=[]
    for v in [l.PREV,l.NEW]:
        for n in sorted(set(pd.read_csv(ARCH/'v22_benchmark.csv').model)):
            df=scores[(scores.version==v)&(scores.model==n)].sort_values("issue")
            for width in (30,50,100):
                block=df.tail(width)
                ok=len(block)==width
                windows.append(dict(version=v,model=n,window=width,available=len(block),
                    skill_pct=skill(block.brier.mean()) if ok else np.nan,
                    front_skill_pct=block.front_skill_pct.mean() if ok else np.nan,
                    back_skill_pct=block.back_skill_pct.mean() if ok else np.nan))
    from DLT_Picks import groups
    hits=[]
    for i,r in logs[l.NEW].items():
        if i not in idx: continue
        row=d.iloc[idx[i]]
        for j,(f,g) in enumerate(groups(r),1):
            hits.append([i,j,len(set(f)&set(row.iloc[2:7])),len(set(g)&set(row.iloc[7:]))])
    return dict(
        pick_scores=pd.DataFrame(hits,columns=['issue','group','front_hits','back_hits']),
        forecast_windows=pd.DataFrame(windows),
        forecast_scores=scores,
        forecast_cumulative=cum,
        forecast_paired=paired,
        reference_scores=pd.DataFrame(
            refs, columns=["issue", "group", "front_hits", "back_hits"]
        ),
    )
