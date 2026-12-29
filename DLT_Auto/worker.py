"""Workers do not import the parent training engine or the other backend."""
import faulthandler
import json
import os
import sys
from pathlib import Path
import numpy as np
SEED=20261222
WARM=500


def lstm_last(seq, z):
    """Final hidden state of this model's one-layer, batch-first LSTM.

    A one-row evaluation can fail in the fused CPU implementation. Use the
    same weights and zero initial states, without invoking the fused RNN.
    Gate order per https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html
    """
    from torch.nn.functional import linear

    if (seq.num_layers != 1 or not seq.batch_first or seq.bidirectional or
            seq.proj_size or not seq.bias or z.ndim != 3 or z.shape[1] == 0):
        raise ValueError("当前 LSTM 结构不支持逐步计算")
    h = z.new_zeros((z.shape[0], seq.hidden_size))
    cell = z.new_zeros(h.shape)
    inputs = linear(z, seq.weight_ih_l0, seq.bias_ih_l0)
    for x_t in inputs.unbind(dim=1):
        gates = x_t + linear(h, seq.weight_hh_l0, seq.bias_hh_l0)
        i, f, g, o = gates.chunk(4, dim=-1)
        cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
        h = o.sigmoid() * cell.tanh()
    return h


def run_lstm(seq, z):
    if z.shape[0] == 1:
        if not seq.training:
            print("    LSTM 单期计算 · 使用原权重逐步计算", flush=True)
        return lstm_last(seq, z)
    try:
        output, _ = seq(z)
    except RuntimeError as exc:
        if "could not create a primitive" not in str(exc).lower():
            raise
        print(f"    LSTM 批量计算改用原权重逐步计算，原因为 {exc}", flush=True)
        return lstm_last(seq, z)
    return output[:, -1, :]


def factory(name, config):
    if name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=45 if config == 0 else 70,
            max_depth=1 if config == 0 else 2,
            learning_rate=0.04,
            reg_lambda=25,
            min_child_weight=80,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=1,
            random_state=SEED,
        )
def neural(name, x, k, start, end, config):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(SEED + start)
    lag = 20 if config == 0 else 40
    m = x.shape[1]
    h = 16
    X = torch.from_numpy(
        np.stack([x[i - lag : i] for i in range(lag, end)]).astype("float32")
    )
    Y = torch.from_numpy(x[lag:start].astype("float32"))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if name == "LSTM":
                self.seq = nn.LSTM(m, h, batch_first=True)
            else:
                self.embed = nn.Linear(m, h)
                self.pos = nn.Parameter(torch.zeros(1, lag, h))
                self.seq = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(h, 2, 32, dropout=0.1, batch_first=True),
                    1,
                )
            self.head = nn.Linear(h, m)

        def forward(self, z):
            if name == "LSTM":
                return self.head(run_lstm(self.seq, z))
            a = self.seq(self.embed(z) + self.pos)
            return self.head(a[:, -1, :])

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03)
    loss = nn.BCEWithLogitsLoss()
    tr = X[WARM - lag : start - lag]
    yy = Y[WARM - lag :]
    generator = torch.Generator().manual_seed(SEED + start)
    for epoch in range(6):
        if epoch in (0,5):print(f"    {name} 第 {epoch+1}/6 轮",flush=True)
        net.train()
        for ix in torch.randperm(len(tr), generator=generator).split(128):
            opt.zero_grad()
            l = loss(net(tr[ix]), yy[ix])
            l.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(X[start - lag : end - lag])).numpy()
    if p.shape != (end - start, m) or not np.isfinite(p).all():
        raise ValueError(f"{name} 输出形状或数值异常")
    return p



def main():
    kind,base=sys.argv[1],Path(sys.argv[2])
    for line in sys.stdin:
        faulthandler.dump_traceback_later(90,repeat=False)
        a=json.loads(line)
        with np.load(base.with_suffix('.npz'),allow_pickle=False) as data:
            if kind=='torch':
                if 'torch' not in sys.modules:
                    import torch
                    torch.set_num_interop_threads(1)
                    print('  PyTorch',torch.__version__,'已就绪',flush=True)
                if 'xgboost' in sys.modules:raise RuntimeError('工作进程未隔离')
                p=neural(x=data['x'],**a)
                result=dict(pred=p)
            elif kind=='xgboost':
                fresh='xgboost' not in sys.modules
                clf=factory('XGBoost',a['config'])
                if fresh:print('  XGBoost',sys.modules['xgboost'].__version__,'已就绪',flush=True)
                if 'torch' in sys.modules:raise RuntimeError('工作进程未隔离')
                clf.fit(data['train'],data['y'])
                result=dict(pred=clf.predict_proba(data['test'])[:,1],importance=clf.feature_importances_)
            else:
                raise ValueError(kind)
        np.savez(base.with_suffix('.tmp.npz'),**result)
        os.replace(base.with_suffix('.tmp.npz'),base.with_suffix('.result.npz'))
        faulthandler.cancel_dump_traceback_later()
if __name__=='__main__':main()
