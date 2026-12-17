"""CPU-only learned residual estimators. No benchmark imports or dataset access.

Generate fresh training batches from random smooth and switching 2D motion.
Both networks share a robust straight-line anchor and per-axis preprocessing.
Each gets 10 ordered tokens summarizing 5 or 6 observations per half second.
Train all parameters by reverse-mode differentiation and Adam. No tuning on
the benchmark. Rebuild with OPENBLAS_NUM_THREADS=1 python learned.py models.npz
"""

import argparse
import numpy as np

SEED = 702317
STEPS = 1600
BATCH = 96
SCALE = np.array([20.0, 20.0])  # m and m/s
NAMES = ("LSTM", "Transformer")


def _training_batch(rng, n):
    """Independent trajectory, sensor noise, timestamps and disruptions per window."""

    def random(lo, hi):
        return rng.uniform(lo, hi, (n, 1))

    t = np.broadcast_to(np.linspace(0.0, 5.0, 51), (n, 51)).copy()
    t[:, 1:-1] += rng.uniform(-0.043, 0.043, (n, 49))
    dt = np.diff(t)
    phi = random(-np.pi, np.pi)
    origin = random(1500, 16500) * np.exp(1j * phi)
    # Use complex north + i*east for independent radial and tangential motion.
    heading = random(-np.pi, np.pi)
    speed = random(75, 360)
    change = t[:, 1:] > random(1.0, 8.0)
    omega = np.where(change, random(-0.12, 0.12), random(-0.12, 0.12))
    omega *= random(0, 1) > 0.35
    accel = np.where(change, random(-8.0, 8.0), random(-8.0, 8.0))
    accel *= random(0, 1) > 0.35
    vel = (speed + np.cumsum(accel * dt, axis=1)) * np.exp(
        1j * (heading + np.cumsum(omega * dt, axis=1))
    )
    v = np.hstack([speed * np.exp(1j * heading), vel])
    pos = np.hstack([origin, origin + np.cumsum(0.5 * (v[:, 1:] + v[:, :-1]) * dt, axis=1)])
    truth = np.stack([pos[:, -1].imag, pos[:, -1].real, v[:, -1].imag, v[:, -1].real], 1)
    noise = random(0.65, 1.45)
    r = abs(pos) + rng.normal(size=t.shape) * 10 * noise
    a = np.angle(pos) + rng.normal(size=t.shape) * 0.01 * noise
    # Occasional isolated or persistent contamination, and random missing spans.
    start = random(0.4, 5.0)
    bad = (t >= start) & (t <= start + random(0.09, 0.68)) & (random(0, 1) < 0.34)
    r += bad * random(-260.0, 260.0)
    a += bad * random(-0.07, 0.07)
    start = random(0.5, 5.0)
    gap = (t >= start) & (t <= start + random(0.2, 1.6)) & (random(0, 1) < 0.28)
    return t, np.where(gap, 0.0, r), a, ~gap, truth


def _line(t, y, w):
    den = w.sum(axis=2, keepdims=True)
    tm = (w * t).sum(axis=2, keepdims=True) / den
    ym = (w * y).sum(axis=2, keepdims=True) / den
    vel = (w * (t - tm) * y).sum(axis=2, keepdims=True) / (w * (t - tm) ** 2).sum(
        axis=2, keepdims=True
    )
    return ym - vel * tm, vel


def _anchor(time, r, a, valid):
    # One local frame per window. All inputs have already arrived at query time.
    t = (time - time[:, -1:])[:, None, :]
    xy = r[:, None, :] * np.stack([np.sin(a), np.cos(a)], axis=1)
    anchor, _ = _line(t, xy, valid[:, None, :])
    bearing = np.arctan2(anchor[:, 0, 0], anchor[:, 1, 0])
    c, s = np.cos(bearing), np.sin(bearing)
    basis = np.stack([np.stack([s, c], -1), np.stack([c, -s], -1)], axis=1)
    z = basis @ xy
    # Project nominal 10 m, 0.01 rad noise into each local component.
    u = a - bearing[:, None]
    proj = np.stack([np.cos(u), np.sin(u)], 1)
    sigma = np.sqrt(
        (10 * proj) ** 2 + (0.01 * r[:, None, :]) ** 2 * np.maximum(0.0, 1.0 - proj**2)
    )
    sigma = np.maximum(sigma, 8.0)
    weights = valid[:, None, :] / sigma**2
    w = weights
    for _ in range(5):
        p, v = _line(t, z, w)
        err = z - p - v * t
        # Huber reweighting with margin for real maneuver curvature.
        w = weights / np.maximum(1.0, abs(err) / (1.7 * sigma + 12.0))
    state = np.concatenate([p, v], axis=2)
    return state, basis, err, sigma, t


def _tokens(err, sigma, t, valid):
    valid = valid[:, None, :]
    cuts = [0, 6, 11, 16, 21, 26, 31, 36, 41, 46]

    def total(x):
        return np.add.reduceat(x * valid, cuts, axis=2)

    count = total(1.0)
    denom = np.maximum(count, 1.0)
    # Saturate extreme observations before pooling. Preserve time and availability.
    resid = np.clip(err / (sigma + 8.0), -4.0, 4.0)
    avg = total(resid) / denom
    features = [
        avg,
        total(np.clip(err / 40.0, -4.0, 4.0)) / denom,
        np.sqrt(np.maximum(0.0, total(resid**2) / denom - avg**2)),
        total(np.log(sigma / 25.0)) / denom,
        np.broadcast_to(count / 5.0, avg.shape),
        np.broadcast_to(total(t / 2.5 + 1.0) / denom, avg.shape),
        np.broadcast_to(np.linspace(-1.0, 1.0, 10), avg.shape),
    ]
    return np.stack(features, axis=-1).reshape(-1, 10, len(features))


def _init(rng, name, h=20):
    def w(i, j):
        return rng.normal(0.0, (2.0 / (i + j)) ** 0.5, (i, j))

    if name == "LSTM":
        b = np.zeros((4, h))
        b[1] = 1.0
        return dict(
            gates=w(7 + h, 4 * h), bias=b.ravel(), out=w(h, 2) * 0.15, offset=np.zeros(2)
        )
    return dict(
        embed=w(7, h),
        bias=np.zeros(h),
        qkv=w(h, 3 * h),
        proj=w(h, h),
        ff=w(h, 2 * h),
        fb=np.zeros(2 * h),
        back=w(2 * h, h),
        out=w(h, 2) * 0.15,
        offset=np.zeros(2),
    )


def _lstm(p, x):
    h = np.zeros((len(x), len(p["out"])))
    c = np.zeros_like(h)
    trace = []
    for token in x.transpose(1, 0, 2):
        u = np.hstack([token, h])
        raw = (u @ p["gates"] + p["bias"]).reshape(len(x), 4, -1)
        i, f, o = (1.0 / (1 + np.exp(-raw[:, :3]))).transpose(1, 0, 2)
        g = np.tanh(raw[:, 3])
        old = c
        c = f * c + i * g
        z = np.tanh(c)
        h = o * z
        trace.append((u, i, f, o, g, z, old))

    def backward(dh):
        dc = dw = db = 0.0
        for u, i, f, o, g, z, old in reversed(trace):
            dc = dc + dh * o * (1 - z * z)
            dr = np.hstack(
                [
                    dc * g * i * (1 - i),
                    dc * old * f * (1 - f),
                    dh * z * o * (1 - o),
                    dc * i * (1 - g * g),
                ]
            )
            dw = dw + u.T @ dr
            db = db + dr.sum(0)
            dc = dc * f
            dh = dr @ p["gates"][x.shape[2] :].T
        return dict(gates=dw, bias=db)

    return h, backward


def _norm(x):
    m = x - x.mean(-1, keepdims=True)
    s = np.sqrt((m * m).mean(-1, keepdims=True) + 1.0e-5)
    y = m / s

    def backward(d):
        return (d - d.mean(-1, keepdims=True) - y * (y * d).mean(-1, keepdims=True)) / s

    return y, backward


def _transformer(p, x):
    # One bidirectional single-head encoder block, pooled at the window end.
    n, length, _ = x.shape
    a = x @ p["embed"] + p["bias"]
    q, k, v = np.split(a @ p["qkv"], 3, axis=2)
    scale = np.sqrt(a.shape[2])
    logits = (q @ k.swapaxes(1, 2)) / scale
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    context = w @ v
    b, norm1 = _norm(a + context @ p["proj"])
    f = np.tanh(b @ p["ff"] + p["fb"])
    y, norm2 = _norm(b + f @ p["back"])

    def backward(d):
        def outer(u, v):
            return u.reshape(n * length, -1).T @ v.reshape(n * length, -1)

        db = norm2(np.broadcast_to(d[:, None, :] / length, y.shape))
        df = (db @ p["back"].T) * (1 - f * f)
        da = norm1(db + df @ p["ff"].T)
        dc = da @ p["proj"].T
        dw = dc @ v.swapaxes(1, 2)
        dl = w * (dw - (w * dw).sum(-1, keepdims=True)) / scale
        dqkv = np.concatenate([dl @ k, dl.swapaxes(1, 2) @ q, w.swapaxes(1, 2) @ dc], axis=2)
        de = da + dqkv @ p["qkv"].T
        return dict(
            back=outer(f, db),
            ff=outer(b, df),
            fb=df.sum((0, 1)),
            proj=outer(context, da),
            qkv=outer(a, dqkv),
            embed=outer(x, de),
            bias=de.sum((0, 1)),
        )

    return y.mean(1), backward


def _forward(p, x, target=None):
    h, grad = (_lstm if "gates" in p else _transformer)(p, x)
    pred = h @ p["out"] + p["offset"]
    if target is None:
        return pred
    diff = pred - target
    d = np.clip(diff, -2.0, 2.0) / len(x)
    grads = grad(d @ p["out"].T)
    grads.update(out=h.T @ d, offset=d.sum(0))
    loss = np.where(abs(diff) < 2.0, 0.5 * diff**2, 2.0 * abs(diff) - 2.0).sum() / len(x)
    return loss, grads


def train(path, steps=STEPS):
    """Fixed-size run. No validation data is used to change weights or settings."""
    rng = np.random.default_rng(SEED)
    models = {name: _init(rng, name) for name in NAMES}
    m, v = {}, {}
    for step in range(1, steps + 1):
        t, r, a, valid, truth = _training_batch(rng, BATCH)
        state, basis, *rest = _anchor(t, r, a, valid)
        x = _tokens(*rest, valid)
        local = basis @ truth.reshape(-1, 2, 2).swapaxes(1, 2)
        target = ((local - state) / SCALE).reshape(-1, 2)
        lr = 0.003 * min(1.0, step / 50.0, 0.1 + (steps - step) / (steps * 0.3))
        for name, p in models.items():
            loss, grads = _forward(p, x, target)
            if not np.isfinite(loss):
                raise ArithmeticError(name)
            for key, g in grads.items():
                idx = name, key
                m[idx] = 0.9 * m.get(idx, 0.0) + 0.1 * g
                v[idx] = 0.999 * v.get(idx, 0.0) + 0.001 * g * g
                p[key] -= (lr * m[idx] / (1 - 0.9**step)) / (
                    np.sqrt(v[idx] / (1 - 0.999**step)) + 1.0e-8
                )
            if step % 400 == 0:
                print(step, name, round(loss, 5), flush=True)
    np.savez(
        path,
        **{
            name + "_" + k: v.astype("float32")
            for name, p in models.items()
            for k, v in p.items()
        }
    )


def load_models(path):
    with np.load(path, allow_pickle=False) as data:
        return {
            name: {
                k[len(name) + 1 :]: data[k].astype(float)
                for k in data
                if k.startswith(name + "_")
            }
            for name in NAMES
        }


def _from_rows(rows):
    a = np.asarray(rows, dtype=float)
    if a.shape != (51, 3) or not np.isfinite(a[:, 0]).all() or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("51 consecutive timestamps required")
    valid = np.isfinite(a[:, 1]) & np.isfinite(a[:, 2])
    if valid.sum() < 2:
        raise ValueError("at least two detections required")
    t, r, az = np.nan_to_num(a).T
    return _anchor(t[None], r[None], az[None], valid[None]), valid[None]


def _world(basis, state):
    return (basis[0].T @ state[0]).T.ravel()


def robust(rows):
    (state, basis, *_), _ = _from_rows(rows)
    return _world(basis, state)


def predict(models, rows):
    (state, basis, *rest), valid = _from_rows(rows)
    x = _tokens(*rest, valid)
    return {
        name: _world(basis, state + _forward(model, x).reshape(1, 2, 2) * SCALE)
        for name, model in models.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    train(parser.parse_args().path)
