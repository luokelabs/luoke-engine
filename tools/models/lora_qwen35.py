#!/usr/bin/env python3
"""mlx-lm's LoRA trainer for Qwen3.5, made to fit in memory and in time on long prompts (docs/models/03-pilot.md, group D).

  lora_qwen35.py [--chunk 64] <the arguments of `python -m mlx_lm lora`>
  lora_qwen35.py --check          compare the chunked recurrence with mlx-lm's token-by-token one on random numbers

Qwen3.5's linear-attention layers carry a state S of [heads, Dv, Dk] numbers from one token to the next:

    S_t = g_t S_{t-1} + u_t k_t^T,   u_t = beta_t (v_t - g_t S_{t-1} k_t),   y_t = S_t q_t

Generating, mlx-lm runs this in a GPU kernel; training, it cannot (the kernel has no gradient) and runs it token by
token, keeping every intermediate state for the backward pass: hundreds of gigabytes for a prompt of a few thousand
tokens, and over a minute a step. Here the same recurrence is computed a chunk of tokens at a time. Inside a chunk
that starts from S_0, with c_i the product of g up to token i:

    (I + A) U = beta * (V - c * (K S_0^T)),   A_ij = beta_i (c_i / c_j) (k_i . k_j) for j < i
    Y = c * (Q S_0^T) + B U,                  B_ij = (c_i / c_j) (q_i . k_j) for j <= i
    S_C = c_C S_0 + U^T diag(c_C / c_j) K

The triangular solve is done once for all chunks together (--chunk steps), then one short pass over the chunks carries
the state. The numbers are the token-by-token ones up to rounding (--check). Nothing else of the trainer is touched.
A gate with one value per key dimension, or a padded batch, falls back to the token-by-token loop.
"""
from __future__ import annotations

import sys

import mlx.core as mx
from mlx_lm.models import gated_delta

CHUNK = 64
plain = gated_delta.gated_delta_ops


def chunked(q, k, v, g, beta, state=None, mask=None):
    if g.ndim != 3 or (mask is not None and not mx.all(mask).item()):
        return plain(q, k, v, g, beta, state, mask)
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if (rep := Hv // Hk) > 1:
        q, k = mx.repeat(q, rep, -2), mx.repeat(k, rep, -2)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    C = CHUNK
    N = -(-T // C)
    pad = N * C - T

    def lay(x, fill=0.0):     # [B, T, H, ...] -> [B, H, N, C, ...], float32, padded with tokens that change nothing
        x = x.astype(mx.float32)
        if pad:
            x = mx.concatenate([x, mx.full((B, pad, *x.shape[2:]), fill, dtype=mx.float32)], axis=1)
        x = x.reshape(B, N, C, *x.shape[2:])
        return mx.moveaxis(x, 3, 1)

    q, k, v, beta = lay(q), lay(k), lay(v), lay(beta)
    logc = mx.cumsum(mx.log(lay(g, 1.0)), axis=-1)                       # [B, H, N, C]: log of the decay since the chunk began
    c = mx.exp(logc)
    lower = mx.tril(mx.ones((C, C)), -1)
    ratio = mx.exp(mx.minimum(logc[..., :, None] - logc[..., None, :], 0.0))   # c_i / c_j, used only for j <= i
    A = beta[..., :, None] * ratio * (k @ k.swapaxes(-1, -2)) * lower
    Bm = ratio * (q @ k.swapaxes(-1, -2)) * mx.tril(mx.ones((C, C)))
    # (I + A) X = [beta V | beta c K], row by row: A is strictly lower triangular
    rhs = mx.concatenate([beta[..., None] * v, (beta * c)[..., None] * k], axis=-1)   # [B, H, N, C, Dv + Dk]
    rows = [rhs[..., 0:1, :]]
    for i in range(1, C):
        done = mx.concatenate(rows, axis=-2)                              # [.., i, D]
        rows.append(rhs[..., i:i + 1, :] - A[..., i:i + 1, :i] @ done)
    X = mx.concatenate(rows, axis=-2)
    W, Kbar = X[..., :Dv], X[..., Dv:]
    cq = c[..., None] * q
    tail = mx.exp(logc[..., -1:] - logc)[..., None] * k                   # diag(c_C / c_j) K
    ys = []
    for n in range(N):
        St = state.swapaxes(-1, -2)                                       # [B, H, Dk, Dv]
        U = W[:, :, n] - Kbar[:, :, n] @ St                               # [B, H, C, Dv]
        ys.append(cq[:, :, n] @ St + Bm[:, :, n] @ U)
        state = c[:, :, n, -1][..., None, None] * state + U.swapaxes(-1, -2) @ tail[:, :, n]
    y = mx.stack(ys, axis=2).reshape(B, Hv, N * C, Dv)[:, :, :T]
    return mx.moveaxis(y, 1, 2).astype(v.dtype), state


def check() -> None:
    mx.random.seed(3)
    B, T, Hk, Hv, D = 1, 301, 4, 8, 64
    q, k = mx.random.normal((B, T, Hk, D)), mx.random.normal((B, T, Hk, D))
    q, k = q / mx.linalg.norm(q, axis=-1, keepdims=True) / 8, k / mx.linalg.norm(k, axis=-1, keepdims=True)
    v = mx.random.normal((B, T, Hv, D))
    g, beta = mx.random.uniform(0.6, 1.0, (B, T, Hv)), mx.random.uniform(0.0, 1.0, (B, T, Hv))
    s0 = mx.random.normal((B, Hv, D, D)) * 0.1
    y0, s_end0 = plain(q, k, v, g, beta, s0)
    y1, s_end1 = chunked(q, k, v, g, beta, s0)
    dy, ds = mx.abs(y0 - y1).max().item(), mx.abs(s_end0 - s_end1).max().item()
    print(f"largest difference: outputs {dy:.2e} (values up to {mx.abs(y0).max().item():.2f}), final state {ds:.2e}")
    loss = lambda f: lambda v: (f(q, k, v, g, beta, s0)[0] ** 2).sum()    # noqa: E731
    g0, g1 = mx.grad(loss(plain))(v), mx.grad(loss(chunked))(v)
    dg = mx.abs(g0 - g1).max().item()
    print(f"largest difference of the gradient with respect to v: {dg:.2e} (values up to {mx.abs(g0).max().item():.2f})")
    if max(dy, ds, dg) > 1e-3:
        raise SystemExit("the chunked recurrence does not match")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check()
        sys.exit(0)
    if sys.argv[1:2] == ["--chunk"]:
        CHUNK = int(sys.argv[2])
        del sys.argv[1:3]
    gated_delta.gated_delta_ops = chunked
    from mlx_lm import lora
    sys.argv = ["mlx_lm lora", *sys.argv[1:]]
    lora.main()
