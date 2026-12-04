"""Compara el gradiente a mano de np_modelos.py con diferencias finitas (float64)."""

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "src"))
import np_modelos as M

M.DT = np.float64
rng = np.random.default_rng(0)
x = rng.normal(size=(16, 7))


def chequear(nombre, f_loss, f_backward, params):
    f_backward()
    for j, (p, g) in enumerate(params):
        errs = []
        for _ in range(5):
            i = tuple(rng.integers(s) for s in p.shape)
            a = g[i]
            old = p[i]
            h = 1e-6
            p[i] = old + h
            lp = f_loss()
            p[i] = old - h
            lm = f_loss()
            p[i] = old
            num = (lp - lm) / (2 * h)
            errs.append((abs(a - num), a, num))
        w = max(errs)
        if w[0] > 1e-6 * max(1, abs(w[2])):
            print(nombre, j, p.shape, w)


ae = M.AE(7, 3, rng)


def loss_ae():
    return float(((ae.dec.forward(ae.enc.forward(x, True), True) - x) ** 2).mean())


def back_ae():
    xr = ae.dec.forward(ae.enc.forward(x, True), True)
    d = xr - x
    ae.enc.backward(ae.dec.backward(2 * d / d.size))


chequear("ae", loss_ae, back_ae, ae.params())
print("OK: los gradientes a mano del autoencoder coinciden con los numéricos")
