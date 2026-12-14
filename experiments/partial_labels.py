"""Estimate relative prediction risk using the observed score in the sign model."""
import json

import numpy as np


def crossing(rng, d, m, groups, repeats=4096):
    # Each group is (probability, posterior match probability at theta=0).
    # Given that group and index j, the sign has mean q * beta[j].
    beta = np.full(d, 0.25)
    beta[1::2] *= -1
    mass, q = np.asarray(groups).T
    info = mass @ (q**2)
    plus = mass[:, None] * (1 + q[:, None]*beta) / (2*d)
    minus = mass[:, None] / d - plus
    probs = np.r_[plus.ravel(), minus.ravel(), 1-mass.sum()]
    curve = {}
    for exponent in range(3, 31):
        n = 2**exponent
        counts = rng.multinomial(n, probs, size=repeats)
        pos, neg = counts[:, :-1].reshape(repeats, 2, len(q), d).transpose(1, 0, 2, 3)
        score = ((pos-neg) * q[None, :, None]).sum(axis=1)
        est = np.clip(score * (d/(n*info)), -0.5, 0.5)
        num, den = 0., 0.
        for sign in (-1, 1):
            weight = 1 + sign*beta/m
            p = (1 + sign*beta)/(m + sign*beta)
            phat = (1 + sign*est)/(m + sign*est)
            num += ((phat-p)**2*weight).sum(axis=1)
            den += (p**2*weight).sum()
        curve[n] = float(np.mean(num/den))
    hi = next(k for k,v in curve.items() if v <= .01)
    lo = hi//2
    frac = (curve[lo]-.01)/(curve[lo]-curve[hi])
    return dict(n01=lo*2**frac, information=info, risk=curve)


if __name__ == "__main__":
    rng = np.random.default_rng(21343)
    m = 64
    r = 1/m
    result = {}
    for d in (4, 16, 64):
        result[f"query_d{d}"] = crossing(rng, d, m, [((1+r)/2, 2*r/(1+r))])
    for eta in (0, 1/(m+1), .25, 1):
        result[f"eta_{eta}"] = crossing(rng, 64, m, [(eta*r, 1), (1-eta, r)])
    print(json.dumps(result, indent=2, allow_nan=False))
