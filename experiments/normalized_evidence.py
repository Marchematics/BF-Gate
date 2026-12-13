"""Sample the finite sign library in Theorem 2 via exact categorical counts."""
import argparse
import json

import numpy as np


def risk(rng, d, m, n, source, repeats):
    # With J uniform, S = B X_J is a fair sign on unrelated tasks.
    # On a match its conditional mean is beta_J = sqrt(d) theta_J.
    # W = (Y - 1/2)/(T' - 1/2) equals one on matches and is a
    # fair independent sign otherwise. Thus S and SW have the same law.
    beta = np.full(d, 0.25)
    beta[1::2] *= -1
    match = {"Q": 1/m, "N": 1/m, "B": 0.5}[source]
    bias = beta * match if source == "Q" else beta
    mass = 1.0 if source == "Q" else match
    probs = np.r_[mass*(1+bias)/(2*d), mass*(1-bias)/(2*d), 1-mass]
    counts = rng.multinomial(n, probs, size=repeats)
    est = np.clip((counts[:,:d]-counts[:,d:2*d]) * (d/(n*match)), -0.5, 0.5)
    # Integrate over the natural test law. The factor Delta^2=1/4 cancels.
    num, den = 0., 0.
    for sign in (-1, 1):
        weight = 1 + sign*beta/m
        p = (1 + sign*beta)/(m + sign*beta)
        phat = (1 + sign*est)/(m + sign*est)
        num += ((phat-p)**2*weight).sum(axis=1)
        den += (p**2*weight).sum()
    return float(np.mean(num/den))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=4096)
    args = parser.parse_args()
    rng = np.random.default_rng(21342)
    result = {}
    for d in (4, 16, 64):
        for m in (4, 16, 64):
            for source in ("Q", "N", "B"):
                # Same grid for all sources, dimensions and library sizes.
                curve = {}
                for exponent in range(3, 31):
                    n = 2**exponent
                    curve[n] = risk(rng, d, m, n, source, args.repeats)
                hi = next(k for k,v in curve.items() if v <= .01)
                lo = hi//2
                frac = (curve[lo]-.01)/(curve[lo]-curve[hi])
                result[f"{d},{m},{source}"] = dict(n01=lo*2**frac, risk=curve)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
