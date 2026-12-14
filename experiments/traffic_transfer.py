"""Transfer from electricity to unseen PeMS-SF station days with frozen gates."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from scipy.stats import t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from icl_ess.real_electricity import (ElectricityData, load_electricity_data,
    sample_balanced_episodes, sample_natural_library_episodes)
from icl_ess.label_shift import fit_balanced_platt_map


def traffic(archive):
    with ZipFile(archive) as z:
        def rows(name):
            with z.open(name) as f:
                for line in f:
                    if line.strip():
                        yield np.fromstring(line.strip()[1:-1].replace(b';', b' ').decode(),
                                            sep=' ', dtype=np.float32).reshape(963, 144)
        days = np.stack([*rows('PEMS_train'), *rows('PEMS_test')])
        order = np.fromstring(z.read('randperm').strip()[1:-1].decode(), sep=' ', dtype=int)
        assert np.array_equal(np.sort(order), np.arange(1, len(days)+1))
    return days[order.argsort()].transpose(0, 2, 1)


def split(days, seed):
    rng = np.random.default_rng(seed)
    train, valid, test = np.split(rng.permutation(963), [480, 640])
    values = days.reshape(-1, 963)
    reference = values[:240*144, train]
    mean, sd = reference.mean(), reference.std()
    angle = 2*np.pi*np.arange(144)/144
    features = np.column_stack([np.ones(144)] + [f(h*angle) for h in range(1,5)
                                                for f in (np.sin, np.cos)])
    return ElectricityData((values-mean)/sd, train, valid, test, features, mean, sd)


def fit(data, windows, seed):
    rng = np.random.default_rng(seed)
    def draw(ids, start, stop, n):
        return sample_balanced_episodes(data, clients=ids, week_start=start, week_stop=stop,
                examples=n, context_points=32, ridge_penalty=1., rng=rng)
    train = draw(data.train_clients, 0, windows[0], 65536)
    valid = draw(data.validation_clients, *windows, 32768)
    models = {}
    for name in ('tree','logistic','cosine'):
        cols = slice(-1, None) if name == 'cosine' else slice(None)
        if name == 'tree':
            model = HistGradientBoostingClassifier(learning_rate=.08, max_iter=200,
                        max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=.001,
                        early_stopping=False, random_state=seed)
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train.gate_features[:, cols], train.collision)
        a, b = fit_balanced_platt_map(model.decision_function(valid.gate_features[:, cols]),
                                      valid.collision)
        models[name] = (model, cols, a, b)
    return models, valid


def run(days, electricity, seed):
    data = split(days, seed)
    source, _ = fit(electricity, (32, 40), seed)
    models, val = fit(data, (240, 320), seed)
    models['electricity'] = source['tree']
    result = {}
    for m in (2,10,112):
        test = sample_natural_library_episodes(data, clients=data.test_clients, m=m, libraries=16,
                    examples_per_library=2048, week_start=320, week_stop=len(days),
                    context_points=32, ridge_penalty=1., rng=np.random.default_rng(seed*1000+m))
        v = val.common - val.single
        w = np.where(val.collision, 1., m-1.)
        const = np.clip(np.sum(w*v*(val.target-val.single))/np.sum(w*v*v), 0., 1.)
        gates = {'single':0., 'constant':const}
        for name, (model, cols, a, b) in models.items():
            score = a*model.decision_function(test.gate_features[:, cols])+b
            gates[name] = expit(score-np.log(m-1))
            # Fit class-specific pooling weights on calibration days only.
            # The convex interpolation stays in [0,1] at any deployment prior.
            valid_score = a*model.decision_function(val.gate_features[:, cols])+b
            q = expit(valid_score-np.log(m-1))
            design = np.column_stack([1-q, q])*v[:, None]
            from scipy.optimize import lsq_linear
            scale = np.sqrt(w)
            coeff = lsq_linear(scale[:,None]*design, scale*(val.target-val.single),
                               bounds=(0.,1.)).x
            gates[name+'_fit'] = coeff[0] + (coeff[1]-coeff[0])*gates[name]
        gates['hard'] = gates['tree'] >= .5
        result[m] = {name: float(np.mean((test.single+weight*(test.common-test.single)
                                         -test.target)**2)) for name, weight in gates.items()}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    days = traffic(args.archive)
    electricity = load_electricity_data('data/uci_electricity/electricity_float32.npz',
                active_fraction_threshold=.9, split_seed=20260719, train_client_count=160,
                validation_client_count=60, train_week_stop=32, harmonics=4)
    runs = [run(days, electricity, seed) for seed in range(2301, 2309)]
    report = {'days':len(days),'runs':runs}
    for m in (2,10,112):
        loss = {key:np.array([r[m][key] for r in runs]) for key in runs[0][m]}
        report[m] = {'mse':{k:v.mean() for k,v in loss.items()}}
        for model in ('tree','electricity','tree_fit','electricity_fit'):
            for base in ('single','constant','logistic','cosine','hard','logistic_fit','cosine_fit'):
                gain = loss[base] - loss[model]
                report[m][model+' vs '+base] = [gain.mean(),int((gain>0).sum()),
                    *t.interval(.95, 7, loc=gain.mean(), scale=gain.std(ddof=1)/np.sqrt(8))]
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
