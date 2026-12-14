"""Summarize final recovery by training library lifetime, paired over seeds."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t


def summarize(root, *extras):
    report = {}
    for m in (32, 128):
        for regime in ('fixed', 'fresh'):
            rows = [json.loads((root / f'{regime}-{m}-{s}.json').read_text())
                    for s in range(1401, 1409)]
            for extra in extras:
                for seed, row in enumerate(rows, 1401):
                    row.update(json.loads((extra / f'{regime}-{m}-{seed}.json').read_text()))
            for row in rows:
                assert len({x['524288']['action_energy'] for x in row.values()}) == 1
            scores = {arm: np.array([row[arm]['524288']['action_r2'] for row in rows])
                      for arm in rows[0]}
            summary = {arm: x.mean() for arm, x in scores.items()}
            for arm in ('natural', 'weighted'):
                gap = scores['balanced'] - scores[arm]
                summary[arm+'_contrast'] = {
                    'difference': gap.mean(), 'wins': int((gap > 0).sum()),
                    'ci95': t.interval(.95, 7, loc=gap.mean(), scale=gap.std(ddof=1)/np.sqrt(8))}
            gap = scores['relabel'] - scores['balanced']
            summary['relabel_gain'] = dict(difference=gap.mean(), wins=int((gap > 0).sum()),
                                            ci95=t.interval(.95, 7, loc=gap.mean(), scale=gap.std(ddof=1)/np.sqrt(8)))
            gap = scores['relabel'] - scores['natural_relabel']
            summary['matched_gap'] = dict(difference=gap.mean(), wins=int((gap > 0).sum()),
                                          ci95=t.interval(.95, 7, loc=gap.mean(), scale=gap.std(ddof=1)/np.sqrt(8)))
            report[f'{regime}-{m}'] = summary
    return report


if __name__ == '__main__':
    print(json.dumps(summarize(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
