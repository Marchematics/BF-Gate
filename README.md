# BF-Gate

Code for **How Much Supervision Is Needed for Finite-Library In-Context Transfer?**, AAAI 2027.

BF-Gate learns whether two contexts share a task and adjusts the pooling probability to the deployment task library.

## Setup

Use Python 3.10+ and install on a GPU server:

```bash
python -m pip install -e .
```

## Experiments

Run these commands on the experiment server. Outputs are written under `results/`.

```bash
# Evidence calibration under three supervision sources
python experiments/run_aligned_conditional_supervision.py
python experiments/analyze_aligned_conditional_supervision.py

# Learned Markov evidence under the same three sources
python experiments/run_markov_supervision_curves.py --config configs/markov_supervision_curves_v1.json --device cuda:0 --output results/processed/markov_supervision_curves_v1

# Gaussian transfer; repeat for seeds 101, 202, 303, 404, 505
python experiments/p5_bayes_factor_gated_train.py --config configs/p6_gaussian_confirmatory.yaml --m-level low --seed 101 --device cuda:0 --out results/raw/gaussian_seed101
```

The `experiments/` directory also contains sinusoid training and calibration, matched prediction controls, Gaussian sequence probes, and Markov representation comparisons. Configurations are in `configs/`.

For electricity experiments, obtain [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86) on the experiment server and place the text file at the location in `configs/p10_external_and_shift_baselines.yaml`. Prepare it with `experiments/prepare_p10_electricity.py`, then use `experiments/p10_real_electricity_gate.py`. The dataset remains subject to its UCI license.

## Matched comparisons

The normalized likelihood-ratio example in the sample-size study uses the same sample grid for every dimension and supervision source. For Table 2 and Figure 4, all networks share initial predictions and random streams. Table 2 also includes an unlabeled network that distinguishes original pairs from pairs formed by shifting the second path by one row within each batch. The joint control adds this contrastive loss to next-state log loss on the same pairs. CPU runs use one thread per process. [Mean recovery at all checkpoints](summaries/markov.json) includes initialization and early training for every library size.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/normalized_evidence.py
python experiments/run_markov_supervision_curves.py --shared-evidence --config configs/markov_shared_evidence.json --device cpu --output results/matched
python experiments/summarize_shared_evidence.py results/matched/learning_curves.csv
python experiments/plot_shared_evidence.py results/matched/learning_curves.csv --output results/markov.pdf
```

For the electricity comparisons in Table 4, prepare the data as above. The fitted constant minimizes squared error on calibration clients, weighting the classes by their deployment frequencies.

```bash
for seed in 101 202 303 404 505; do
  OMP_NUM_THREADS=2 python experiments/p10_real_electricity_gate.py --seed "$seed" --out "results/e$seed"
done
python experiments/compare_electricity_weights.py --results results
```

## Partial labels, recurring tasks and traffic

For the sign model, use [posterior weights](summaries/partial_labels.json) for query responses and partial labels. The normalized evidence script supplies the natural and balanced comparison and a sign-moment query estimator. Table 3 compares six training rules on [fixed and fresh Markov libraries](summaries/markov_fixed.json) with the same test pairs. Select one available GPU.

```bash
mkdir -p results
python experiments/partial_labels.py > results/partial_labels.json
CUDA_VISIBLE_DEVICES=0 python experiments/fixed_library.py results/fixed
python experiments/summarize_fixed.py results/fixed > results/markov_fixed.json
```

For [traffic transfer](summaries/traffic_fit.json), prepare electricity as above and obtain the original [UCI PEMS-SF archive](https://archive.ics.uci.edu/ml/machine-learning-databases/00204/PEMS-SF.zip) on the server. The script restores chronological order and repeats the station split eight times. The electricity classifier stays frozen. Results ending in `_fit` use two pooling weights estimated from traffic calibration responses.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python experiments/traffic_transfer.py data/pems/pems.zip results/traffic_fit.json
```
