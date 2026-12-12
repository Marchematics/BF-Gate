"""Real electricity-client episodes for external collision-transfer tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray
SLOTS_PER_WEEK = 7 * 96
SLOTS_2014 = 365 * 96


@dataclass(frozen=True)
class ElectricityData:
    values: Array
    train_clients: Array
    validation_clients: Array
    test_clients: Array
    slot_features: Array
    normalization_mean: float
    normalization_sd: float


@dataclass(frozen=True)
class ElectricityEpisodes:
    gate_features: Array
    single: Array
    common: Array
    target: Array
    collision: Array
    library_id: Array


def _weekly_fourier_features(harmonics: int) -> Array:
    slot = np.arange(SLOTS_PER_WEEK, dtype=float)
    angle = 2.0 * np.pi * slot / SLOTS_PER_WEEK
    columns = [np.ones(SLOTS_PER_WEEK)]
    for harmonic in range(1, harmonics + 1):
        columns.extend(
            [np.sin(harmonic * angle), np.cos(harmonic * angle)]
        )
    return np.column_stack(columns)


def load_electricity_data(
    cache_path: str,
    *,
    active_fraction_threshold: float,
    split_seed: int,
    train_client_count: int,
    validation_client_count: int,
    train_week_stop: int,
    harmonics: int,
) -> ElectricityData:
    """Load, filter, split, and train-normalize the 2014 UCI client matrix."""

    with np.load(cache_path, allow_pickle=True) as loaded:
        full = np.asarray(loaded["values"], dtype=np.float32)
    if full.ndim != 2 or full.shape[0] < SLOTS_2014:
        raise ValueError("electricity cache has the wrong shape")
    values = full[-SLOTS_2014:]
    active = np.mean(values > 0.0, axis=0) > active_fraction_threshold
    eligible = np.flatnonzero(active)
    required = train_client_count + validation_client_count + 112
    if len(eligible) < required:
        raise ValueError(f"only {len(eligible)} eligible clients; need at least {required}")
    permutation = np.random.default_rng(split_seed).permutation(eligible)
    train_clients = np.sort(permutation[:train_client_count])
    validation_clients = np.sort(
        permutation[train_client_count : train_client_count + validation_client_count]
    )
    test_clients = np.sort(
        permutation[train_client_count + validation_client_count :]
    )
    transformed = np.log1p(values.astype(np.float64))
    train_rows = slice(0, train_week_stop * SLOTS_PER_WEEK)
    train_reference = transformed[train_rows][:, train_clients]
    mean = float(np.mean(train_reference))
    sd = float(np.std(train_reference))
    if sd <= 0.0:
        raise ValueError("training normalization must have positive scale")
    transformed = ((transformed - mean) / sd).astype(np.float32)
    return ElectricityData(
        values=transformed,
        train_clients=train_clients,
        validation_clients=validation_clients,
        test_clients=test_clients,
        slot_features=_weekly_fourier_features(harmonics).astype(np.float32),
        normalization_mean=mean,
        normalization_sd=sd,
    )


def _ridge_summaries(x: Array, y: Array, ridge: float) -> tuple[Array, Array, Array, Array]:
    batch, _, dimension = x.shape
    gram = np.einsum("bki,bkj->bij", x, x)
    rhs = np.einsum("bki,bk->bi", x, y)
    precision = gram + ridge * np.eye(dimension)[None]
    beta = np.linalg.solve(precision, rhs[..., None])[..., 0]
    fitted = np.einsum("bki,bi->bk", x, beta)
    residual_mse = np.mean(np.square(y - fitted), axis=1)
    return beta, gram, rhs, residual_mse


def _episodes_from_assignments(
    data: ElectricityData,
    *,
    client1: Array,
    client2: Array,
    week_start: int,
    week_stop: int,
    context_points: int,
    ridge_penalty: float,
    library_id: Array,
    rng: np.random.Generator,
) -> ElectricityEpisodes:
    client1, client2 = np.asarray(client1), np.asarray(client2)
    if client1.shape != client2.shape or client1.ndim != 1:
        raise ValueError("client assignments must be equal-length vectors")
    count = len(client1)
    weeks = week_stop - week_start
    if weeks < 2:
        raise ValueError("at least two weeks are required")
    week1 = rng.integers(week_start, week_stop, size=count)
    week2 = week_start + (
        (week1 - week_start + rng.integers(1, weeks, size=count)) % weeks
    )
    position1 = rng.integers(SLOTS_PER_WEEK, size=(count, context_points))
    position2 = rng.integers(SLOTS_PER_WEEK, size=(count, context_points))
    query_position = rng.integers(SLOTS_PER_WEEK, size=count)
    overlap = np.any(position1 == query_position[:, None], axis=1)
    while np.any(overlap):
        query_position[overlap] = rng.integers(SLOTS_PER_WEEK, size=int(np.sum(overlap)))
        overlap = np.any(position1 == query_position[:, None], axis=1)

    time1 = week1[:, None] * SLOTS_PER_WEEK + position1
    time2 = week2[:, None] * SLOTS_PER_WEEK + position2
    query_time = week1 * SLOTS_PER_WEEK + query_position
    y1 = data.values[time1, client1[:, None]].astype(np.float64)
    y2 = data.values[time2, client2[:, None]].astype(np.float64)
    target = data.values[query_time, client1].astype(np.float64)
    x1 = data.slot_features[position1].astype(np.float64)
    x2 = data.slot_features[position2].astype(np.float64)
    xq = data.slot_features[query_position].astype(np.float64)

    beta1, gram1, rhs1, residual1 = _ridge_summaries(x1, y1, ridge_penalty)
    beta2, gram2, rhs2, residual2 = _ridge_summaries(x2, y2, ridge_penalty)
    dimension = x1.shape[-1]
    pooled_precision = gram1 + gram2 + ridge_penalty * np.eye(dimension)[None]
    pooled_beta = np.linalg.solve(
        pooled_precision, (rhs1 + rhs2)[..., None]
    )[..., 0]
    single = np.einsum("bi,bi->b", xq, beta1)
    common = np.einsum("bi,bi->b", xq, pooled_beta)

    average = 0.5 * (beta1 + beta2)
    absolute_difference = np.abs(beta1 - beta2)
    product = beta1 * beta2
    norms = np.linalg.norm(beta1, axis=1) * np.linalg.norm(beta2, axis=1)
    cosine = np.sum(product, axis=1) / np.maximum(norms, 1e-8)
    moments = np.column_stack(
        [
            0.5 * (np.mean(y1, axis=1) + np.mean(y2, axis=1)),
            np.abs(np.mean(y1, axis=1) - np.mean(y2, axis=1)),
            0.5 * (np.std(y1, axis=1) + np.std(y2, axis=1)),
            np.abs(np.std(y1, axis=1) - np.std(y2, axis=1)),
            0.5 * (residual1 + residual2),
            np.abs(residual1 - residual2),
            cosine,
        ]
    )
    gate_features = np.column_stack(
        [average, absolute_difference, product, moments]
    )
    return ElectricityEpisodes(
        gate_features=gate_features.astype(np.float32),
        single=single.astype(np.float32),
        common=common.astype(np.float32),
        target=target.astype(np.float32),
        collision=(client1 == client2),
        library_id=np.asarray(library_id, dtype=int),
    )


def sample_balanced_episodes(
    data: ElectricityData,
    *,
    clients: Array,
    week_start: int,
    week_stop: int,
    examples: int,
    context_points: int,
    ridge_penalty: float,
    rng: np.random.Generator,
) -> ElectricityEpisodes:
    """Sample exactly balanced same-client and distinct-client episodes."""

    clients = np.asarray(clients)
    client1_index = rng.integers(len(clients), size=examples)
    collision = np.arange(examples) < examples // 2
    collision = collision[rng.permutation(examples)]
    offset = rng.integers(1, len(clients), size=examples)
    client2_index = np.where(
        collision, client1_index, (client1_index + offset) % len(clients)
    )
    return _episodes_from_assignments(
        data,
        client1=clients[client1_index],
        client2=clients[client2_index],
        week_start=week_start,
        week_stop=week_stop,
        context_points=context_points,
        ridge_penalty=ridge_penalty,
        library_id=np.full(examples, -1),
        rng=rng,
    )


def sample_natural_library_episodes(
    data: ElectricityData,
    *,
    clients: Array,
    m: int,
    libraries: int,
    examples_per_library: int,
    week_start: int,
    week_stop: int,
    context_points: int,
    ridge_penalty: float,
    rng: np.random.Generator,
) -> ElectricityEpisodes:
    """Sample natural-prior episodes from refreshed held-out client libraries."""

    clients = np.asarray(clients)
    if m > len(clients):
        raise ValueError("library size exceeds held-out client count")
    pieces: list[ElectricityEpisodes] = []
    for library_index in range(libraries):
        library = rng.choice(clients, size=m, replace=False)
        first = rng.integers(m, size=examples_per_library)
        second = rng.integers(m, size=examples_per_library)
        pieces.append(
            _episodes_from_assignments(
                data,
                client1=library[first],
                client2=library[second],
                week_start=week_start,
                week_stop=week_stop,
                context_points=context_points,
                ridge_penalty=ridge_penalty,
                library_id=np.full(examples_per_library, library_index),
                rng=rng,
            )
        )
    return ElectricityEpisodes(
        **{
            field: np.concatenate([getattr(piece, field) for piece in pieces])
            for field in ElectricityEpisodes.__dataclass_fields__
        }
    )
