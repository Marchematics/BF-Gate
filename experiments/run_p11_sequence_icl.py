"""P11 sequence-ICL benchmark: supervision channels for finite-library transfer.

This is the O4 study of the P11 protocol
(``reports/p11_reviewer_objection_protocol.md``).  A decoder-only Transformer
is trained on the paper's finite task library through a sequence interface.
All arms share one backbone, one episode stream, one optimizer schedule and
one step budget; only the supervision channel and the deployment correction
differ.

Arms
----
``passive``
    Query prediction loss on natural-prior pairs (collision rate ``1/M``), no
    relation supervision; deployment uses the anchor-only prediction.
``natural_id``
    Natural-prior pairs plus a collision head trained on the natural relation
    rate; the head is deployed without a prior shift.
``balanced_uncorrected``
    Balanced pairs plus the collision head, deployed *without* the analytic
    prior correction.
``balanced_corrected``
    Identical training to ``balanced_uncorrected``; deployment applies
    ``logit p_dep = logit p_train - logit(1/2) + logit(1/M)``.
``balanced_pooled_same``
    Balanced collision sampling, but the pooled head is supervised only on
    same-task pairs, matching the Bayes pooling expert; deployment applies the
    same correction.  This isolates supervision of the *evidence* from
    supervision of the *prediction*.

Every episode carries exact conjugate references (single expert, pooled
expert, Bayes factor, Bayes action), so the reported quantity is excess MSE
above the label-noise floor ``sigma^2`` and the Bayes action is a reference,
not a competitor that needs training.

Raw outputs are written to ``--out`` and never overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_ess.sequence_icl import (  # noqa: E402
    ExactEpisode,
    SequenceICLConfig,
    sample_exact_episode,
    sample_library,
)


ARMS = (
    "passive",
    "natural_id",
    "balanced_uncorrected",
    "balanced_corrected",
    "balanced_pooled_same",
    "payoff_weighted",
    "offset_calibrated",
)
BALANCED_ARMS = (
    "balanced_uncorrected",
    "balanced_corrected",
    "balanced_pooled_same",
    "payoff_weighted",
    "offset_calibrated",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    m: int = 32
    d: int = 8
    k1: int = 12
    k2: int = 12
    tau: float = 1.0
    sigma: float = 0.25
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    mlp_ratio: int = 4
    steps: int = 20_000
    batch_size: int = 256
    lr: float = 8e-4
    min_lr: float = 8e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    lambda_collision: float = 1.0
    eval_libraries: int = 16
    eval_examples: int = 4_096
    feature_vocab: int = 17
    # ``one_hot``  -- feature tokens are indices into a finite vocabulary and
    #                 the exact design is the matching one-hot matrix;
    # ``gaussian`` -- feature tokens are standard normal values and the exact
    #                 design is the same matrix, matching the paper's Gaussian
    #                 reference model (isotropic unit-variance covariates).
    feature_mode: str = "gaussian"
    # ``full``      -- the transformer must predict the query from context and
    #                  the gate is applied to the model's own pooled pathway.
    # ``gate_only`` -- the transformer learns the relation gate itself, and the
    #                  two experts are supplied exactly.  This isolates the
    #                  supervision channel from single-context regression error.
    readout: str = "full"
    seed: int = 0
    device: str = "cuda"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class SequenceICLTransformer(nn.Module):
    """Decoder-only Transformer over interleaved context and query tokens.

    A token is ``(feature_index, response)``.  The anchor context occupies
    positions ``0 .. k1-1``, the auxiliary context ``k1 .. k1+k2-1`` and the
    query is the final position.  Segment embeddings mark the three groups and
    causal masking prevents any token from reading the query target.
    """

    def __init__(self, cfg: BenchmarkConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.cfg = cfg
        self.feature_mode = cfg.feature_mode
        if cfg.feature_mode == "one_hot":
            self.feature_embedding: nn.Module = nn.Embedding(cfg.feature_vocab, cfg.d_model)
            self.feature_projection: nn.Module = nn.Identity()
        elif cfg.feature_mode == "gaussian":
            self.feature_embedding = nn.Identity()
            self.feature_projection = nn.Linear(1, cfg.d_model)
        else:
            raise ValueError(f"unknown feature_mode {cfg.feature_mode!r}")
        self.response_projection = nn.Linear(1, cfg.d_model)
        self.segment_embedding = nn.Embedding(4, cfg.d_model)
        self.expert_projection = nn.Linear(5, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.mlp_ratio * cfg.d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.prediction_head = nn.Linear(cfg.d_model, 1)
        self.collision_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 1),
        )
        # Gate readout: [collision logit, anchor, pooled, query * anchor,
        # query * pooled] -> residual on the logit.
        self.gate_head = nn.Sequential(
            nn.Linear(5, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 1),
        )
        nn.init.zeros_(self.prediction_head.bias)
        nn.init.zeros_(self.collision_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        responses: torch.Tensor,
        segments: torch.Tensor,
        *,
        auxiliary_slice: tuple[int, int] | None = None,
        expert: torch.Tensor | None = None,
        return_collision: bool = False,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Return the query prediction, optionally with collision/gate outputs.

        ``expert`` is the ``(batch, 5)`` exact-expert block
        ``[anchor, pooled, anchor * query, pooled * query, query^2]`` used by
        the ``gate_only`` readout; it is ``None`` in the ``full`` readout.
        """

        if self.feature_mode == "one_hot":
            feature_embedding = self.feature_embedding(features)
        else:
            feature_embedding = self.feature_projection(features.unsqueeze(-1))
        embedded = (
            feature_embedding
            + self.response_projection(responses.unsqueeze(-1))
            + self.segment_embedding(segments)
        )
        if expert is not None:
            expert_token = self.expert_projection(expert).unsqueeze(1)
            embedded = torch.cat([embedded, expert_token], dim=1)
        hidden = self.encoder(embedded)
        hidden = self.norm(hidden)

        # The collision statistic reads the auxiliary context only, so the
        # relation head cannot trivially read the anchor or the query target.
        if auxiliary_slice is None:
            auxiliary_slice = (self.cfg.k1, self.cfg.k1 + self.cfg.k2)
        auxiliary = hidden[:, auxiliary_slice[0] : auxiliary_slice[1], :].mean(dim=1)
        collision_logit = self.collision_head(auxiliary).squeeze(-1)

        if expert is not None:
            gate_input = torch.cat(
                [collision_logit.unsqueeze(-1), expert[:, :4]], dim=-1
            )
            gate_residual = self.gate_head(gate_input).squeeze(-1)
            gate_logit = collision_logit + gate_residual
            anchor, pooled = expert[:, 0], expert[:, 1]
            gate = torch.sigmoid(gate_logit)
            query_prediction = anchor + gate * (pooled - anchor)
        else:
            # The final position is the last query-design token; the response
            # there is withheld, so this head predicts the query target.
            query_prediction = self.prediction_head(hidden[:, -1, :]).squeeze(-1)
            gate_logit = collision_logit

        outputs: list[torch.Tensor] = [query_prediction]
        if return_collision:
            outputs.append(collision_logit)
        if return_gate:
            outputs.append(gate_logit)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def sample_episode(
    icl_cfg: SequenceICLConfig,
    cfg: BenchmarkConfig,
    m: int,
    batch: int,
    *,
    generator: torch.Generator,
    device: torch.device,
    collision_rate: float | None = None,
    library: torch.Tensor | None = None,
) -> tuple[ExactEpisode, torch.Tensor]:
    """Sample an exact episode together with the design the model observes.

    The model sees a *design* (feature-index tokens) and the exact reference
    must condition on the same design, otherwise the two are not comparable.
    Every context therefore draws its feature indices at random and the exact
    conjugate machinery runs on the matching one-hot design in
    ``R**feature_vocab``.
    """

    if cfg.feature_mode == "one_hot":
        if cfg.feature_vocab < cfg.k1:
            raise ValueError("feature_vocab must be at least k1 for a full-rank design")
        permutation = torch.argsort(
            torch.rand((batch, cfg.feature_vocab), generator=generator, device=device), dim=-1
        )
        indices = permutation[:, : cfg.k1]
        query_index = torch.randint(
            cfg.feature_vocab, (batch,), generator=generator, device=device
        )
        design = nn.functional.one_hot(indices, cfg.feature_vocab).to(torch.float32)
        query_design = nn.functional.one_hot(query_index, cfg.feature_vocab).to(torch.float32)
        tokens = indices.to(torch.float32)
        query_token = torch.zeros((batch, 1), device=device)
    elif cfg.feature_mode == "gaussian":
        # Isotropic unit-variance covariates, as in the paper's Gaussian
        # reference model.  The design is flattened so that one token carries
        # one scalar covariate value; the exact reference conditions on the
        # identical matrix.
        design = torch.randn(
            (batch, cfg.k1, cfg.d), generator=generator, device=device, dtype=torch.float32
        )
        query_design = torch.randn(
            (batch, cfg.d), generator=generator, device=device, dtype=torch.float32
        )
        tokens = design.reshape(batch, -1)
        query_tokens = query_design
    else:
        raise ValueError(f"unknown feature_mode {cfg.feature_mode!r}")
    episode = sample_exact_episode(
        icl_cfg,
        m,
        batch,
        generator=generator,
        device=device,
        dtype=torch.float32,
        collision_rate=collision_rate,
        library=library,
        x1=design,
        x2=design,
        xq=query_design,
    )
    return episode, tokens, query_tokens


def build_sequences(
    episode: ExactEpisode,
    tokens: torch.Tensor,
    query_tokens: torch.Tensor,
    cfg: BenchmarkConfig,
    *,
    mask_auxiliary: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Assemble the model input sequence.

    Layout: anchor tokens, then auxiliary tokens, then the query design, whose
    responses are literal zeros.  The query design must be part of the input
    because the prediction target is a function of it; only its *response* is
    withheld.

    Returns ``(features, responses, segments, auxiliary_slice)`` where
    ``auxiliary_slice`` marks the positions the relation head pools over.
    """

    batch = episode.x1.shape[0]
    device = episode.x1.device
    per_context = tokens.shape[1]
    query_width = query_tokens.shape[1]
    total = 2 * per_context + query_width
    features = torch.zeros((batch, total), dtype=tokens.dtype, device=device)
    features[:, :per_context] = tokens
    features[:, per_context : 2 * per_context] = tokens
    features[:, 2 * per_context :] = query_tokens
    # In Gaussian mode one context of ``k`` examples expands to ``k * d``
    # tokens; each token of an example carries that example's response.
    repeat = per_context // episode.y1.shape[1]
    responses = torch.zeros((batch, total), device=device)
    responses[:, :per_context] = episode.y1.repeat_interleave(repeat, dim=1)
    if not mask_auxiliary:
        responses[:, per_context : 2 * per_context] = episode.y2.repeat_interleave(repeat, dim=1)
    segments = torch.zeros((batch, total), dtype=torch.long, device=device)
    segments[:, per_context : 2 * per_context] = 1
    segments[:, 2 * per_context :] = 2
    return features, responses, segments, (per_context, 2 * per_context)


def expert_features(episode: ExactEpisode) -> torch.Tensor:
    """Exact-expert block consumed by the ``gate_only`` readout.

    Columns are ``[anchor, pooled, query * anchor, query * pooled, query^2]``.
    ``query`` is the squared norm of the one-hot or Gaussian query design, so
    the interaction columns let a linear readout implement
    ``anchor + gate * (pooled - anchor)`` exactly.
    """

    query = torch.einsum("bd,bd->b", episode.xq, episode.xq)
    return torch.stack(
        [episode.mu1, episode.mu12, episode.mu1 * query, episode.mu12 * query, query],
        dim=-1,
    )


def forward_episode(
    cfg: BenchmarkConfig,
    model: "SequenceICLTransformer",
    episode: ExactEpisode,
    tokens: torch.Tensor,
    query_tokens: torch.Tensor,
    *,
    mask_auxiliary: bool,
    want_collision: bool,
    want_gate: bool = False,
):
    """Run the model on an episode under the configured readout."""

    features, responses, segments, auxiliary_slice = build_sequences(
        episode, tokens, query_tokens, cfg, mask_auxiliary=mask_auxiliary
    )
    expert = expert_features(episode) if cfg.readout == "gate_only" else None
    return model(
        features,
        responses,
        segments,
        auxiliary_slice=auxiliary_slice,
        expert=expert,
        return_collision=want_collision,
        return_gate=want_gate,
    )


def roc_auc(score: torch.Tensor, label: torch.Tensor) -> float:
    positive = score[label > 0]
    negative = score[label <= 0]
    if positive.numel() == 0 or negative.numel() == 0:
        return float("nan")
    sorted_negative = torch.sort(negative).values
    lower = torch.searchsorted(sorted_negative, positive, right=False).double()
    upper = torch.searchsorted(sorted_negative, positive, right=True).double()
    return float(((lower + 0.5 * (upper - lower)).mean() / negative.numel()).item())


def prior_shift(m: int) -> float:
    """Logit shift from balanced training to a uniform library of size ``m``."""

    return math.log((1.0 / m) / (1.0 - 1.0 / m))


def icl_config(cfg: BenchmarkConfig) -> SequenceICLConfig:
    """Exact-reference configuration matching the model's observed design.

    The model observes feature-index tokens, so the exact reference must live
    in ``R**feature_vocab`` (one-hot design).  ``cfg.d`` is retained only for
    interface compatibility with the other P11 studies.
    """

    feature_dim = cfg.d if cfg.feature_mode == "gaussian" else cfg.feature_vocab
    return SequenceICLConfig(
        d=feature_dim, k1=cfg.k1, k2=cfg.k2, tau=cfg.tau, sigma=cfg.sigma
    )


def lr_at(step: int, cfg: BenchmarkConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def subset(episode: ExactEpisode, keep: torch.Tensor) -> ExactEpisode:
    names = (
        "x1",
        "y1",
        "x2",
        "y2",
        "xq",
        "target",
        "same",
        "j1",
        "j2",
        "mu1",
        "mu12",
        "delta",
        "log_kappa",
        "p_m",
        "bayes",
    )
    return ExactEpisode(**{name: getattr(episode, name)[keep] for name in names})


def _replace_rows(episode: ExactEpisode, mask: torch.Tensor, donor: torch.Tensor) -> ExactEpisode:
    """Return a copy of ``episode`` with rows ``mask`` taken from ``donor``."""

    names = (
        "x1",
        "y1",
        "x2",
        "y2",
        "xq",
        "target",
        "same",
        "j1",
        "j2",
        "mu1",
        "mu12",
        "delta",
        "log_kappa",
        "p_m",
        "bayes",
    )
    index = torch.arange(episode.x1.shape[0], device=episode.x1.device)
    index = index.clone()
    index[mask] = donor
    return ExactEpisode(**{name: getattr(episode, name)[index] for name in names})


def train_arm(
    cfg: BenchmarkConfig,
    arm: str,
    *,
    seed: int,
    generator: torch.Generator,
) -> tuple[SequenceICLTransformer, dict[str, object]]:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    device = torch.device(cfg.device)
    torch.manual_seed(seed)
    model = SequenceICLTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )
    icl_cfg = icl_config(cfg)
    collision_rate = 0.5 if arm in BALANCED_ARMS else None
    pooled_same_only = arm == "balanced_pooled_same"

    history: list[dict[str, float]] = []
    model.train()
    started = time.time()
    skipped = 0
    for step in range(cfg.steps):
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        episode, indices, query_index = sample_episode(
            icl_cfg,
            cfg,
            cfg.m,
            cfg.batch_size,
            generator=generator,
            device=device,
            collision_rate=collision_rate,
        )
        if arm == "payoff_weighted":
            # Payoff-weighted relation sampling: within the same-task half of
            # the balanced stream, keep a pair only with probability
            # proportional to a label-blind proxy for the transfer payoff.
            # Sampling is with replacement so the step budget is unchanged.
            same_mask = episode.same > 0
            if bool(same_mask.any()):
                weight = episode.delta.detach().square()
                weight = weight / weight.clamp_min(1e-12).mean()
                keep_same = torch.rand_like(weight) < weight.clamp(max=1.0)
                # Different-task pairs are kept at the unmodified rate, so the
                # gate cannot become uniformly more conservative.
                replace = same_mask & (~keep_same)
                if bool(replace.any()) and int((~same_mask).sum()) > 0:
                    donors = torch.nonzero(~same_mask, as_tuple=False).squeeze(-1)
                    pick = donors[
                        torch.randint(
                            donors.numel(), (int(replace.sum()),), generator=generator, device=device
                        )
                    ]
                    episode = _replace_rows(episode, replace, pick)
                    indices = indices.clone()
                    query_index = query_index.clone()
                    indices[replace] = indices[pick]
                    query_index[replace] = query_index[pick]

        if arm == "passive":
            # Natural-prior stream, anchor-only pathway, no relation labels.
            prediction = forward_episode(
                cfg, model, episode, indices, query_index, mask_auxiliary=True, want_collision=False
            )
            assert isinstance(prediction, torch.Tensor)
            loss = (prediction - episode.target).square().mean()
            collision_loss_value = float("nan")
        else:
            if pooled_same_only:
                keep = episode.same > 0
                if int(keep.sum()) < 2:
                    skipped += 1
                    continue
                pooled_episode = subset(episode, keep)
                pooled_indices = indices[keep]
                pooled_query = query_index[keep]
            else:
                pooled_episode = episode
                pooled_indices = indices
                pooled_query = query_index
            prediction = forward_episode(
                cfg,
                model,
                pooled_episode,
                pooled_indices,
                pooled_query,
                mask_auxiliary=False,
                want_collision=False,
            )
            assert isinstance(prediction, torch.Tensor)
            prediction_loss = (prediction - pooled_episode.target).square().mean()

            collision_outputs = forward_episode(
                cfg, model, episode, indices, query_index, mask_auxiliary=True, want_collision=True
            )
            assert isinstance(collision_outputs, tuple)
            collision_logit = collision_outputs[-1]
            collision_loss = nn.functional.binary_cross_entropy_with_logits(
                collision_logit, episode.same
            )
            loss = prediction_loss + cfg.lambda_collision * collision_loss
            collision_loss_value = float(collision_loss.detach())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if (step + 1) % 1000 == 0 or step == 0:
            history.append(
                {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "collision_loss": collision_loss_value,
                    "lr": lr,
                    "elapsed_s": round(time.time() - started, 2),
                }
            )
    return model, {
        "steps": cfg.steps,
        "skipped_steps": skipped,
        "wallclock_s": round(time.time() - started, 2),
        "history": history,
    }


@torch.no_grad()
def _natural_prior_mse(
    cfg: BenchmarkConfig,
    model: SequenceICLTransformer,
    *,
    generator: torch.Generator,
    libraries: int,
    examples_per_library: int,
    shift: float,
    offset: float,
) -> float:
    """Natural-prior MSE of the deployed gate for a given logit offset."""

    device = torch.device(cfg.device)
    icl_cfg = icl_config(cfg)
    total = 0.0
    count = 0
    for _ in range(libraries):
        library = sample_library(
            cfg.m, icl_cfg, generator=generator, device=device, dtype=torch.float32
        )
        episode, indices, query_index = sample_episode(
            icl_cfg, cfg, cfg.m, examples_per_library, generator=generator, device=device, library=library
        )
        anchor = forward_episode(
            cfg, model, episode, indices, query_index, mask_auxiliary=True, want_collision=False
        )
        assert isinstance(anchor, torch.Tensor)
        outputs = forward_episode(
            cfg, model, episode, indices, query_index, mask_auxiliary=False, want_collision=True
        )
        assert isinstance(outputs, tuple)
        pooled, logit = outputs
        if cfg.readout == "gate_only":
            deployed = pooled
        else:
            gate = torch.sigmoid(logit + shift + offset)
            deployed = anchor + gate * (pooled - anchor)
        total += float((deployed - episode.target).square().sum())
        count += episode.target.numel()
    return total / count


@torch.no_grad()
def evaluate(
    cfg: BenchmarkConfig,
    arm: str,
    model: SequenceICLTransformer,
    *,
    generator: torch.Generator,
    libraries: int,
    examples_per_library: int,
    calibrate: bool = False,
) -> dict[str, float]:
    device = torch.device(cfg.device)
    icl_cfg = icl_config(cfg)
    model.eval()

    shift = prior_shift(cfg.m)
    offset = 0.0
    calibration: dict[str, float] | None = None
    if arm == "offset_calibrated" and calibrate:
        # Deployment-time scalar calibration: choose the logit offset that
        # minimises *unlabeled* natural-prior prediction MSE on a holdout set
        # drawn from a disjoint generator.  The offset is tuned after training
        # and before the reported evaluation, so no evaluation episode is used
        # to select it.
        calibration_generator = torch.Generator(device=device).manual_seed(cfg.seed + 4_242_424)
        grid = [(-0.5 + 0.05 * i) * shift for i in range(41)]
        best_value, best_offset = math.inf, 0.0
        for candidate in grid:
            loss = _natural_prior_mse(
                cfg,
                model,
                generator=calibration_generator,
                libraries=2,
                examples_per_library=512,
                shift=shift,
                offset=candidate,
            )
            if loss < best_value:
                best_value, best_offset = loss, candidate
        offset = best_offset
        calibration = {
            "selected_offset": offset,
            "selected_mse": best_value,
            "shift": shift,
            "grid_points": len(grid),
        }
    total = 0
    accum = {
        "exact_single_mse": 0.0,
        "model_anchor_mse": 0.0,
        "model_pooled_mse": 0.0,
        "deployed_mse": 0.0,
        "bayes_mse": 0.0,
        "bayes_action_gain": 0.0,
        "same_count": 0.0,
        "model_expert_gate_regret": 0.0,
        "exact_gate_regret": 0.0,
        "bayes_gate_regret_upper": 0.0,
        "gate_sq_error": 0.0,
    }
    natural_logits: list[torch.Tensor] = []
    balanced_logits: list[torch.Tensor] = []
    collision_labels: list[torch.Tensor] = []
    balanced_labels: list[torch.Tensor] = []
    shuffled_labels: list[torch.Tensor] = []
    gate_errors: list[torch.Tensor] = []
    model_residuals: list[torch.Tensor] = []
    bayes_residuals: list[torch.Tensor] = []
    single_residuals: list[torch.Tensor] = []

    for library_index in range(libraries):
        library = sample_library(
            cfg.m, icl_cfg, generator=generator, device=device, dtype=torch.float32
        )
        chunk = getattr(cfg, "eval_chunk", 2048)
        for start in range(0, examples_per_library, chunk):
            size = min(chunk, examples_per_library - start)
            episode, indices, query_index = sample_episode(
                icl_cfg,
                cfg,
                cfg.m,
                size,
                generator=generator,
                device=device,
                library=library,
            )
            target = episode.target
            anchor_outputs = forward_episode(
                cfg, model, episode, indices, query_index, mask_auxiliary=True, want_collision=False
            )
            assert isinstance(anchor_outputs, torch.Tensor)
            anchor_prediction = anchor_outputs

            pooled_outputs = forward_episode(
                cfg, model, episode, indices, query_index, mask_auxiliary=False, want_collision=True
            )
            assert isinstance(pooled_outputs, tuple)
            pooled_prediction, natural_logit = pooled_outputs

            # Relation head quality on a balanced held-out batch from the same
            # library, which is where the supervision channels actually differ.
            balanced, balanced_indices, balanced_query = sample_episode(
                icl_cfg,
                cfg,
                cfg.m,
                size,
                generator=generator,
                device=device,
                collision_rate=0.5,
                library=library,
            )
            balanced_outputs = forward_episode(
                cfg,
                model,
                balanced,
                balanced_indices,
                balanced_query,
                mask_auxiliary=True,
                want_collision=True,
            )
            assert isinstance(balanced_outputs, tuple)
            balanced_logit = balanced_outputs[-1]

            if cfg.readout == "gate_only":
                # The readout already maps the learned score to the mixing
                # weight, so no external prior shift is applied; the arm
                # difference is entirely in the supervision channel.
                deployed = pooled_prediction
                gate = torch.sigmoid(natural_logit + shift)
                correction_applied = 0.0
            else:
                if arm in BALANCED_ARMS:
                    gate = torch.sigmoid(natural_logit + shift + offset)
                    correction_applied = shift + offset
                else:
                    gate = torch.sigmoid(natural_logit + offset)
                    correction_applied = offset
                deployed = anchor_prediction + gate * (pooled_prediction - anchor_prediction)
            del correction_applied

            accum["exact_single_mse"] += float((episode.mu1 - target).square().sum())
            accum["model_anchor_mse"] += float((anchor_prediction - target).square().sum())
            accum["model_pooled_mse"] += float((pooled_prediction - target).square().sum())
            accum["deployed_mse"] += float((deployed - target).square().sum())
            accum["bayes_mse"] += float((episode.bayes - target).square().sum())
            accum["bayes_action_gain"] += float(((episode.p_m * episode.delta) ** 2).sum())
            accum["same_count"] += float(episode.same.sum())
            accum["model_expert_gate_regret"] += float(
                ((gate - episode.p_m) * (pooled_prediction - anchor_prediction))
                .square()
                .sum()
            )
            accum["exact_gate_regret"] += float(
                ((gate - episode.p_m) * episode.delta).square().sum()
            )
            accum["bayes_gate_regret_upper"] += float((episode.delta**2).sum())
            accum["gate_sq_error"] += float((gate - episode.p_m).square().sum())

            natural_logits.append(natural_logit.detach().float())
            balanced_logits.append(balanced_logit.detach().float())
            collision_labels.append(episode.same)
            balanced_labels.append(balanced.same)
            shuffled_labels.append(
                episode.same[torch.randperm(episode.same.numel(), device=device)]
            )
            gate_errors.append((gate - episode.p_m).detach().float())
            # Paired decompositions: the same episode is scored by the model
            # gate, by the exact Bayes gate and by the single expert, so the
            # paired differences below cancel most of the episode-level
            # variance.
            model_residuals.append((deployed - target).detach().float())
            bayes_residuals.append((episode.bayes - target).detach().float())
            single_residuals.append((episode.mu1 - target).detach().float())
            total += target.numel()

    natural_logit = torch.cat(natural_logits)
    balanced_logit = torch.cat(balanced_logits)
    labels = torch.cat(collision_labels)
    balanced_lab = torch.cat(balanced_labels)
    shuffled = torch.cat(shuffled_labels)
    gate_error = torch.cat(gate_errors)
    paired_model = torch.cat(model_residuals)
    paired_bayes = torch.cat(bayes_residuals)
    paired_single = torch.cat(single_residuals)

    noise = icl_cfg.sigma**2
    result = {name: value / total for name, value in accum.items()}
    result["natural_collision_rate"] = result.pop("same_count")
    result["noise_floor"] = noise
    result["exact_single_excess_mse"] = result["exact_single_mse"] - noise
    result["model_anchor_excess_mse"] = result["model_anchor_mse"] - noise
    result["model_pooled_excess_mse"] = result["model_pooled_mse"] - noise
    result["deployed_excess_mse"] = result["deployed_mse"] - noise
    result["bayes_excess_mse"] = result["bayes_mse"] - noise
    result["bayes_gap"] = result["exact_single_mse"] - result["bayes_mse"]
    result["deployed_gap_closed"] = (
        (result["exact_single_mse"] - result["deployed_mse"]) / result["bayes_gap"]
        if result["bayes_gap"] > 0
        else float("nan")
    )
    result["deployed_minus_single_mse"] = result["deployed_mse"] - result["exact_single_mse"]
    result["deployed_minus_anchor_mse"] = result["deployed_mse"] - result["model_anchor_mse"]
    result["deployed_minus_bayes_mse"] = result["deployed_mse"] - result["bayes_mse"]
    result["auc_balanced"] = roc_auc(balanced_logit, balanced_lab)
    # Natural-prior AUC uses the deployment-shifted posterior, which is what a
    # deployable rule actually thresholds.
    result["auc_natural_shifted"] = roc_auc(natural_logit + shift, labels)
    result["auc_natural_raw"] = roc_auc(natural_logit, labels)
    result["auc_natural_shuffled_control"] = roc_auc(natural_logit + shift, shuffled)
    result["gate_rms_error"] = float(gate_error.square().mean().sqrt())
    # Paired, variance-reduced contrasts.  Each contrast is computed on the
    # same episodes, so shared episode-level variance cancels.
    paired = {
        "paired_deployed_minus_single_mse": paired_model - paired_single,
        "paired_deployed_minus_bayes_mse": paired_model - paired_bayes,
        "paired_bayes_minus_single_mse": paired_bayes - paired_single,
    }
    n = paired_model.numel()
    for name, values in paired.items():
        mean = float(values.mean())
        # Library-blocked standard error: episodes within a library share a
        # task pool, so they are not independent draws.
        blocks = values.reshape(libraries, -1)
        block_means = blocks.mean(dim=1).double()
        se = float(block_means.std(unbiased=True) / math.sqrt(libraries))
        result[name] = mean
        result[f"{name}_se"] = se
        result[f"{name}_ci95"] = [mean - 1.96 * se, mean + 1.96 * se]
    result["paired_examples"] = n
    result["examples"] = total
    result["offset_calibration"] = calibration
    # Attainable gain in units of the single-expert excess risk: this is the
    # relative size of the whole transfer opportunity on this benchmark.
    result["relative_transfer_opportunity"] = (
        result["bayes_gap"] / result["exact_single_excess_mse"]
        if result["exact_single_excess_mse"] > 0
        else float("nan")
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d", type=int, default=8)
    parser.add_argument("--k1", type=int, default=12)
    parser.add_argument("--k2", type=int, default=12)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-examples", type=int, default=4_096)
    parser.add_argument("--eval-libraries", type=int, default=16)
    parser.add_argument("--readout", choices=("full", "gate_only"), default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True)

    cfg = BenchmarkConfig(
        m=args.m,
        seed=args.seed,
        d_model=args.d_model,
        n_layers=args.n_layers,
        steps=400 if args.smoke else args.steps,
        batch_size=64 if args.smoke else args.batch_size,
        eval_examples=256 if args.smoke else args.eval_examples,
        eval_libraries=2 if args.smoke else args.eval_libraries,
        readout=args.readout,
        d=args.d,
        k1=args.k1,
        k2=args.k2,
        device=args.device,
        warmup_steps=50 if args.smoke else 500,
    )
    (args.out / "config.json").write_text(json.dumps(cfg.as_dict(), indent=2))

    generator = torch.Generator(device=torch.device(cfg.device)).manual_seed(cfg.seed + 10_000)
    model, train_info = train_arm(cfg, args.arm, seed=cfg.seed, generator=generator)

    # Evaluation uses a disjoint generator, so evaluation libraries never
    # overlap the training stream.
    eval_generator = torch.Generator(device=torch.device(cfg.device)).manual_seed(
        cfg.seed + 999_983
    )
    metrics = evaluate(
        cfg,
        args.arm,
        model,
        generator=eval_generator,
        libraries=cfg.eval_libraries,
        examples_per_library=cfg.eval_examples,
        calibrate=True,
    )
    payload = {
        "arm": args.arm,
        "config": cfg.as_dict(),
        "train": train_info,
        "metrics": metrics,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "git_head": subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip(),
        },
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    (args.out / "metrics.json").write_text(json.dumps(payload, indent=2))
    torch.save(model.state_dict(), args.out / "model.pt")
    print(
        json.dumps(
            {
                "arm": args.arm,
                "m": args.m,
                "seed": args.seed,
                "gap_closed": metrics["deployed_gap_closed"],
                "auc_balanced": metrics["auc_balanced"],
                "auc_natural_shifted": metrics["auc_natural_shifted"],
                "deployed_minus_single_mse": metrics["deployed_minus_single_mse"],
                "bayes_gap": metrics["bayes_gap"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
