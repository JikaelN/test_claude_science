"""Confidence-aware aggregation of normalized exchange evidence claims.

The legacy exchange prior is an intentionally simple additive score.  This
module provides a second, non-additive model that keeps three concepts
separate:

* probability: how plausible an opening is given the observed claims;
* evidence confidence: how much of that assessment is directly supported;
* selection prior: the conservative value consumed by structural opening.

Missing provider records do not become negative evidence.  Explicit
contradictions do, and essential source criteria cannot compensate for one
another through an unrestricted weighted sum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math

import pandas as pd

from .evidence_claims import EVIDENCE_AXES, validate_evidence_claims


EVIDENCE_V2_VERSION = "evidence_v2.0"
_KEY_COLUMNS = ("model_metabolite_id", "exchange_reaction_id")
_OBSERVED_STATUSES = frozenset({"observed_positive", "observed_negative"})


@dataclass(frozen=True)
class EvidenceV2Config:
    """Parameters for the evidence-v2 probability and confidence model."""

    source_axis_priors: Mapping[str, float] = field(
        default_factory=lambda: {
            "identity": 0.50,
            "extracellular_availability": 0.12,
            "cell_entry": 0.18,
            "source_role": 0.30,
            "model_representation": 0.90,
            "safety": 0.97,
        }
    )
    sink_axis_priors: Mapping[str, float] = field(
        default_factory=lambda: {
            "identity": 0.50,
            "extracellular_availability": 0.30,
            "cell_entry": 0.35,
            "source_role": 0.50,
            "model_representation": 0.90,
            "safety": 0.97,
        }
    )
    axis_log_odds_gains: Mapping[str, float] = field(
        default_factory=lambda: {
            "identity": 3.0,
            "extracellular_availability": 4.0,
            "cell_entry": 3.2,
            "source_role": 6.0,
            "model_representation": 5.0,
            "safety": 8.0,
        }
    )
    source_probability_exponents: Mapping[str, float] = field(
        default_factory=lambda: {
            "extracellular_availability": 0.40,
            "cell_entry": 0.80,
            "source_role": 0.80,
            "model_representation": 1.00,
            "safety": 1.50,
        }
    )
    sink_probability_exponents: Mapping[str, float] = field(
        default_factory=lambda: {
            "extracellular_availability": 0.10,
            "cell_entry": 0.65,
            "model_representation": 1.00,
        }
    )
    source_confidence_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "identity": 0.10,
            "extracellular_availability": 0.30,
            "cell_entry": 0.30,
            "source_role": 0.15,
            "model_representation": 0.10,
            "safety": 0.05,
        }
    )
    sink_confidence_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "identity": 0.10,
            "extracellular_availability": 0.15,
            "cell_entry": 0.55,
            "model_representation": 0.20,
        }
    )
    unknown_source_selection_prior: float = 0.005
    unknown_sink_selection_prior: float = 0.05
    probability_floor: float = 1e-6

    def __post_init__(self) -> None:
        for name, mapping in (
            ("source_axis_priors", self.source_axis_priors),
            ("sink_axis_priors", self.sink_axis_priors),
        ):
            missing = EVIDENCE_AXES - set(mapping)
            if missing:
                raise ValueError(f"{name} is missing axes: {sorted(missing)}")
            invalid = {
                axis: value
                for axis, value in mapping.items()
                if axis not in EVIDENCE_AXES or not 0.0 < float(value) < 1.0
            }
            if invalid:
                raise ValueError(f"Invalid {name}: {invalid}")
        _validate_axis_weights(
            "axis_log_odds_gains",
            self.axis_log_odds_gains,
            require_all=True,
        )
        for name, mapping in (
            ("source_probability_exponents", self.source_probability_exponents),
            ("sink_probability_exponents", self.sink_probability_exponents),
            ("source_confidence_weights", self.source_confidence_weights),
            ("sink_confidence_weights", self.sink_confidence_weights),
        ):
            _validate_axis_weights(name, mapping)
        for value_name in (
            "unknown_source_selection_prior",
            "unknown_sink_selection_prior",
            "probability_floor",
        ):
            value = float(getattr(self, value_name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{value_name} must be between 0 and 1.")


def _validate_axis_weights(
    name: str,
    values: Mapping[str, float],
    *,
    require_all: bool = False,
) -> None:
    missing = EVIDENCE_AXES - set(values) if require_all else set()
    invalid = {
        axis: value
        for axis, value in values.items()
        if axis not in EVIDENCE_AXES
        or not math.isfinite(float(value))
        or float(value) < 0.0
    }
    if missing:
        raise ValueError(f"{name} is missing axes: {sorted(missing)}")
    if invalid:
        raise ValueError(f"Invalid {name}: {invalid}")


@dataclass(frozen=True)
class AxisEvidence:
    """Aggregated evidence for one direction and biological axis."""

    probability: float
    confidence: float
    status: str
    positive_count: int
    negative_count: int
    unknown_count: int
    positive_effect: float
    negative_effect: float
    providers: tuple[str, ...]


def score_exchange_evidence_claims(
    static_evidence: pd.DataFrame,
    claims: pd.DataFrame,
    *,
    config: EvidenceV2Config | None = None,
) -> pd.DataFrame:
    """Aggregate normalized claims into source and sink evidence-v2 priors."""

    config = config or EvidenceV2Config()
    validated = validate_evidence_claims(claims)
    missing_keys = set(_KEY_COLUMNS) - set(static_evidence.columns)
    if missing_keys:
        raise ValueError(
            "Static evidence is missing score keys: " + ", ".join(sorted(missing_keys))
        )
    duplicate_keys = static_evidence.duplicated(list(_KEY_COLUMNS), keep=False)
    if duplicate_keys.any():
        duplicates = (
            static_evidence.loc[duplicate_keys, list(_KEY_COLUMNS)]
            .astype(str)
            .drop_duplicates()
            .head(5)
            .to_dict(orient="records")
        )
        raise ValueError(f"Static evidence keys must be unique; duplicates={duplicates}")

    grouped_claims: dict[
        tuple[tuple[str, str], str, str],
        list[Mapping[str, object]],
    ] = {}
    for claim in validated.to_dict(orient="records"):
        key = _normalize_key(tuple(claim.get(column) for column in _KEY_COLUMNS))
        raw_direction = str(claim.get("direction"))
        directions = ("source", "sink") if raw_direction == "both" else (raw_direction,)
        axis = str(claim.get("evidence_axis"))
        for direction in directions:
            grouped_claims.setdefault((key, direction, axis), []).append(claim)

    result_rows: list[dict[str, object]] = []
    for static_row in static_evidence.to_dict(orient="records"):
        key = _normalize_key(tuple(static_row.get(column) for column in _KEY_COLUMNS))
        diagnostics: dict[str, object] = dict(static_row)
        diagnostics["evidence_score_version"] = EVIDENCE_V2_VERSION
        for direction in ("source", "sink"):
            priors = (
                config.source_axis_priors
                if direction == "source"
                else config.sink_axis_priors
            )
            axis_results: dict[str, AxisEvidence] = {}
            for axis in sorted(EVIDENCE_AXES):
                axis_result = _aggregate_axis(
                    grouped_claims.get((key, direction, axis), ()),
                    prior=float(priors[axis]),
                    gain=float(config.axis_log_odds_gains[axis]),
                    probability_floor=config.probability_floor,
                )
                axis_results[axis] = axis_result
                _add_axis_diagnostics(
                    diagnostics,
                    direction=direction,
                    axis=axis,
                    result=axis_result,
                )

            exponents = (
                config.source_probability_exponents
                if direction == "source"
                else config.sink_probability_exponents
            )
            confidence_weights = (
                config.source_confidence_weights
                if direction == "source"
                else config.sink_confidence_weights
            )
            probability = _gated_probability(
                axis_results,
                exponents=exponents,
                floor=config.probability_floor,
            )
            confidence = _weighted_confidence(
                axis_results,
                weights=confidence_weights,
            )
            unknown_prior = (
                config.unknown_source_selection_prior
                if direction == "source"
                else config.unknown_sink_selection_prior
            )
            selection_prior = _clip01(
                confidence * probability + (1.0 - confidence) * unknown_prior
            )
            positive_count = sum(
                result.positive_count for result in axis_results.values()
            )
            negative_count = sum(
                result.negative_count for result in axis_results.values()
            )
            unknown_count = sum(
                result.unknown_count for result in axis_results.values()
            )
            diagnostics.update(
                {
                    f"{direction}_probability": probability,
                    f"{direction}_evidence_confidence": confidence,
                    f"{direction}_selection_prior": selection_prior,
                    f"{direction}_positive_claim_count": positive_count,
                    f"{direction}_negative_claim_count": negative_count,
                    f"{direction}_unknown_claim_count": unknown_count,
                    f"{direction}_evidence_summary": _direction_summary(
                        axis_results,
                        probability=probability,
                        confidence=confidence,
                        selection_prior=selection_prior,
                    ),
                }
            )
        result_rows.append(diagnostics)
    return pd.DataFrame(result_rows)


def _aggregate_axis(
    claims: Sequence[Mapping[str, object]],
    *,
    prior: float,
    gain: float,
    probability_floor: float,
) -> AxisEvidence:
    positive_effects: list[float] = []
    negative_effects: list[float] = []
    observed_confidences: list[float] = []
    positive_count = 0
    negative_count = 0
    unknown_count = 0
    providers: set[str] = set()
    for claim in claims:
        if claim.get("status") not in _OBSERVED_STATUSES:
            unknown_count += 1
            continue
        confidence = _clip01(_finite_float(claim.get("confidence"), 0.0))
        strength = _clip01(_finite_float(claim.get("strength"), 0.0))
        effect = confidence * strength
        observed_confidences.append(confidence)
        provider = str(claim.get("provider") or "")
        if provider:
            providers.add(provider)
        if claim.get("polarity") == "supports":
            positive_effects.append(effect)
            positive_count += 1
        elif claim.get("polarity") == "contradicts":
            negative_effects.append(effect)
            negative_count += 1

    positive_effect = _independent_union(positive_effects)
    negative_effect = _independent_union(negative_effects)
    posterior_log_odds = _logit(prior) + gain * (
        positive_effect - negative_effect
    )
    probability = _clip_probability(
        _sigmoid(posterior_log_odds),
        floor=probability_floor,
    )
    confidence = _independent_union(observed_confidences)
    if positive_effect > 0.0 and negative_effect > 0.0:
        status = "mixed"
    elif positive_effect > 0.0:
        status = "supported"
    elif negative_effect > 0.0:
        status = "contradicted"
    else:
        status = "unknown"
    return AxisEvidence(
        probability=probability,
        confidence=confidence,
        status=status,
        positive_count=positive_count,
        negative_count=negative_count,
        unknown_count=unknown_count,
        positive_effect=positive_effect,
        negative_effect=negative_effect,
        providers=tuple(sorted(providers)),
    )


def _add_axis_diagnostics(
    row: dict[str, object],
    *,
    direction: str,
    axis: str,
    result: AxisEvidence,
) -> None:
    prefix = f"{direction}_{axis}"
    row[f"{prefix}_probability"] = result.probability
    row[f"{prefix}_confidence"] = result.confidence
    row[f"{prefix}_status"] = result.status
    row[f"{prefix}_positive_claim_count"] = result.positive_count
    row[f"{prefix}_negative_claim_count"] = result.negative_count
    row[f"{prefix}_unknown_claim_count"] = result.unknown_count
    row[f"{prefix}_positive_effect"] = result.positive_effect
    row[f"{prefix}_negative_effect"] = result.negative_effect
    row[f"{prefix}_providers"] = "|".join(result.providers)


def _gated_probability(
    axis_results: Mapping[str, AxisEvidence],
    *,
    exponents: Mapping[str, float],
    floor: float,
) -> float:
    log_probability = 0.0
    for axis, exponent in exponents.items():
        probability = _clip_probability(
            axis_results[axis].probability,
            floor=floor,
        )
        log_probability += float(exponent) * math.log(probability)
    return _clip01(math.exp(log_probability))


def _weighted_confidence(
    axis_results: Mapping[str, AxisEvidence],
    *,
    weights: Mapping[str, float],
) -> float:
    total_weight = sum(max(0.0, float(weight)) for weight in weights.values())
    if total_weight <= 0.0:
        return 0.0
    return _clip01(
        sum(
            max(0.0, float(weight)) * axis_results[axis].confidence
            for axis, weight in weights.items()
        )
        / total_weight
    )


def _direction_summary(
    axis_results: Mapping[str, AxisEvidence],
    *,
    probability: float,
    confidence: float,
    selection_prior: float,
) -> str:
    axes = ", ".join(
        f"{axis}={result.status}:{result.probability:.3g}"
        for axis, result in sorted(axis_results.items())
    )
    return (
        f"probability={probability:.3g}; confidence={confidence:.3g}; "
        f"selection_prior={selection_prior:.3g}; {axes}"
    )


def _independent_union(values: list[float]) -> float:
    complement = 1.0
    for value in values:
        complement *= 1.0 - _clip01(value)
    return _clip01(1.0 - complement)


def _normalize_key(value: object) -> tuple[str, str]:
    if isinstance(value, tuple):
        values = value
    else:
        values = (value,)
    normalized = tuple("" if pd.isna(item) else str(item) for item in values)
    if len(normalized) != len(_KEY_COLUMNS):
        raise ValueError(f"Expected {len(_KEY_COLUMNS)} evidence key values.")
    return normalized  # type: ignore[return-value]


def _finite_float(value: object, default: float) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return float(default)
    return converted if math.isfinite(converted) else float(default)


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _clip_probability(value: float, *, floor: float) -> float:
    bounded_floor = min(0.499999, max(1e-12, float(floor)))
    return min(1.0 - bounded_floor, max(bounded_floor, float(value)))


def _logit(probability: float) -> float:
    bounded = _clip_probability(probability, floor=1e-12)
    return math.log(bounded / (1.0 - bounded))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)
