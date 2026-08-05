"""Normalized evidence claims for context-aware exchange ranking.

The exchange evidence registry contains convenient wide columns for the
dashboard.  This module provides the complementary long-form representation
needed for principled aggregation: an absent database record remains unknown,
while explicit supporting and contradictory observations retain their source
and confidence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Protocol

import pandas as pd

from .paths import CACHE_ROOT, DATA_ROOT


EVIDENCE_AXES = frozenset(
    {
        "identity",
        "extracellular_availability",
        "cell_entry",
        "source_role",
        "model_representation",
        "safety",
    }
)
EVIDENCE_DIRECTIONS = frozenset({"source", "sink", "both"})
EVIDENCE_POLARITIES = frozenset(
    {"supports", "contradicts", "unknown", "not_applicable"}
)
EVIDENCE_STATUSES = frozenset(
    {
        "observed_positive",
        "observed_negative",
        "not_found",
        "unmapped",
        "not_queried",
        "query_failed",
        "not_applicable",
    }
)
EVIDENCE_CLAIM_COLUMNS = (
    "model_metabolite_id",
    "exchange_reaction_id",
    "context_organ",
    "context_state",
    "direction",
    "evidence_axis",
    "claim_type",
    "status",
    "polarity",
    "strength",
    "confidence",
    "provider",
    "provider_version",
    "source_identifier",
    "citation",
    "raw_value",
    "reason",
)
TRANSPORT_SPECIFICITY_COLUMNS = (
    "transport_gene_count",
    "transport_substrate_count",
    "transport_chemical_class_count",
    "transport_specificity_score",
    "transport_specificity_status",
)
TRANSPORT_SEMANTIC_COLUMNS = (
    "gem_transport_route_exists",
    "source_gem_transport_route_exists",
    "sink_gem_transport_route_exists",
    "gene_supported_transport",
    "source_gene_supported_transport",
    "sink_gene_supported_transport",
    "passive_transport_plausible",
    "source_passive_transport_plausible",
    "sink_passive_transport_plausible",
    "passive_transport_evidence",
    "source_transport_evidence_class",
    "sink_transport_evidence_class",
)
DEFAULT_HPA_TISSUE_PATH = (
    CACHE_ROOT / "annotation_registry/raw/hpa/rna_tissue_consensus.tsv"
)
LEGACY_HPA_TISSUE_PATH = CACHE_ROOT / "hpa/rna_tissue_consensus.tsv"
DEFAULT_UNIPROT_TRANSPORT_PATH = (
    CACHE_ROOT / "annotation_registry/raw/uniprot/uniprot_human.tsv"
)
DEFAULT_HUMAN_GENE_TABLE_PATH = DATA_ROOT / "genes.tsv"
DEFAULT_GENE_MAPPING_PATHS = (
    CACHE_ROOT / "human-gem_gene_id_mapping.csv",
    CACHE_ROOT / "hmrcore_gene_id_mapping.csv",
)


@dataclass(frozen=True)
class EvidenceContext:
    """Minimal context shared by deterministic and future agent providers."""

    organ: str = "blood"
    state: str = "healthy"

    def __post_init__(self) -> None:
        state = str(self.state).strip().lower()
        if state not in {"healthy", "sick", "cancerous"}:
            raise ValueError("state must be one of: healthy, sick, cancerous.")
        object.__setattr__(self, "organ", str(self.organ).strip().lower() or "blood")
        object.__setattr__(self, "state", state)


class ExchangeEvidenceClaimProvider(Protocol):
    """Provider interface returning normalized exchange evidence claims."""

    name: str
    version: str

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        """Return a dataframe with :data:`EVIDENCE_CLAIM_COLUMNS`."""


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.casefold() == "nan" else text


def _is_digestive_context(organ: object) -> bool:
    text = _text(organ).casefold()
    return any(
        token in text
        for token in (
            "digest",
            "duoden",
            "gut",
            "ileum",
            "intestin",
            "jejun",
            "stomach",
        )
    )


def _is_hepatobiliary_context(organ: object) -> bool:
    text = _text(organ).casefold()
    return _is_digestive_context(text) or any(
        token in text
        for token in (
            "bile",
            "biliary",
            "gallbladder",
            "hepatic",
            "liver",
        )
    )


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().casefold() in {"1", "true", "yes", "y"}


def _as_float(value: object, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _split_values(value: object) -> tuple[str, ...]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ()
    if isinstance(value, (list, tuple, set, frozenset)):
        values = value
    else:
        values = re.split(r"[|;,]", str(value))
    return tuple(
        text
        for item in values
        if (text := _text(item))
    )


def _metabolite_identity_key(row: Mapping[str, object]) -> str:
    for column in ("hmdb_id", "chebi_id", "inchikey"):
        value = _text(row.get(column))
        if value:
            return f"{column}:{value}"
    metabolite_id = _text(
        row.get("model_metabolite_id") or row.get("metabolite_id")
    )
    if re.fullmatch(r"MAM\d+[a-z]", metabolite_id):
        metabolite_id = metabolite_id[:-1]
    elif "_" in metabolite_id:
        head, suffix = metabolite_id.rsplit("_", 1)
        if re.fullmatch(r"[a-z]{1,2}", suffix):
            metabolite_id = head
    return f"model:{metabolite_id}"


def _chemical_class_key(row: Mapping[str, object]) -> str:
    return next(
        (
            value
            for column in (
                "taxonomy_class",
                "taxonomy_super_class",
                "metabolite_type",
            )
            if (value := _text(row.get(column)))
        ),
        "unknown",
    )


def add_transport_specificity_columns(
    static_evidence: pd.DataFrame,
) -> pd.DataFrame:
    """Annotate how broadly each candidate's transport genes are reused.

    The calculation uses only exchange candidates in the supplied registry.
    For a candidate supported by several genes, the most specific compatible
    gene is retained because one selective isoform is sufficient evidence that
    transport need not be attributed solely to a promiscuous family member.
    """

    result = static_evidence.copy()
    gene_to_metabolites: dict[str, set[str]] = {}
    gene_to_classes: dict[str, set[str]] = {}
    for row in result.to_dict(orient="records"):
        identity = _metabolite_identity_key(row)
        chemical_class = _chemical_class_key(row)
        for gene_id in _split_values(row.get("transport_gene_ids")):
            gene_to_metabolites.setdefault(gene_id, set()).add(identity)
            gene_to_classes.setdefault(gene_id, set()).add(chemical_class)

    annotations: list[dict[str, object]] = []
    for row in result.to_dict(orient="records"):
        genes = _split_values(row.get("transport_gene_ids"))
        gene_supported = bool(
            genes and _as_bool(row.get("gene_associated_transport"))
        )
        has_transport = _as_bool(row.get("has_transport"))
        source_route = _as_bool(row.get("source_transport_supported"))
        sink_route = _as_bool(row.get("sink_transport_supported"))
        passive_transport, passive_evidence = _passive_transport_annotation(row)
        semantic_columns = {
            "gem_transport_route_exists": has_transport,
            "source_gem_transport_route_exists": source_route,
            "sink_gem_transport_route_exists": sink_route,
            "gene_supported_transport": gene_supported,
            "source_gene_supported_transport": bool(source_route and gene_supported),
            "sink_gene_supported_transport": bool(sink_route and gene_supported),
            "passive_transport_plausible": passive_transport,
            "source_passive_transport_plausible": bool(
                source_route and passive_transport
            ),
            "sink_passive_transport_plausible": bool(
                sink_route and passive_transport
            ),
            "passive_transport_evidence": passive_evidence,
            "source_transport_evidence_class": _transport_evidence_class(
                route_supported=source_route,
                any_route=has_transport,
                gene_supported=gene_supported,
                passive_transport=passive_transport,
            ),
            "sink_transport_evidence_class": _transport_evidence_class(
                route_supported=sink_route,
                any_route=has_transport,
                gene_supported=gene_supported,
                passive_transport=passive_transport,
            ),
        }
        if not genes:
            annotations.append(
                {
                    "transport_gene_count": 0,
                    "transport_substrate_count": math.nan,
                    "transport_chemical_class_count": math.nan,
                    "transport_specificity_score": math.nan,
                    "transport_specificity_status": "no_gene_transport",
                    **semantic_columns,
                }
            )
            continue
        substrate_counts = [
            len(gene_to_metabolites.get(gene_id, ())) for gene_id in genes
        ]
        class_counts = [len(gene_to_classes.get(gene_id, ())) for gene_id in genes]
        substrate_count = max(1, min(substrate_counts))
        class_count = max(1, min(class_counts))
        specificity = 1.0 / math.sqrt(float(substrate_count))
        if substrate_count <= 3:
            status = "specific"
        elif substrate_count <= 15:
            status = "moderately_broad"
        else:
            status = "broad"
        annotations.append(
            {
                "transport_gene_count": len(set(genes)),
                "transport_substrate_count": substrate_count,
                "transport_chemical_class_count": class_count,
                "transport_specificity_score": specificity,
                "transport_specificity_status": status,
                **semantic_columns,
            }
        )
    annotation_frame = pd.DataFrame(
        annotations,
        index=result.index,
        columns=(*TRANSPORT_SPECIFICITY_COLUMNS, *TRANSPORT_SEMANTIC_COLUMNS),
    )
    for column in (*TRANSPORT_SPECIFICITY_COLUMNS, *TRANSPORT_SEMANTIC_COLUMNS):
        result[column] = annotation_frame[column]
    return result


def _transport_evidence_class(
    *,
    route_supported: bool,
    any_route: bool,
    gene_supported: bool,
    passive_transport: bool = False,
) -> str:
    """Describe model topology separately from transporter evidence."""

    if route_supported and gene_supported:
        return "gene_supported_route"
    if route_supported and passive_transport:
        return "passive_transport_plausible"
    if route_supported:
        return "route_without_gene_evidence"
    if any_route:
        return "direction_incompatible_route"
    return "no_transport_route"


def _passive_transport_annotation(
    row: Mapping[str, object],
) -> tuple[bool, str]:
    """Recognize small gaseous molecules that do not require carrier GPRs."""

    ancestors = {
        value.casefold() for value in _split_values(row.get("chebi_ancestor_labels"))
    }
    molecular_weight = _as_float(row.get("molecular_weight"), math.nan)
    plausible = bool(
        "gas molecular entity" in ancestors
        and (not math.isfinite(molecular_weight) or molecular_weight <= 100.0)
    )
    if not plausible:
        return False, ""
    return (
        True,
        "ChEBI gas molecular entity with molecular weight <= 100 Da; "
        "carrier-independent membrane transport is plausible",
    )


def _context_aliases(organ: str) -> tuple[str, ...]:
    normalized = re.sub(r"\s+", " ", str(organ).strip().casefold())
    if normalized in {"blood", "serum", "plasma", "blood type medium"}:
        return ("blood", "serum", "plasma")
    if normalized in {"csf", "cerebrospinal fluid"}:
        return ("csf", "cerebrospinal fluid")
    return (normalized,)


def _matches_context(value: object, organ: str) -> bool:
    aliases = _context_aliases(organ)
    return any(
        any(alias in item.casefold() for alias in aliases)
        for item in _split_values(value)
    )


def _context_biospecimen_count(value: object, organ: str) -> int:
    """Count records matching the requested context from a JSON count map."""

    if isinstance(value, Mapping):
        counts = value
    else:
        text = _text(value)
        if not text:
            return 0
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            return 0
        if not isinstance(parsed, Mapping):
            return 0
        counts = parsed
    aliases = _context_aliases(organ)
    total = 0
    for biospecimen, raw_count in counts.items():
        if not any(alias in str(biospecimen).casefold() for alias in aliases):
            continue
        total += max(0, int(_as_float(raw_count, 0.0)))
    return total


def _is_blood_context(organ: str) -> bool:
    return bool(set(_context_aliases(organ)).intersection({"blood", "serum", "plasma"}))


def _normalize_gene_id(value: object) -> str:
    text = _text(value).strip("\"'")
    match = re.fullmatch(r"((?:ENS[A-Z]*G)\d+)(?:\.\d+)?", text)
    return match.group(1) if match else text


@lru_cache(maxsize=8)
def _gene_alias_index(
    gene_table_path: str,
    mapping_paths: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    alias_to_ensembl: dict[str, set[str]] = {}

    def add(alias: object, ensembl_ids: Iterable[str]) -> None:
        alias_text = _normalize_gene_id(alias)
        candidates = {
            _normalize_gene_id(ensembl_id)
            for ensembl_id in ensembl_ids
            if re.fullmatch(r"ENS[A-Z]*G\d+", _normalize_gene_id(ensembl_id))
        }
        if not alias_text or not candidates:
            return
        for key in {alias_text, alias_text.upper()}:
            alias_to_ensembl.setdefault(key, set()).update(candidates)

    table_path = Path(gene_table_path)
    if table_path.exists():
        table = pd.read_csv(table_path, sep="\t", dtype=str).fillna("")
        for row in table.to_dict(orient="records"):
            ensembl_ids = _split_values(row.get("genes"))
            for column in table.columns:
                for alias in _split_values(row.get(column)):
                    add(alias, ensembl_ids)

    for raw_path in mapping_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        table = pd.read_csv(path, dtype=str).fillna("")
        if not {"raw_gene_id", "canonical_gene_id"}.issubset(table.columns):
            continue
        for row in table.to_dict(orient="records"):
            add(row.get("raw_gene_id"), (_text(row.get("canonical_gene_id")),))

    return {
        alias: tuple(sorted(candidates))
        for alias, candidates in alias_to_ensembl.items()
    }


def _resolve_ensembl_gene_ids(
    gene_ids: Iterable[str],
    *,
    gene_table_path: Path,
    mapping_paths: Sequence[Path],
) -> tuple[str, ...]:
    index = _gene_alias_index(
        str(gene_table_path),
        tuple(str(path) for path in mapping_paths),
    )
    resolved: set[str] = set()
    for raw_gene_id in gene_ids:
        normalized = _normalize_gene_id(raw_gene_id)
        if re.fullmatch(r"ENS[A-Z]*G\d+", normalized):
            resolved.add(normalized)
            continue
        for key in {normalized, normalized.upper()}:
            candidates = index.get(key, ())
            if len(candidates) == 1:
                resolved.add(candidates[0])
    return tuple(sorted(resolved))


@lru_cache(maxsize=8)
def _gene_uniprot_index(gene_table_path: str) -> dict[str, tuple[str, ...]]:
    path = Path(gene_table_path)
    if not path.exists():
        return {}
    table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    alias_to_uniprot: dict[str, set[str]] = {}
    alias_columns = (
        "genes",
        "geneENSTID",
        "geneENSPID",
        "geneUniProtID",
        "geneSymbols",
        "geneEntrezID",
        "geneAliases",
    )
    for row in table.to_dict(orient="records"):
        accessions = set(_split_values(row.get("geneUniProtID")))
        if not accessions:
            continue
        aliases = {
            alias
            for column in alias_columns
            for alias in _split_values(row.get(column))
            if alias
        }
        for alias in aliases:
            normalized = _normalize_gene_id(alias)
            for key in {normalized, normalized.upper()}:
                alias_to_uniprot.setdefault(key, set()).update(accessions)
    return {
        alias: tuple(sorted(accessions))
        for alias, accessions in alias_to_uniprot.items()
    }


def _resolve_uniprot_ids(
    gene_ids: Iterable[str],
    *,
    gene_table_path: Path,
    mapping_paths: Sequence[Path],
) -> tuple[str, ...]:
    index = _gene_uniprot_index(str(gene_table_path))
    normalized_inputs = tuple(_normalize_gene_id(gene_id) for gene_id in gene_ids)
    ensembl_ids = _resolve_ensembl_gene_ids(
        normalized_inputs,
        gene_table_path=gene_table_path,
        mapping_paths=mapping_paths,
    )
    resolved: set[str] = set()
    for gene_id in (*normalized_inputs, *ensembl_ids):
        if re.fullmatch(
            r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]"
            r"|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]"
            r"|[A-Z0-9]{10})(?:-\d+)?",
            gene_id,
        ):
            resolved.add(gene_id)
        for key in {gene_id, gene_id.upper()}:
            resolved.update(index.get(key, ()))
    return tuple(sorted(resolved))


@lru_cache(maxsize=4)
def _read_hpa_tissue_table(path: str) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", usecols=["Gene", "Tissue", "nTPM"])
    table["Gene"] = table["Gene"].map(_normalize_gene_id)
    table["Tissue"] = table["Tissue"].astype(str).str.strip().str.casefold()
    table["nTPM"] = pd.to_numeric(table["nTPM"], errors="coerce").fillna(0.0)
    return table


@lru_cache(maxsize=4)
def _read_uniprot_transport_table(
    path: str,
    wanted_accessions: tuple[str, ...],
    wanted_ensembl_ids: tuple[str, ...],
) -> pd.DataFrame:
    """Read only UniProt rows relevant to candidate transporter genes."""

    wanted_accession_set = set(wanted_accessions)
    wanted_ensembl_set = set(wanted_ensembl_ids)
    if not wanted_accession_set and not wanted_ensembl_set:
        return pd.DataFrame()
    wanted_columns = {
        "Entry",
        "accession",
        "uniprot_id",
        "Ensembl",
        "Ensembl ID",
        "ensembl_id",
        "Function [CC]",
        "Subcellular location [CC]",
        "Keywords",
        "Protein names",
        "function",
        "subcellular_location",
        "keywords",
    }
    selected_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        usecols=lambda column: column in wanted_columns,
        chunksize=50_000,
    ):
        chunk = chunk.fillna("")
        entry_column = next(
            (
                column
                for column in ("Entry", "accession", "uniprot_id")
                if column in chunk.columns
            ),
            None,
        )
        ensembl_column = next(
            (
                column
                for column in ("Ensembl", "Ensembl ID", "ensembl_id")
                if column in chunk.columns
            ),
            None,
        )
        keep = pd.Series(False, index=chunk.index)
        if entry_column is not None and wanted_accession_set:
            keep |= chunk[entry_column].isin(wanted_accession_set)
        if ensembl_column is not None and wanted_ensembl_set:
            keep |= chunk[ensembl_column].map(
                lambda value: any(
                    _normalize_gene_id(identifier) in wanted_ensembl_set
                    for identifier in _split_values(value)
                )
            )
        if keep.any():
            selected_chunks.append(chunk.loc[keep])
    if not selected_chunks:
        return pd.DataFrame()
    return pd.concat(selected_chunks, ignore_index=True)


def _claim(
    row: Mapping[str, object],
    *,
    context: EvidenceContext,
    direction: str,
    evidence_axis: str,
    claim_type: str,
    status: str,
    polarity: str,
    strength: float | None,
    confidence: float,
    provider: str,
    provider_version: str,
    source_identifier: str = "",
    citation: str = "",
    raw_value: object = "",
    reason: str = "",
) -> dict[str, object]:
    return {
        "model_metabolite_id": _text(
            row.get("model_metabolite_id") or row.get("metabolite_id")
        ),
        "exchange_reaction_id": _text(row.get("exchange_reaction_id")),
        "context_organ": context.organ,
        "context_state": context.state,
        "direction": direction,
        "evidence_axis": evidence_axis,
        "claim_type": claim_type,
        "status": status,
        "polarity": polarity,
        "strength": math.nan if strength is None else float(strength),
        "confidence": float(max(0.0, min(1.0, confidence))),
        "provider": provider,
        "provider_version": provider_version,
        "source_identifier": source_identifier,
        "citation": citation,
        "raw_value": _text(raw_value),
        "reason": reason,
    }


class MappingEvidenceProvider:
    """Translate GEM-to-database identity mappings into explicit claims."""

    name = "mapping_registry"
    version = "1"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            method = _text(row.get("mapping_method"))
            confidence = _as_float(row.get("mapping_confidence"), 0.0)
            source_id = _text(row.get("hmdb_id") or row.get("chebi_id"))
            if method and method != "unmapped" and confidence > 0.0:
                status = "observed_positive"
                polarity = "supports"
                strength: float | None = confidence
                reason = f"identity mapping by {method}"
            else:
                status = "unmapped"
                polarity = "unknown"
                strength = None
                reason = "no unambiguous external metabolite mapping"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="identity",
                    claim_type="external_identifier_mapping",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=1.0,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier=source_id,
                    raw_value=method,
                    reason=reason,
                )
            )
        return claims_frame(claims)


class HMDBAvailabilityEvidenceProvider:
    """Translate exact HMDB biospecimen observations without treating gaps as absence."""

    name = "hmdb"
    version = "5.0"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            hmdb_id = _text(row.get("hmdb_id"))
            if not hmdb_id:
                claims.append(
                    _claim(
                        row,
                        context=context,
                        direction="both",
                        evidence_axis="extracellular_availability",
                        claim_type="context_biospecimen_presence",
                        status="unmapped",
                        polarity="unknown",
                        strength=None,
                        confidence=1.0,
                        provider=self.name,
                        provider_version=self.version,
                        reason="HMDB identity unavailable",
                    )
                )
                continue

            normal = _matches_context(row.get("normal_biospecimens"), context.organ)
            abnormal = _matches_context(row.get("abnormal_biospecimens"), context.organ)
            biospecimen = _matches_context(row.get("biospecimen_locations"), context.organ)
            tissue = _matches_context(row.get("tissue_locations"), context.organ)
            normal_count_map = row.get(
                "normal_concentration_biospecimen_counts_json"
            )
            abnormal_count_map = row.get(
                "abnormal_concentration_biospecimen_counts_json"
            )
            normal_count = _context_biospecimen_count(
                normal_count_map,
                context.organ,
            )
            abnormal_count = _context_biospecimen_count(
                abnormal_count_map,
                context.organ,
            )
            # Backward compatibility for registries built before per-context
            # counts were retained. The global total is used only when the
            # corresponding biospecimen label actually matches the context.
            if normal and normal_count == 0 and not _text(normal_count_map):
                normal_count = max(
                    0,
                    int(_as_float(row.get("normal_concentration_count"), 0.0)),
                )
            if abnormal and abnormal_count == 0 and not _text(abnormal_count_map):
                abnormal_count = max(
                    0,
                    int(_as_float(row.get("abnormal_concentration_count"), 0.0)),
                )
            quantitative_count = (
                max(
                    0,
                    int(
                        _as_float(
                            row.get("normal_blood_concentration_numeric_count"),
                            0.0,
                        )
                    ),
                )
                if _is_blood_context(context.organ)
                else 0
            )
            mapping_confidence = max(
                0.1,
                min(1.0, _as_float(row.get("mapping_confidence"), 0.5)),
            )

            if normal:
                strength = 1.0
                confidence = mapping_confidence * min(
                    1.0,
                    0.60
                    + 0.10 * math.log1p(normal_count)
                    + 0.05 * math.log1p(quantitative_count),
                )
                reason = (
                    "reported in normal context biospecimens "
                    f"({normal_count} matching records, "
                    f"{quantitative_count} normalized quantitative records)"
                )
            elif context.state in {"sick", "cancerous"} and abnormal:
                strength = 0.8
                confidence = mapping_confidence * min(
                    0.95,
                    0.55 + 0.10 * math.log1p(abnormal_count),
                )
                reason = "reported in abnormal context biospecimens"
            elif biospecimen:
                strength = 0.7
                confidence = mapping_confidence * 0.65
                reason = "HMDB biospecimen location matches context"
            elif tissue:
                strength = 0.5
                confidence = mapping_confidence * 0.55
                reason = "HMDB tissue location matches context"
            else:
                claims.append(
                    _claim(
                        row,
                        context=context,
                        direction="both",
                        evidence_axis="extracellular_availability",
                        claim_type="context_biospecimen_presence",
                        status="not_found",
                        polarity="unknown",
                        strength=None,
                        confidence=0.5,
                        provider=self.name,
                        provider_version=self.version,
                        source_identifier=hmdb_id,
                        raw_value=row.get("biospecimen_locations"),
                        reason="mapped in HMDB but no matching context observation was found",
                    )
                )
                continue

            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="extracellular_availability",
                    claim_type="context_biospecimen_presence",
                    status="observed_positive",
                    polarity="supports",
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier=hmdb_id,
                    raw_value=row.get("normal_biospecimens"),
                    reason=reason,
                )
            )
        return claims_frame(claims)


class HMDBSourceRoleEvidenceProvider:
    """Expose HMDB source ontology without equating endogenous with uptake."""

    name = "hmdb_source_ontology"
    version = "5.0"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            hmdb_id = _text(row.get("hmdb_id"))
            source_terms = _split_values(row.get("hmdb_source_terms"))
            source_paths = _split_values(row.get("hmdb_source_paths"))
            foodb_id = _text(row.get("hmdb_foodb_id"))
            if not hmdb_id or not (source_terms or source_paths or foodb_id):
                continue
            source_text = " ".join((*source_terms, *source_paths)).casefold()
            dietary = bool(
                re.search(r"\bfood\b|\bdietary\b|\bnutrient\b", source_text)
            )
            source_class = _text(row.get("physiological_source_class"))
            context_limited_source = bool(
                source_class
                in {
                    "endogenous_metabolic_conjugate",
                    "lipid_mediator_or_hormone",
                    "lysophospholipid",
                }
                or (
                    source_class == "small_peptide"
                    and not _is_digestive_context(context.organ)
                )
                or (
                    source_class == "bile_acid_or_conjugate"
                    and not _is_hepatobiliary_context(context.organ)
                )
            )
            mapping_confidence = max(
                0.1,
                min(1.0, _as_float(row.get("mapping_confidence"), 0.5)),
            )
            implausible_intact_source = _implausible_intact_source_form(row)
            if dietary and (implausible_intact_source or context_limited_source):
                status = "not_applicable"
                polarity = "unknown"
                strength = None
                confidence = 0.85 * mapping_confidence
                reason = (
                    "HMDB food occurrence does not establish default intact "
                    "uptake for this intracellular or context-specific "
                    "chemical form"
                )
            elif dietary:
                status = "observed_positive"
                polarity = "supports"
                strength: float | None = 0.85
                confidence = 0.85 * mapping_confidence
                reason = "HMDB source ontology identifies a food or dietary origin"
            else:
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.75 * mapping_confidence
                reason = (
                    "a FooDB cross-reference or endogenous/unspecified HMDB "
                    "origin does not by itself establish extracellular uptake"
                    if foodb_id
                    else "HMDB endogenous or unspecified origin does not "
                    "establish extracellular uptake"
                )
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="source",
                    evidence_axis="source_role",
                    claim_type="hmdb_source_origin",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier="|".join(filter(None, (hmdb_id, foodb_id))),
                    raw_value=row.get("hmdb_source_paths") or row.get("hmdb_source_terms"),
                    reason=reason,
                )
            )
        return claims_frame(claims)


class HMDBProteinAssociationEvidenceProvider:
    """Expose HMDB-curated transporter associations as independent evidence."""

    name = "hmdb_protein_associations"
    version = "5.0"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            count = max(
                0,
                int(_as_float(row.get("hmdb_transporter_association_count"), 0.0)),
            )
            if count == 0:
                continue
            mapping_confidence = max(
                0.1,
                min(1.0, _as_float(row.get("mapping_confidence"), 0.5)),
            )
            genes = _split_values(row.get("hmdb_transporter_gene_names"))
            uniprot_ids = _split_values(row.get("hmdb_transporter_uniprot_ids"))
            protein_ids = _split_values(
                row.get("hmdb_transporter_protein_accessions")
            )
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="curated_metabolite_transporter_association",
                    status="observed_positive",
                    polarity="supports",
                    strength=min(0.9, 0.7 + 0.06 * math.log1p(count)),
                    confidence=0.82 * mapping_confidence,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier="|".join(protein_ids or uniprot_ids),
                    raw_value="|".join((*genes, *uniprot_ids)),
                    reason=(
                        f"HMDB lists {count} transporter association(s); "
                        "direction and tissue activity remain unspecified"
                    ),
                )
            )
        return claims_frame(claims)


class GEMTransportEvidenceProvider:
    """Expose transporter evidence without equating topology with biology.

    A direction-compatible GEM route is useful structural information, but an
    unannotated route is not evidence that the intact compound crosses a cell
    membrane in vivo. Such routes therefore remain explicit unknown claims.
    """

    name = "gem_transport"
    version = "2"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            for direction, support_column in (
                ("source", "source_transport_supported"),
                ("sink", "sink_transport_supported"),
            ):
                supported = _as_bool(row.get(support_column))
                gene_associated = _as_bool(
                    row.get(f"{direction}_gene_supported_transport")
                ) or bool(
                    supported
                    and _as_bool(row.get("gene_associated_transport"))
                    and _split_values(row.get("transport_gene_ids"))
                )
                passive_transport = _as_bool(
                    row.get(f"{direction}_passive_transport_plausible")
                )
                has_transport = _as_bool(row.get("has_transport"))
                if supported and gene_associated:
                    specificity = _as_float(
                        row.get("transport_specificity_score"),
                        math.nan,
                    )
                    if math.isfinite(specificity):
                        strength = max(0.05, min(1.0, specificity))
                        confidence = 0.9
                    else:
                        strength = 0.5
                        confidence = 0.55
                    status = "observed_positive"
                    polarity = "supports"
                    reason = (
                        "direction-compatible gene-associated GEM transport "
                        f"({row.get('transport_specificity_status', 'specificity unknown')})"
                    )
                elif supported and passive_transport:
                    strength = 0.8
                    confidence = 0.85
                    status = "observed_positive"
                    polarity = "supports"
                    reason = str(
                        row.get("passive_transport_evidence")
                        or "carrier-independent membrane transport is plausible"
                    )
                elif supported:
                    strength = None
                    confidence = 0.75
                    status = "not_found"
                    polarity = "unknown"
                    reason = (
                        "direction-compatible GEM route exists, but no "
                        "gene-supported transporter establishes intact cell entry"
                    )
                elif has_transport:
                    strength = 0.8
                    confidence = 0.75
                    status = "observed_negative"
                    polarity = "contradicts"
                    reason = "GEM transport exists but does not support this direction"
                else:
                    strength = None
                    confidence = 0.5
                    status = "not_found"
                    polarity = "unknown"
                    reason = "no explicit GEM transport reaction found"
                claims.append(
                    _claim(
                        row,
                        context=context,
                        direction=direction,
                        evidence_axis="cell_entry",
                        claim_type="gem_transport_path",
                        status=status,
                        polarity=polarity,
                        strength=strength,
                        confidence=confidence,
                        provider=self.name,
                        provider_version=self.version,
                        source_identifier=_text(row.get("transport_reaction_ids")),
                        raw_value=row.get("transport_gene_ids"),
                        reason=reason,
                    )
                )
        return claims_frame(claims)


class ChEBIRoleEvidenceProvider:
    """Expose ontology roles as claims rather than irreversible score flags."""

    name = "chebi"
    version = "local"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            chebi_id = _text(row.get("chebi_id"))
            if not chebi_id:
                claims.append(
                    _claim(
                        row,
                        context=context,
                        direction="source",
                        evidence_axis="source_role",
                        claim_type="chemical_role",
                        status="unmapped",
                        polarity="unknown",
                        strength=None,
                        confidence=1.0,
                        provider=self.name,
                        provider_version=self.version,
                        reason="ChEBI identity unavailable",
                    )
                )
                continue
            if not _as_bool(row.get("chebi_role_evidence_usable", True)):
                claims.append(
                    _claim(
                        row,
                        context=context,
                        direction="source",
                        evidence_axis="source_role",
                        claim_type="chemical_role",
                        status="not_applicable",
                        polarity="unknown",
                        strength=None,
                        confidence=0.9,
                        provider=self.name,
                        provider_version=self.version,
                        source_identifier=chebi_id,
                        raw_value=row.get("chebi_role_labels"),
                        reason=(
                            "ChEBI role ignored because its label is "
                            "semantically inconsistent with the GEM/HMDB name"
                        ),
                    )
                )
                continue

            implausible_intact_source = _implausible_intact_source_form(row)
            if _as_bool(row.get("is_chebi_undesired_exogenous")):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 1.0
                reason = "ChEBI marks an undesired exogenous role"
            elif (
                _as_bool(row.get("is_chebi_nutrient"))
                or _as_bool(row.get("is_chebi_food_component"))
            ) and not implausible_intact_source:
                status = "observed_positive"
                polarity = "supports"
                strength = 0.9
                reason = "ChEBI nutrient or food-component role"
            elif implausible_intact_source:
                status = "not_applicable"
                polarity = "unknown"
                strength = None
                reason = (
                    "generic nutrient role does not establish intact uptake "
                    "of an intracellular cofactor, carrier, or activated form"
                )
            elif _as_bool(row.get("is_chebi_vitamin")):
                status = "observed_positive"
                polarity = "supports"
                strength = 0.75
                reason = "ChEBI vitamin role"
            else:
                status = "not_found"
                polarity = "unknown"
                strength = None
                reason = "no source-role assertion found in ChEBI"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="source",
                    evidence_axis="source_role",
                    claim_type="chemical_role",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=0.85,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier=chebi_id,
                    raw_value=row.get("chebi_role_labels"),
                    reason=reason,
                )
            )
        return claims_frame(claims)


class MetabolicRoleEvidenceProvider:
    """Expose database-derived nutrient and intracellular-carrier roles."""

    name = "metabolic_role_registry"
    version = "2"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            role = _text(row.get("metabolite_role"))
            role_class = _text(row.get("metabolic_role_class"))
            source_class = _text(row.get("physiological_source_class"))
            if _as_bool(row.get("is_physiologic_circulating_folate")):
                status = "observed_positive"
                polarity = "supports"
                strength = 0.85
                confidence = 0.85
                reason = (
                    "circulating monoglutamate 5-methyl-THF is a physiologic "
                    "transported folate form"
                )
            elif _is_environmental_source_candidate(row):
                status = "observed_positive"
                polarity = "supports"
                strength = 0.75
                confidence = 0.85
                reason = (
                    "environmental currency is a genuine medium obligation, "
                    "not an importable catalytic carrier"
                )
            elif _as_bool(row.get("is_canonical_currency")) or _as_bool(
                row.get("currency_or_cofactor_registry")
            ):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 1.0
                confidence = 0.95
                reason = "canonical currency metabolite is not a plausible intact nutrient"
            elif _as_bool(row.get("is_prosthetic_group")):
                producibility = _text(row.get("internal_producibility"))
                if producibility == "supported":
                    status = "observed_negative"
                    polarity = "contradicts"
                    strength = 0.95
                    confidence = 0.9
                    reason = (
                        "the GEM produces this prosthetic/cofactor form "
                        "internally without its source exchange"
                    )
                elif producibility == "unsupported" and _has_external_source_support(
                    row
                ):
                    status = "observed_positive"
                    polarity = "supports"
                    strength = 0.8
                    confidence = 0.85
                    reason = (
                        "the free extracellular form has physiological/transport "
                        "support and cannot be produced internally in this context"
                    )
                else:
                    status = "not_found"
                    polarity = "unknown"
                    strength = None
                    confidence = 0.75
                    reason = (
                        "prosthetic-group annotation alone is insufficient to "
                        "infer whether the free extracellular form is importable"
                    )
            elif _as_bool(row.get("is_intracellular_nucleotide")):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.9
                confidence = 0.85
                reason = "intracellular nucleotide phosphate is an implausible intact nutrient"
            elif _as_bool(row.get("is_importable_vitamin_precursor")):
                status = "observed_positive"
                polarity = "supports"
                strength = 0.8
                confidence = 0.8
                reason = (
                    "database classification identifies an importable vitamin "
                    "precursor rather than an activated intracellular cofactor"
                )
            elif _as_bool(row.get("is_activated_cofactor")) or _as_bool(
                row.get("is_nucleotide_sugar")
            ):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.9
                confidence = 0.85
                reason = "activated cofactor or nucleotide sugar is usually produced internally"
            elif _as_bool(row.get("is_cofactor_or_carrier")):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.75
                confidence = 0.8
                reason = "cofactor/carrier evidence weakens intact uptake plausibility"
            elif source_class == "undesired_exogenous":
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.9
                confidence = 0.9
                reason = "compound is unsuitable as a default physiological source"
            elif source_class == "small_peptide":
                if _is_digestive_context(context.organ):
                    status = "not_found"
                    polarity = "unknown"
                    strength = None
                    confidence = 0.75
                    reason = (
                        "small peptides can be dietary substrates in a "
                        "digestive context, but require direct evidence"
                    )
                else:
                    status = "observed_negative"
                    polarity = "contradicts"
                    strength = 0.55
                    confidence = 0.8
                    reason = (
                        "circulating small peptide is not a default intact "
                        "nutrient outside a digestive context"
                    )
            elif source_class == "bile_acid_or_conjugate":
                if _is_hepatobiliary_context(context.organ):
                    status = "not_found"
                    polarity = "unknown"
                    strength = None
                    confidence = 0.8
                    reason = (
                        "bile-acid uptake is context-specific in "
                        "hepatobiliary or intestinal tissue"
                    )
                else:
                    status = "observed_negative"
                    polarity = "contradicts"
                    strength = 0.45
                    confidence = 0.8
                    reason = (
                        "circulating bile acid is not a default general "
                        "nutrient source"
                    )
            elif source_class == "lipid_mediator_or_hormone":
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.50
                confidence = 0.8
                reason = (
                    "signaling lipid or hormone presence does not establish "
                    "a nutrient role"
                )
            elif source_class == "lysophospholipid":
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.40
                confidence = 0.75
                reason = (
                    "lysophospholipid uptake is context-specific and not a "
                    "default free nutrient source"
                )
            elif source_class == "endogenous_metabolic_conjugate":
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.35
                confidence = 0.75
                reason = (
                    "endogenous conjugate is more plausibly a circulating "
                    "product than a primary nutrient"
                )
            elif source_class == "other_inorganic_ion":
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.40
                confidence = 0.75
                reason = (
                    "noncanonical inorganic ion lacks a default "
                    "physiological nutrient role"
                )
            elif source_class == "physiologic_electrolyte":
                status = "observed_positive"
                polarity = "supports"
                strength = 0.75
                confidence = 0.8
                reason = "curated physiological electrolyte or trace element"
            elif source_class == "nutrient_or_vitamin":
                status = "observed_positive"
                polarity = "supports"
                if role == "core_blood_nutrient":
                    strength = 0.9
                    confidence = 0.8
                    reason = "registry classifies the metabolite as a core blood nutrient"
                elif role == "common_context_nutrient":
                    strength = 0.7
                    confidence = 0.7
                    reason = (
                        "registry classifies the metabolite as a common "
                        "context nutrient"
                    )
                else:
                    strength = 0.75
                    confidence = 0.75
                    reason = "database or curated nutrient/vitamin source class"
            elif _as_bool(row.get("is_phosphorylated_intermediate")):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.7
                confidence = 0.75
                reason = (
                    "phosphorylated intracellular intermediate is unlikely "
                    "to be imported intact"
                )
            elif _as_bool(row.get("is_polymer_or_storage")):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.8
                confidence = 0.8
                reason = "polymer/storage metabolite is unlikely to be imported intact"
            elif role == "core_blood_nutrient":
                status = "observed_positive"
                polarity = "supports"
                strength = 0.9
                confidence = 0.8
                reason = "registry classifies the metabolite as a core blood nutrient"
            elif role == "common_context_nutrient":
                status = "observed_positive"
                polarity = "supports"
                strength = 0.7
                confidence = 0.7
                reason = "registry classifies the metabolite as a common context nutrient"
            else:
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.6
                reason = "no directional nutrient or intracellular-carrier role was assigned"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="source",
                    evidence_axis="source_role",
                    claim_type="database_metabolic_role",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    raw_value=source_class or role_class or role,
                    reason=reason,
                )
            )
        return claims_frame(claims)


class MolecularAccessibilityEvidenceProvider:
    """Flag molecular forms that are poor intact transport substrates."""

    name = "molecular_accessibility_registry"
    version = "1"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            gateway_risk = _as_float(
                row.get("source_gateway_risk_score"),
                0.0,
            )
            if gateway_risk > 0.0:
                status = "observed_negative"
                polarity = "contradicts"
                strength = max(0.0, min(1.0, gateway_risk))
                confidence = 0.85
                reason = (
                    _text(row.get("source_gateway_risk_reason"))
                    or "molecular form is a risky intact source gateway"
                )
            elif _as_bool(row.get("is_polymer_or_storage")):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.9
                confidence = 0.85
                reason = "polymer/storage form is not a plausible intact transport substrate"
            elif _as_bool(row.get("is_protein_or_peptide")) or _as_bool(
                row.get("is_large_molecule")
            ):
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.75
                confidence = 0.75
                reason = "large or peptide form requires specific intact-transport evidence"
            else:
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.5
                reason = "molecular form supplies no independent cell-entry evidence"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="source" if gateway_risk > 0.0 else "both",
                    evidence_axis="cell_entry",
                    claim_type="intact_molecular_accessibility",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    raw_value=row.get("metabolite_type"),
                    reason=reason,
                )
            )
        return claims_frame(claims)


class ChemicalSafetyEvidenceProvider:
    """Represent ChEBI/HMDB exogenous suitability independently of nutrient role."""

    name = "chemical_safety_registry"
    version = "2"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            hard_undesired = any(
                _as_bool(row.get(column))
                for column in (
                    "is_chebi_toxin_or_poison",
                    "is_chebi_pesticide",
                    "is_chebi_pollutant_or_contaminant",
                    "is_chebi_carcinogen_or_mutagen",
                )
            ) and _as_bool(row.get("chebi_role_evidence_usable", True))
            direct_undesired = _as_bool(
                row.get("chebi_role_evidence_usable", True)
            ) and (
                _as_bool(row.get("is_chebi_undesired_exogenous"))
                or _as_bool(row.get("is_drug_or_xenobiotic"))
            )
            inferred_undesired = _as_bool(
                row.get("is_inferred_undesired_exogenous")
            )
            nutrient = _as_bool(
                row.get("chebi_role_evidence_usable", True)
            ) and (
                _as_bool(row.get("is_chebi_nutrient"))
                or _as_bool(row.get("is_chebi_food_component"))
            )
            if hard_undesired:
                status = "observed_negative"
                polarity = "contradicts"
                strength = 1.0
                confidence = 0.95
                reason = (
                    "ChEBI identifies a toxin, pollutant, pesticide, "
                    "or carcinogenic role"
                )
            elif direct_undesired:
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.9
                confidence = 0.9
                reason = "database evidence identifies an undesired exogenous compound"
            elif inferred_undesired:
                status = "observed_negative"
                polarity = "contradicts"
                strength = 0.85
                confidence = max(
                    0.5,
                    min(
                        0.9,
                        _as_float(
                            row.get("inferred_parent_mapping_confidence"),
                            0.7,
                        ),
                    ),
                )
                reason = "an undesirable exogenous parent was inferred from ChEBI"
            elif nutrient:
                status = "observed_positive"
                polarity = "supports"
                strength = 0.65
                confidence = 0.65
                reason = "ChEBI nutrient/food role supports ordinary source suitability"
            elif not _as_bool(row.get("chebi_role_evidence_usable", True)):
                status = "not_applicable"
                polarity = "unknown"
                strength = None
                confidence = 0.9
                reason = (
                    "ChEBI safety roles ignored because the mapped label is "
                    "semantically inconsistent with the GEM/HMDB name"
                )
            elif _text(row.get("chebi_id")):
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.65
                reason = "no safety or nutrient-role assertion was found in ChEBI"
            else:
                status = "unmapped"
                polarity = "unknown"
                strength = None
                confidence = 1.0
                reason = "ChEBI identity unavailable"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="source",
                    evidence_axis="safety",
                    claim_type="exogenous_suitability",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier=_text(
                        row.get("chebi_id") or row.get("inferred_parent_chebi_id")
                    ),
                    raw_value=row.get("chebi_role_labels"),
                    reason=reason,
                )
            )
        return claims_frame(claims)


def _implausible_intact_source_form(row: Mapping[str, object]) -> bool:
    if _as_bool(row.get("is_importable_vitamin_precursor")):
        return False
    if _is_environmental_source_candidate(row):
        return False
    if (
        _as_bool(row.get("is_prosthetic_group"))
        and _text(row.get("internal_producibility")) == "unsupported"
        and _has_external_source_support(row)
    ):
        return False
    return any(
        _as_bool(row.get(column))
        for column in (
            "currency_or_cofactor_registry",
            "is_canonical_currency",
            "is_cofactor_or_carrier",
            "is_intracellular_nucleotide",
            "is_prosthetic_group",
            "is_activated_cofactor",
            "is_nucleotide_sugar",
            "is_phosphorylated_intermediate",
            "is_polymer_or_storage",
        )
    )


class ModelRepresentationEvidenceProvider:
    """Flag exchanges that bypass an artificial aggregate or pool representation."""

    name = "gem_representation"
    version = "1"

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        claims: list[dict[str, object]] = []
        for row in static_evidence.to_dict(orient="records"):
            artificial = _as_bool(row.get("artificial_or_pool_metabolite"))
            gateway = _as_bool(row.get("aggregate_or_pool_gateway"))
            if artificial or gateway:
                status = "observed_negative"
                polarity = "contradicts"
                strength = 1.0
                reason = "direct exchange bypasses an artificial aggregate or pool"
            else:
                status = "observed_positive"
                polarity = "supports"
                strength = 0.8
                reason = "no artificial aggregate or pool marker"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="model_representation",
                    claim_type="direct_exchange_representation",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=0.9,
                    provider=self.name,
                    provider_version=self.version,
                    raw_value=row.get("candidate_type"),
                    reason=reason,
                )
            )
        return claims_frame(claims)


def _is_environmental_source_candidate(row: Mapping[str, object]) -> bool:
    return _text(row.get("supply_class")) == "environmental_currency"


def _has_external_source_support(row: Mapping[str, object]) -> bool:
    return bool(
        _text(row.get("physiological_metabolite_status")) == "supported"
        or _as_bool(row.get("source_gene_supported_transport"))
        or _as_bool(row.get("gene_supported_transport"))
        or (
            _as_float(row.get("normal_concentration_count"), 0.0) > 0.0
            and (
                _text(row.get("normal_biospecimens"))
                or _text(row.get("biospecimen_locations"))
            )
        )
    )


class HPATransporterExpressionEvidenceProvider:
    """Add context-specific expression support for GEM transporter genes."""

    name = "human_protein_atlas"
    version = "local"

    def __init__(
        self,
        *,
        path: str | Path = DEFAULT_HPA_TISSUE_PATH,
        gene_table_path: str | Path = DEFAULT_HUMAN_GENE_TABLE_PATH,
        mapping_paths: Sequence[str | Path] = DEFAULT_GENE_MAPPING_PATHS,
    ) -> None:
        requested_path = Path(path)
        self.path = (
            LEGACY_HPA_TISSUE_PATH
            if requested_path == DEFAULT_HPA_TISSUE_PATH
            and not requested_path.exists()
            and LEGACY_HPA_TISSUE_PATH.exists()
            else requested_path
        )
        self.gene_table_path = Path(gene_table_path)
        self.mapping_paths = tuple(Path(path) for path in mapping_paths)

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        rows = static_evidence.to_dict(orient="records")
        aliases = _context_aliases(context.organ)
        if set(aliases).intersection({"blood", "serum", "plasma"}):
            return claims_frame(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="transporter_tissue_expression",
                    status="not_applicable",
                    polarity="not_applicable",
                    strength=None,
                    confidence=1.0,
                    provider=self.name,
                    provider_version=self.version,
                    reason="blood medium does not identify a target tissue for HPA expression",
                )
                for row in rows
            )
        if not self.path.exists():
            return claims_frame(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="transporter_tissue_expression",
                    status="not_queried",
                    polarity="unknown",
                    strength=None,
                    confidence=1.0,
                    provider=self.name,
                    provider_version=self.version,
                    reason=f"HPA tissue table unavailable at {self.path}",
                )
                for row in rows
            )

        table = _read_hpa_tissue_table(str(self.path))
        tissue_rows = table[table["Tissue"].isin(aliases)]
        if tissue_rows.empty:
            return claims_frame(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="transporter_tissue_expression",
                    status="not_applicable",
                    polarity="not_applicable",
                    strength=None,
                    confidence=1.0,
                    provider=self.name,
                    provider_version=self.version,
                    reason=f"HPA tissue vocabulary does not include {context.organ!r}",
                )
                for row in rows
            )
        expression = tissue_rows.groupby("Gene")["nTPM"].max().to_dict()
        claims: list[dict[str, object]] = []
        for row in rows:
            raw_genes = _split_values(row.get("transport_gene_ids"))
            if not raw_genes:
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.7
                resolved = ()
                raw_value: object = ""
                reason = "candidate has no gene-associated transporter"
            else:
                resolved = _resolve_ensembl_gene_ids(
                    raw_genes,
                    gene_table_path=self.gene_table_path,
                    mapping_paths=self.mapping_paths,
                )
                if not resolved:
                    status = "unmapped"
                    polarity = "unknown"
                    strength = None
                    confidence = 1.0
                    raw_value = ""
                    reason = "transport genes could not be mapped to Ensembl"
                else:
                    values = [float(expression[gene]) for gene in resolved if gene in expression]
                    if not values:
                        status = "not_found"
                        polarity = "unknown"
                        strength = None
                        confidence = 0.8
                        raw_value = ""
                        reason = "mapped transport genes are absent from the selected HPA tissue"
                    else:
                        max_ntpm = max(values)
                        raw_value = max_ntpm
                        confidence = 0.85 if context.state == "healthy" else 0.6
                        if max_ntpm > 0.0:
                            status = "observed_positive"
                            polarity = "supports"
                            strength = min(
                                1.0,
                                math.log1p(max_ntpm) / math.log1p(10.0),
                            )
                            reason = "at least one transport gene is expressed in the selected tissue"
                        else:
                            status = "observed_negative"
                            polarity = "contradicts"
                            strength = 0.6
                            reason = "mapped transport genes have zero HPA tissue expression"
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="transporter_tissue_expression",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier="|".join(resolved),
                    raw_value=raw_value,
                    reason=reason,
                )
            )
        return claims_frame(claims)


class UniProtTransportEvidenceProvider:
    """Add curated transporter/membrane annotations from a local UniProt TSV."""

    name = "uniprot"
    version = "local"
    TRANSPORT_PATTERN = re.compile(
        r"\b(transport|transporter|carrier|permease|symporter|antiporter|channel)\b",
        re.IGNORECASE,
    )
    MEMBRANE_PATTERN = re.compile(
        r"\b(membrane|cell surface|transmembrane)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *,
        path: str | Path = DEFAULT_UNIPROT_TRANSPORT_PATH,
        gene_table_path: str | Path = DEFAULT_HUMAN_GENE_TABLE_PATH,
        mapping_paths: Sequence[str | Path] = DEFAULT_GENE_MAPPING_PATHS,
    ) -> None:
        self.path = Path(path)
        self.gene_table_path = Path(gene_table_path)
        self.mapping_paths = tuple(Path(path) for path in mapping_paths)

    def collect_claims(
        self,
        static_evidence: pd.DataFrame,
        *,
        context: EvidenceContext,
    ) -> pd.DataFrame:
        rows = static_evidence.to_dict(orient="records")
        if not self.path.exists():
            return claims_frame(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="curated_transporter_annotation",
                    status="not_queried",
                    polarity="unknown",
                    strength=None,
                    confidence=1.0,
                    provider=self.name,
                    provider_version=self.version,
                    reason=f"UniProt transport table unavailable at {self.path}",
                )
                for row in rows
            )

        resolutions: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
        wanted_accessions: set[str] = set()
        wanted_ensembl_ids: set[str] = set()
        for row in rows:
            raw_genes = _split_values(row.get("transport_gene_ids"))
            resolved = _resolve_ensembl_gene_ids(
                raw_genes,
                gene_table_path=self.gene_table_path,
                mapping_paths=self.mapping_paths,
            )
            uniprot_ids = _resolve_uniprot_ids(
                raw_genes,
                gene_table_path=self.gene_table_path,
                mapping_paths=self.mapping_paths,
            )
            resolutions.append((raw_genes, resolved, uniprot_ids))
            wanted_accessions.update(uniprot_ids)
            if not uniprot_ids:
                wanted_ensembl_ids.update(resolved)
        table = _read_uniprot_transport_table(
            str(self.path),
            tuple(sorted(wanted_accessions)),
            tuple(sorted(wanted_ensembl_ids)),
        )
        ensembl_column = next(
            (
                column
                for column in ("Ensembl", "Ensembl ID", "ensembl_id")
                if column in table.columns
            ),
            None,
        )
        entry_column = next(
            (column for column in ("Entry", "accession", "uniprot_id") if column in table.columns),
            None,
        )
        annotation_columns = [
            column
            for column in (
                "Function [CC]",
                "Subcellular location [CC]",
                "Keywords",
                "Protein names",
                "function",
                "subcellular_location",
                "keywords",
            )
            if column in table.columns
        ]
        records = table.to_dict(orient="records")
        by_ensembl: dict[str, list[Mapping[str, object]]] = {}
        by_accession: dict[str, list[Mapping[str, object]]] = {}
        if entry_column is not None:
            for annotation in records:
                accession = _text(annotation.get(entry_column))
                if accession:
                    by_accession.setdefault(accession, []).append(annotation)
        if ensembl_column is not None:
            for row in records:
                for ensembl_id in _split_values(row.get(ensembl_column)):
                    normalized = _normalize_gene_id(ensembl_id)
                    if re.fullmatch(r"ENS[A-Z]*G\d+", normalized):
                        by_ensembl.setdefault(normalized, []).append(row)

        claims: list[dict[str, object]] = []
        for row, (raw_genes, resolved, uniprot_ids) in zip(
            rows,
            resolutions,
            strict=True,
        ):
            matches = [
                annotation
                for gene_id in resolved
                for annotation in by_ensembl.get(gene_id, ())
            ]
            matches.extend(
                annotation
                for accession in uniprot_ids
                for annotation in by_accession.get(accession, ())
            )
            matches = list(
                {
                    (
                        _text(annotation.get(entry_column))
                        if entry_column is not None
                        else repr(annotation)
                    ): annotation
                    for annotation in matches
                }.values()
            )
            if not raw_genes:
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.7
                reason = "candidate has no gene-associated transporter"
            elif not resolved and not uniprot_ids:
                status = "unmapped"
                polarity = "unknown"
                strength = None
                confidence = 1.0
                reason = "transport genes could not be mapped to Ensembl"
            elif not matches:
                status = "not_found"
                polarity = "unknown"
                strength = None
                confidence = 0.8
                reason = "no matching UniProt entry found"
            else:
                annotation_text = " ".join(
                    _text(match.get(column))
                    for match in matches
                    for column in annotation_columns
                )
                transporter = bool(self.TRANSPORT_PATTERN.search(annotation_text))
                membrane = bool(self.MEMBRANE_PATTERN.search(annotation_text))
                if transporter:
                    status = "observed_positive"
                    polarity = "supports"
                    strength = 1.0 if membrane else 0.75
                    confidence = 0.85
                    reason = "UniProt transporter annotation found"
                else:
                    status = "not_found"
                    polarity = "unknown"
                    strength = None
                    confidence = 0.75
                    reason = "matching UniProt entry lacks a transporter annotation"
            accessions = (
                sorted(
                    {
                        _text(match.get(entry_column))
                        for match in matches
                        if entry_column is not None and _text(match.get(entry_column))
                    }
                )
                if matches
                else []
            )
            claims.append(
                _claim(
                    row,
                    context=context,
                    direction="both",
                    evidence_axis="cell_entry",
                    claim_type="curated_transporter_annotation",
                    status=status,
                    polarity=polarity,
                    strength=strength,
                    confidence=confidence,
                    provider=self.name,
                    provider_version=self.version,
                    source_identifier="|".join(accessions),
                    raw_value="|".join((*resolved, *uniprot_ids)),
                    reason=reason,
                )
            )
        return claims_frame(claims)


DEFAULT_CLAIM_PROVIDERS: tuple[ExchangeEvidenceClaimProvider, ...] = (
    MappingEvidenceProvider(),
    HMDBAvailabilityEvidenceProvider(),
    HMDBSourceRoleEvidenceProvider(),
    HMDBProteinAssociationEvidenceProvider(),
    GEMTransportEvidenceProvider(),
    ChEBIRoleEvidenceProvider(),
    MetabolicRoleEvidenceProvider(),
    MolecularAccessibilityEvidenceProvider(),
    ChemicalSafetyEvidenceProvider(),
    ModelRepresentationEvidenceProvider(),
    HPATransporterExpressionEvidenceProvider(),
    UniProtTransportEvidenceProvider(),
)


def claims_frame(claims: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Create and validate a normalized claim dataframe."""

    frame = pd.DataFrame(list(claims), columns=EVIDENCE_CLAIM_COLUMNS)
    return validate_evidence_claims(frame)


def validate_evidence_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Validate claim vocabulary and bounded numeric fields."""

    missing = set(EVIDENCE_CLAIM_COLUMNS) - set(claims.columns)
    if missing:
        raise ValueError(
            "Evidence claims are missing columns: " + ", ".join(sorted(missing))
        )
    invalid_axis = set(claims["evidence_axis"].dropna()) - EVIDENCE_AXES
    invalid_direction = set(claims["direction"].dropna()) - EVIDENCE_DIRECTIONS
    invalid_polarity = set(claims["polarity"].dropna()) - EVIDENCE_POLARITIES
    invalid_status = set(claims["status"].dropna()) - EVIDENCE_STATUSES
    if invalid_axis:
        raise ValueError(f"Unknown evidence axes: {sorted(invalid_axis)}")
    if invalid_direction:
        raise ValueError(f"Unknown evidence directions: {sorted(invalid_direction)}")
    if invalid_polarity:
        raise ValueError(f"Unknown evidence polarities: {sorted(invalid_polarity)}")
    if invalid_status:
        raise ValueError(f"Unknown evidence statuses: {sorted(invalid_status)}")

    result = claims.loc[:, EVIDENCE_CLAIM_COLUMNS].copy()
    invalid_positive = result["status"].eq("observed_positive") & ~result[
        "polarity"
    ].eq("supports")
    invalid_negative = result["status"].eq("observed_negative") & ~result[
        "polarity"
    ].eq("contradicts")
    invalid_unresolved = ~result["status"].isin(
        {"observed_positive", "observed_negative"}
    ) & result["polarity"].isin({"supports", "contradicts"})
    if (
        invalid_positive.any()
        or invalid_negative.any()
        or invalid_unresolved.any()
    ):
        raise ValueError(
            "Evidence claim status and polarity are inconsistent: "
            "observed_positive requires supports, observed_negative requires "
            "contradicts, and unresolved statuses cannot support or contradict."
        )
    result["confidence"] = pd.to_numeric(
        result["confidence"], errors="coerce"
    )
    if result["confidence"].isna().any() or not result["confidence"].between(
        0.0, 1.0
    ).all():
        raise ValueError("Evidence claim confidence must be finite and between 0 and 1.")
    result["strength"] = pd.to_numeric(result["strength"], errors="coerce")
    observed = result["status"].isin({"observed_positive", "observed_negative"})
    if result.loc[observed, "strength"].isna().any() or not result.loc[
        observed, "strength"
    ].between(0.0, 1.0).all():
        raise ValueError("Observed evidence strengths must be between 0 and 1.")
    unresolved = ~observed
    result.loc[unresolved, "strength"] = math.nan
    return result


def build_exchange_evidence_claims(
    static_evidence: pd.DataFrame,
    *,
    context: EvidenceContext | object | None = None,
    providers: Sequence[ExchangeEvidenceClaimProvider] | None = None,
    transport_specificity_precomputed: bool = False,
) -> pd.DataFrame:
    """Collect normalized claims from deterministic evidence providers.

    ``transport_specificity_precomputed`` avoids repeating the substrate-
    breadth pass when the caller has just refreshed all derived static
    evidence fields. Direct callers should normally keep the default.
    """

    if context is None:
        normalized_context = EvidenceContext()
    elif isinstance(context, EvidenceContext):
        normalized_context = context
    else:
        normalized_context = EvidenceContext(
            organ=getattr(context, "organ", "blood"),
            state=getattr(context, "state", "healthy"),
        )
    enriched_evidence = (
        static_evidence
        if transport_specificity_precomputed
        else add_transport_specificity_columns(static_evidence)
    )
    provider_list = (
        DEFAULT_CLAIM_PROVIDERS if providers is None else tuple(providers)
    )
    frames = [
        provider.collect_claims(
            enriched_evidence,
            context=normalized_context,
        )
        for provider in provider_list
    ]
    if not frames:
        return pd.DataFrame(columns=EVIDENCE_CLAIM_COLUMNS)
    return validate_evidence_claims(pd.concat(frames, ignore_index=True))
