"""Provider base classes and an on-disk response cache.

A provider turns one source into normalised :class:`~prior_agent.claim_schema.RichClaim`
rows for one metabolite in one context. Two rules hold for every provider:

* Network access is separated from parsing. A provider reads from the
  :class:`ResponseCache`; a distinct fetch step populates that cache. Tests run
  against a pre-populated cache and never touch the network, so the suite is
  offline-deterministic and a rebuild from a pinned cache is reproducible.
* Every failure path returns a claim carrying the correct missingness status
  (``not_queried`` / ``unmapped`` / ``not_found`` / ``not_applicable`` /
  ``query_failed``) instead of raising. Missingness is data, not an exception.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

from prior_agent.claim_schema import RichClaim


@dataclass(frozen=True)
class MetaboliteTask:
    """One canonical Human-GEM metabolite handed to a provider."""

    metabolite_id_internal: str
    canonical_metabolite_key: str
    model_metabolite_id: str
    name: str
    inchi: str = ""
    inchikey: str = ""
    hmdb_ids: tuple[str, ...] = ()
    chebi_ids: tuple[str, ...] = ()
    pubchem_ids: tuple[str, ...] = ()
    kegg_ids: tuple[str, ...] = ()
    lipidmaps_ids: tuple[str, ...] = ()
    formula: str = ""
    charge: str = ""
    transport_gene_ids: tuple[str, ...] = ()
    exchange_reaction_ids: tuple[str, ...] = ()

    @staticmethod
    def _split(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return ()
        # Human-GEM list cells use ';' in most columns but '|' for gene ids.
        parts = re.split(r"[;|]", text)
        return tuple(part.strip() for part in parts if part.strip())

    @classmethod
    def from_worklist_row(cls, row: Mapping[str, Any]) -> "MetaboliteTask":
        key = str(row.get("canonical_metabolite_key", "")).strip()
        return cls(
            metabolite_id_internal=f"met:{key}" if key else f"met:{row.get('preferred_model_metabolite_id','')}",
            canonical_metabolite_key=key,
            model_metabolite_id=str(row.get("preferred_model_metabolite_id", "")).strip(),
            name=str(row.get("metabolite_name", "")).strip(),
            inchi=str(row.get("inchi", "")).strip(),
            inchikey=str(row.get("inchikey", "")).strip(),
            hmdb_ids=cls._split(row.get("hmdb_ids")),
            chebi_ids=cls._split(row.get("chebi_ids")),
            pubchem_ids=cls._split(row.get("pubchem_ids")),
            kegg_ids=cls._split(row.get("kegg_ids")),
            lipidmaps_ids=cls._split(row.get("lipidmaps_ids")),
            formula=str(row.get("formulas", "")).split(";")[0].strip(),
            charge=str(row.get("charges", "")).split(";")[0].strip(),
            transport_gene_ids=cls._split(row.get("transport_gene_ids")),
            exchange_reaction_ids=cls._split(row.get("exchange_reaction_ids")),
        )


class ResponseCache:
    """Content-addressed JSON cache: ``cache/<provider>/<key>.json``.

    The cache is the reproducibility boundary. A fetch writes a payload plus a
    SHA-256 of that payload; a provider reads it back and stamps the hash onto
    every claim it derives, so a stored claim always points at the exact bytes
    it came from.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, provider: str, key: str) -> Path:
        safe = hashlib.sha256(key.encode()).hexdigest()[:32]
        return self.root / provider / f"{safe}.json"

    def has(self, provider: str, key: str) -> bool:
        return self._path(provider, key).exists()

    def get(self, provider: str, key: str) -> dict[str, Any] | None:
        path = self._path(provider, key)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def put(self, provider: str, key: str, payload: Any, *, url: str = "") -> dict[str, Any]:
        path = self._path(provider, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(payload, sort_keys=True, default=str)
        record = {
            "provider": provider,
            "key": key,
            "url": url,
            "payload": payload,
            "payload_hash": "sha256:" + hashlib.sha256(body.encode()).hexdigest(),
        }
        path.write_text(json.dumps(record, indent=1, default=str))
        return record

    @staticmethod
    def payload_hash(record: Mapping[str, Any] | None) -> str:
        if not record:
            return ""
        return str(record.get("payload_hash", ""))


class EvidenceProvider:
    """Base class. Subclasses set ``name``/``version`` and implement collect."""

    name: str = "base"
    version: str = "0"
    fields: tuple[str, ...] = ()

    def __init__(self, cache: ResponseCache) -> None:
        self.cache = cache

    def collect(self, task: MetaboliteTask, *, context) -> list[RichClaim]:  # noqa: ANN001
        raise NotImplementedError

    # Convenience for the common "nothing to say" outcomes -----------------

    def _missing(
        self,
        task: MetaboliteTask,
        *,
        field_id: str,
        evidence_axis: str,
        claim_type: str,
        status: str,
        reason: str,
        context,  # noqa: ANN001
        directness: str = "curated_database_with_primary_source",
    ) -> RichClaim:
        return RichClaim(
            metabolite_id_internal=task.metabolite_id_internal,
            canonical_metabolite_key=task.canonical_metabolite_key,
            model_metabolite_id=task.model_metabolite_id,
            field_id=field_id,
            evidence_axis=evidence_axis,
            claim_type=claim_type,
            status=status,
            polarity="not_applicable" if status == "not_applicable" else "unknown",
            source_provider=self.name,
            provider_version=self.version,
            context_organ=getattr(context, "organ", "blood"),
            context_state=getattr(context, "state", "healthy"),
            directness=directness,
            reason=reason,
        )
