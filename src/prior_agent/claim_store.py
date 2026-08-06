"""Append-only claim store and its normalised companion tables.

The store is the plan's ``processed/`` layer. Writes are append-only and the
merge is deterministic: rebuilding from the same cache and manifest yields the
same ``evidence_claims.parquet``. Claim identity is content-derived
(:meth:`RichClaim.compute_claim_id`), so re-running a provider over unchanged
inputs updates a claim in place rather than duplicating it.

Alongside the claim table it derives the lightweight normalised tables the plan
names — metabolites, contexts, source_records, agent_runs — from the claims
themselves, so a reader can trace any score back to its records without a second
pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import json
from pathlib import Path

import pandas as pd

from prior_agent.claim_schema import (
    RICH_CLAIM_COLUMNS,
    assign_independence_groups,
    claims_to_frame,
    to_evidence_v2_frame,
    validate_rich_claims,
)


@dataclass
class ClaimStore:
    root: str | Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.processed = self.root / "processed"
        self.review = self.root / "review"
        self.metadata = self.root / "metadata"
        for d in (self.processed, self.review, self.metadata):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def claims_path(self) -> Path:
        return self.processed / "evidence_claims.parquet"

    # ------------------------------------------------------------------ write

    def write_claims(self, claims_frame: pd.DataFrame, *, validate: bool = True) -> dict:
        """Merge a claim frame into the store, replacing by claim_id.

        Returns a small report (counts, validation problems written to review/).
        """
        frame = claims_frame.copy()
        for col in RICH_CLAIM_COLUMNS:
            if col not in frame.columns:
                frame[col] = ""
        frame = frame[list(RICH_CLAIM_COLUMNS)]
        frame = assign_independence_groups(frame)

        problems = validate_rich_claims(frame) if validate else pd.DataFrame()
        if not problems.empty:
            problems.to_csv(self.review / "claim_validation_problems.tsv", sep="\t", index=False)

        if self.claims_path.exists():
            existing = pd.read_parquet(self.claims_path)
            merged = pd.concat([existing, frame], ignore_index=True)
            merged = merged.drop_duplicates(subset=["claim_id"], keep="last")
        else:
            merged = frame
        merged.to_parquet(self.claims_path, index=False)

        self._write_normalised(merged)
        report = {
            "claims_written": int(len(frame)),
            "claims_total": int(len(merged)),
            "validation_problems": int(len(problems)),
            "written_at": _dt.datetime.now(_dt.UTC).isoformat(),
        }
        (self.metadata / "build_report.json").write_text(json.dumps(report, indent=2))
        return report

    def _write_normalised(self, claims: pd.DataFrame) -> None:
        # metabolites
        met_cols = ["metabolite_id_internal", "canonical_metabolite_key", "model_metabolite_id"]
        claims[met_cols].drop_duplicates().to_parquet(
            self.processed / "metabolites.parquet", index=False)
        # contexts
        ctx = claims[["context_id", "context_organ", "context_state", "species_taxid"]].drop_duplicates()
        ctx.to_parquet(self.processed / "contexts.parquet", index=False)
        # source records
        src_cols = ["source_provider", "provider_version", "source_record_id",
                    "source_url", "source_record_hash", "pmid", "doi", "pmcid",
                    "citation", "retrieved_at"]
        src = claims[[c for c in src_cols if c in claims.columns]].drop_duplicates()
        src = src[src["source_record_id"].astype(str).str.strip() != ""]
        src.to_parquet(self.processed / "source_records.parquet", index=False)
        # agent runs (only claims produced by an agent carry a run id / model)
        ar = claims[claims["extraction_method"].isin(["llm_structured_extraction", "llm_knowledge"])]
        ar_cols = ["agent_run_id", "agent_model", "agent_prompt_version", "extraction_method",
                   "metabolite_id_internal", "field_id", "claim_id"]
        ar[[c for c in ar_cols if c in ar.columns]].to_parquet(
            self.processed / "agent_runs.parquet", index=False)

    # ------------------------------------------------------------- read/scorer

    def read_claims(self) -> pd.DataFrame:
        if not self.claims_path.exists():
            return claims_to_frame([])
        return pd.read_parquet(self.claims_path)

    def evidence_v2_frame(self, *, accepted_only: bool = True) -> pd.DataFrame:
        """Project stored claims onto the vendored 17-column scorer contract."""
        frame = self.read_claims()
        if accepted_only and "review_status" in frame.columns:
            frame = frame[frame["review_status"] != "rejected"]
        return to_evidence_v2_frame(frame)

    def queue_for_review(self) -> pd.DataFrame:
        """High-impact / low-confidence / flagged claims (plan section 8 step 8)."""
        frame = self.read_claims()
        if frame.empty:
            return frame
        conf = pd.to_numeric(frame["confidence"], errors="coerce").fillna(0.0)
        flags = (
            (frame["review_status"] == "requires_review")
            | (frame["extraction_method"] == "llm_knowledge")
            | (frame["raw_value"].astype(str).str.contains("identity_status=conflicting"))
            | ((frame["evidence_axis"] == "safety") & (frame["status"] == "observed_positive"))
            | ((conf > 0) & (conf < 0.3))
        )
        queue = frame[flags]
        queue.to_csv(self.review / "agent_review_queue.tsv", sep="\t", index=False)
        return queue
