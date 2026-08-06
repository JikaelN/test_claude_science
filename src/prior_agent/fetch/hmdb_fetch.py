"""Targeted extraction of full HMDB records for a set of accessions.

The vendored ``mediums.exchange_evidence`` parser summarises HMDB into per-model
counts. The registry needs the *individual* records — one concentration is one
claim — so this module does a single streaming ``iterparse`` pass over the
(~6.5 GB) HMDB XML, keeping only the accessions we asked for, and writes one
compact JSON payload per metabolite into the cache.

One pass over the whole file regardless of how many accessions are requested;
elements are cleared as we go so memory stays flat. Run it once per cohort.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Mapping

from prior_agent.providers.base import ResponseCache

NS = "{http://www.hmdb.ca}"


def _text(elem: ET.Element | None, tag: str) -> str:
    if elem is None:
        return ""
    child = elem.find(NS + tag)
    return (child.text or "").strip() if child is not None and child.text else ""


def _concentrations(elem: ET.Element | None, patient: bool) -> list[dict[str, Any]]:
    if elem is None:
        return []
    age_tag = "patient_age" if patient else "subject_age"
    sex_tag = "patient_sex" if patient else "subject_sex"
    out = []
    for conc in elem.findall(NS + "concentration"):
        refs = conc.find(NS + "references")
        pmids = []
        if refs is not None:
            pmids = [_text(r, "pubmed_id") for r in refs.findall(NS + "reference") if _text(r, "pubmed_id")]
        out.append({
            "biospecimen": _text(conc, "biospecimen"),
            "value": _text(conc, "concentration_value"),
            "units": _text(conc, "concentration_units"),
            "age": _text(conc, age_tag),
            "sex": _text(conc, sex_tag),
            "condition": _text(conc, "patient_information") or _text(conc, "subject_condition"),
            "comment": _text(conc, "comment"),
            "pmids": pmids,
        })
    return out


def _diseases(elem: ET.Element | None) -> list[dict[str, Any]]:
    if elem is None:
        return []
    out = []
    for dis in elem.findall(NS + "disease"):
        refs = dis.find(NS + "references")
        pmids = []
        if refs is not None:
            pmids = [_text(r, "pubmed_id") for r in refs.findall(NS + "reference") if _text(r, "pubmed_id")]
        out.append({"name": _text(dis, "name"), "omim_id": _text(dis, "omim_id"), "pmids": pmids})
    return out


def _proteins(elem: ET.Element | None) -> list[dict[str, str]]:
    if elem is None:
        return []
    return [{
        "protein_accession": _text(p, "protein_accession"),
        "name": _text(p, "name"),
        "uniprot_id": _text(p, "uniprot_id"),
        "gene_name": _text(p, "gene_name"),
        "protein_type": _text(p, "protein_type"),
    } for p in elem.findall(NS + "protein")]


def _locations(bio: ET.Element | None, tag: str) -> list[str]:
    if bio is None:
        return []
    holder = bio.find(NS + tag)
    if holder is None:
        return []
    return [(c.text or "").strip() for c in list(holder) if c.text and c.text.strip()]


def parse_record(elem: ET.Element) -> dict[str, Any]:
    """Extract the registry-relevant slice of one <metabolite> element."""
    bio = elem.find(NS + "biological_properties")
    return {
        "accession": _text(elem, "accession"),
        "name": _text(elem, "name"),
        "status": _text(elem, "status"),
        "inchikey": _text(elem, "inchikey"),
        "biospecimen_locations": _locations(bio, "biospecimen_locations"),
        "tissue_locations": _locations(bio, "tissue_locations"),
        "cellular_locations": _locations(bio, "cellular_locations"),
        "normal_concentrations": _concentrations(elem.find(NS + "normal_concentrations"), patient=False),
        "abnormal_concentrations": _concentrations(elem.find(NS + "abnormal_concentrations"), patient=True),
        "diseases": _diseases(elem.find(NS + "diseases")),
        "protein_associations": _proteins(elem.find(NS + "protein_associations")),
    }


def fetch_hmdb_records(
    xml_path: str | Path,
    accession_to_metabolite: Mapping[str, str],
    cache: ResponseCache,
    *,
    progress_every: int = 50000,
) -> dict[str, int]:
    """Single streaming pass; cache the full record for each wanted accession.

    ``accession_to_metabolite`` maps HMDB accession (primary or secondary) to the
    internal metabolite id under which to cache the record. Metabolites whose
    accession is not found in the file get an explicit ``{"found": False}`` payload
    so the provider can emit ``not_found`` rather than ``not_queried``.
    """
    wanted = {a.strip(): m for a, m in accession_to_metabolite.items() if a.strip()}
    # normalise HMDB accession zero-padding: HMDB00001 <-> HMDB0000001
    def variants(acc: str) -> set[str]:
        acc = acc.strip().upper()
        out = {acc}
        digits = acc.replace("HMDB", "")
        if digits.isdigit():
            n = int(digits)
            out.add(f"HMDB{n:07d}")
            out.add(f"HMDB{n:05d}")
        return out
    lookup: dict[str, str] = {}
    for acc, mid in wanted.items():
        for v in variants(acc):
            lookup[v] = mid

    found: dict[str, dict[str, Any]] = {}
    scanned = 0
    for _ev, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != NS + "metabolite":
            continue
        scanned += 1
        accs = {(_text(elem, "accession")).upper()}
        sec = elem.find(NS + "secondary_accessions")
        if sec is not None:
            accs |= {(c.text or "").strip().upper() for c in list(sec) if c.text}
        hit_mid = next((lookup[a] for a in accs if a in lookup), None)
        if hit_mid is not None and hit_mid not in found:
            rec = parse_record(elem)
            rec["found"] = True
            found[hit_mid] = rec
            cache.put("hmdb", hit_mid, rec,
                      url=f"https://hmdb.ca/metabolites/{rec['accession']}")
        elem.clear()
        if progress_every and scanned % progress_every == 0:
            print(f"  [hmdb] scanned={scanned} matched={len(found)}", flush=True)

    for acc, mid in wanted.items():
        if mid not in found:
            cache.put("hmdb", mid, {"found": False, "requested_accession": acc}, url="")

    return {"scanned": scanned, "matched": len(found), "requested": len(wanted)}
