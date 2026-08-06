"""Populate the response cache for the chemistry providers.

Network/MCP access is confined here, separate from parsing. Call these from the
`repl` tool (MCP lives there); the providers then read the cache offline. Each
function is a pure "fetch and cache" step so a rebuild from a pinned cache is
deterministic and tests never hit the network.

The registry is passed as a dict of MCP callables so this module has no hard
dependency on the host runtime and can be driven from a test with fakes.
"""

from __future__ import annotations

from typing import Any, Callable

from prior_agent.providers.base import MetaboliteTask, ResponseCache

McpCall = Callable[..., Any]


def _clean_cid(value: str) -> int | None:
    text = str(value).strip().upper().replace("CID", "")
    return int(text) if text.isdigit() else None


def fetch_identity_and_properties(
    task: MetaboliteTask,
    cache: ResponseCache,
    mcp: McpCall,
) -> dict[str, str]:
    """Resolve identity + properties for one metabolite and cache the payloads.

    Resolution order: known PubChem CID > InChIKey > ChEBI id > name. Whatever
    resolves a CID also yields the property record used by MolecularPropertyProvider.
    Returns a small status dict for logging.
    """
    status: dict[str, str] = {}
    cid: int | None = None
    properties: dict[str, Any] | None = None

    # 1. explicit CID from the worklist
    for raw in task.pubchem_ids:
        cid = _clean_cid(raw)
        if cid:
            break

    # 2. InChIKey -> CID
    if cid is None and task.inchikey:
        try:
            hit = mcp("chemistry", "pubchem_search_compounds",
                      query=task.inchikey, namespace="inchikey", with_properties=True)
            if hit.get("cids"):
                cid = int(hit["cids"][0])
                props = hit.get("properties") or []
                properties = props[0] if props else None
            status["inchikey_lookup"] = "hit" if cid else "miss"
        except Exception as exc:  # noqa: BLE001
            status["inchikey_lookup"] = f"error:{type(exc).__name__}"

    # 3. name -> CID (last resort; recorded as lower-confidence upstream)
    if cid is None and task.name:
        try:
            hit = mcp("chemistry", "pubchem_search_compounds",
                      query=task.name, namespace="name", with_properties=True, max_cids=1)
            if hit.get("cids"):
                cid = int(hit["cids"][0])
                props = hit.get("properties") or []
                properties = props[0] if props else None
            status["name_lookup"] = "hit" if cid else "miss"
        except Exception as exc:  # noqa: BLE001
            status["name_lookup"] = f"error:{type(exc).__name__}"

    if cid is not None and properties is None:
        try:
            rec = mcp("chemistry", "pubchem_get_compounds", cids=[cid])
            recs = rec.get("records") or []
            properties = recs[0] if recs else None
        except Exception as exc:  # noqa: BLE001
            status["properties"] = f"error:{type(exc).__name__}"

    if cid is not None:
        ik = str((properties or {}).get("InChIKey", "")) if properties else ""
        cache.put("pubchem_identity", task.metabolite_id_internal,
                  {"cid": cid, "inchikey": ik},
                  url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}")
        if properties:
            cache.put("pubchem_properties", task.metabolite_id_internal,
                      {"cid": cid, "properties": properties},
                      url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}")
        status["cid"] = str(cid)

    # ChEBI identity + roles
    chebi_id = task.chebi_ids[0] if task.chebi_ids else ""
    if chebi_id:
        try:
            ent = mcp("chemistry", "chebi_get_entity", chebi_id=chebi_id)
            cache.put("chebi_identity", task.metabolite_id_internal,
                      {"chebi_accession": ent.get("chebi_accession"),
                       "inchikey": ent.get("inchikey", "")},
                      url=f"https://www.ebi.ac.uk/chebi/searchId.do?chebiId={chebi_id}")
            onto = mcp("chemistry", "chebi_get_ontology",
                       chebi_id=chebi_id, relation_type="has role", max_relations=100)
            roles = [r.get("final_name") for r in onto.get("outgoing_relations", [])
                     if r.get("relation_type") == "has role"]
            cache.put("chebi_roles", task.metabolite_id_internal,
                      {"chebi_accession": ent.get("chebi_accession"), "roles": roles},
                      url=f"https://www.ebi.ac.uk/chebi/searchId.do?chebiId={chebi_id}")
            status["chebi"] = f"roles={len(roles)}"
        except Exception as exc:  # noqa: BLE001
            status["chebi"] = f"error:{type(exc).__name__}"

    return status


def fetch_safety(task: MetaboliteTask, cache: ResponseCache, mcp: McpCall) -> str:
    """Cache the PubChem GHS record. Needs a CID already resolved by identity."""
    ident = cache.get("pubchem_identity", task.metabolite_id_internal)
    cid = None
    if ident:
        cid = ident.get("payload", {}).get("cid")
    if cid is None:
        for raw in task.pubchem_ids:
            cid = _clean_cid(raw)
            if cid:
                break
    if cid is None:
        cache.put("pubchem_safety", task.metabolite_id_internal, {"ghs": None}, url="")
        return "no_cid"
    try:
        ghs = mcp("chemistry", "pubchem_get_safety", cid=int(cid))
        cache.put("pubchem_safety", task.metabolite_id_internal,
                  {"cid": cid, "ghs": ghs.get("ghs")},
                  url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}#section=Safety-and-Hazards")
        return "found" if ghs.get("ghs") else "no_ghs"
    except Exception as exc:  # noqa: BLE001
        return f"error:{type(exc).__name__}"
