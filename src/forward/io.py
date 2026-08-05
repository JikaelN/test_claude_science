"""SBML loading helpers for forward simulations."""

from __future__ import annotations

from contextlib import contextmanager
import logging
from pathlib import Path

import cobra
import libsbml
from cobra import Configuration
from cobra.io import read_sbml_model
from cobra.io import sbml as cobra_sbml


DEFAULT_SOLVER = "gurobi"
FALLBACK_SOLVER = "glpk"
_COBRA_MODEL_LOGGER = logging.getLogger("cobra.core.model")


class _UnsupportedToleranceLogFilter(logging.Filter):
    """Hide COBRA tolerance noise emitted by temporary GLPK model construction."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not (
            "doesn't support setting the" in message
            and "tolerance" in message
            and "solver interface" in message
        )


def is_gurobi_license_error(exc: Exception) -> bool:
    """Return True for common unusable Gurobi environments.

    Gurobi WLS/token licenses may fail before any optimization when the machine
    cannot reach the token service. Treat those like local license failures so
    default runs can still fall back to GLPK.
    """
    message = str(exc).lower()
    return (
        "model too large for size-limited license" in message
        or "hostid mismatch" in message
        or "license" in message
        or "token.gurobi.com" in message
        or "could not resolve host" in message
        or "wlsaccessid" in message
        or "wlssecret" in message
    )


def _choose_safe_solver() -> str | None:
    available_solvers = set(cobra.util.solver.solvers)
    if FALLBACK_SOLVER in available_solvers:
        return FALLBACK_SOLVER
    if DEFAULT_SOLVER in available_solvers and len(available_solvers) > 1:
        for solver_name in sorted(available_solvers):
            if solver_name != DEFAULT_SOLVER:
                return solver_name
    if available_solvers:
        return sorted(available_solvers)[0]
    return None


@contextmanager
def temporary_solver(solver: str | object | None):
    """Temporarily override the global COBRApy default solver."""
    configuration = Configuration()
    previous_solver = configuration.solver
    if solver is not None:
        configuration.solver = solver
    try:
        yield
    finally:
        configuration.solver = previous_solver


@contextmanager
def _suppress_unsupported_tolerance_logs():
    filter_ = _UnsupportedToleranceLogFilter()
    _COBRA_MODEL_LOGGER.addFilter(filter_)
    try:
        yield
    finally:
        _COBRA_MODEL_LOGGER.removeFilter(filter_)


def _sanitize_empty_gene_product_associations(doc: libsbml.SBMLDocument) -> bool:
    """Remove empty FBC gene-product associations that confuse COBRApy."""
    model = doc.getModel()
    changed = False
    for reaction in model.getListOfReactions():
        fbc_plugin = reaction.getPlugin("fbc")
        if fbc_plugin is None:
            continue
        association = fbc_plugin.getGeneProductAssociation()
        if association is not None and association.getAssociation() is None:
            fbc_plugin.unsetGeneProductAssociation()
            changed = True
    return changed


def _read_with_safe_global_solver(model_path: Path) -> cobra.Model:
    safe_solver = _choose_safe_solver()
    with temporary_solver(safe_solver), _suppress_unsupported_tolerance_logs():
        return read_sbml_model(str(model_path))


def copy_model(model: cobra.Model) -> cobra.Model:
    """Copy a COBRA model while temporarily forcing a safe global solver."""
    safe_solver = _choose_safe_solver()
    with temporary_solver(safe_solver), _suppress_unsupported_tolerance_logs():
        return model.copy()


def load_model(model_path: str | Path) -> cobra.Model:
    """Load an SBML model with fallback sanitization for known malformed files."""
    path = Path(model_path)
    try:
        return _read_with_safe_global_solver(path)
    except cobra.io.sbml.CobraSBMLError:
        pass

    doc = libsbml.readSBMLFromFile(str(path))
    changed = _sanitize_empty_gene_product_associations(doc)
    if not changed:
        return _read_with_safe_global_solver(path)

    safe_solver = _choose_safe_solver()
    with temporary_solver(safe_solver), _suppress_unsupported_tolerance_logs():
        return cobra_sbml._sbml_to_model(doc)


def configure_solver(model: cobra.Model, requested_solver: str) -> str:
    """Configure a model solver with a safe fallback for broken Gurobi environments."""
    def _quiet_solver_output() -> None:
        try:
            model.solver.configuration.verbosity = 0
        except Exception:
            pass

    available_solvers = cobra.util.solver.solvers
    if requested_solver in available_solvers:
        try:
            model.solver = requested_solver
            _quiet_solver_output()
            return requested_solver
        except Exception as exc:
            if requested_solver == DEFAULT_SOLVER and FALLBACK_SOLVER in available_solvers:
                if is_gurobi_license_error(exc):
                    print(
                        "Requested solver 'gurobi' is installed, but the current license "
                        "is not usable in this environment. Falling back to 'glpk'."
                    )
                    model.solver = FALLBACK_SOLVER
                    _quiet_solver_output()
                    return FALLBACK_SOLVER
            raise

    if requested_solver == DEFAULT_SOLVER and FALLBACK_SOLVER in available_solvers:
        print(
            "Requested solver 'gurobi' is not available in this environment. "
            "Falling back to 'glpk'."
        )
        model.solver = FALLBACK_SOLVER
        _quiet_solver_output()
        return FALLBACK_SOLVER

    available = ", ".join(sorted(available_solvers))
    raise RuntimeError(
        f"Solver {requested_solver!r} is not available. Available solvers: {available}"
    )
