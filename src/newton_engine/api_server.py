"""HTTP API for Custom GPT Actions and remote agents.

Fail-closed: every endpoint except /health needs the header X-API-Key matching NEWTON_API_KEY.
If NEWTON_API_KEY is not set, the server answers 503.
/run_simulation is disabled unless NEWTON_ENABLE_SIMULATION=1.

Run: NEWTON_API_KEY=... uvicorn newton_engine.api_server:app --host 0.0.0.0 --port 8000
OpenAPI schema: GET /openapi.json
"""

import os
import secrets
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .critic import generate_falsification_checklist
from .discovery import evaluate_candidate_formulas, search_formulas
from .invariants import check_invariants, discover_linear_invariants
from .hypothesis_tree import get_default_ledger
from .law_finder import discover_law, discover_law_nd
from .logic_checker import check_logic, fuzz_logic
from .math_verifier import check_dimensions, verify_math
from .sim_sandbox import run_simulation

app = FastAPI(
    title="Newton Engine API",
    version=__version__,
    description="Falsification tools for hypotheses: exact math, units, Z3 proofs, fuzzing, law fitting, ledger.",
)


def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("NEWTON_API_KEY")
    if not expected:
        raise HTTPException(status_code=503, detail="Server not configured: set NEWTON_API_KEY")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


AUTH = [Depends(require_key)]


class VerifyMathIn(BaseModel):
    operation: str
    expression: str
    target: Optional[str] = None
    variable: str = "x"


class CheckDimsIn(BaseModel):
    variables: dict[str, str]
    equation: str


class CheckLogicIn(BaseModel):
    variables: dict[str, str]
    premises: list[str] = []
    claim: Optional[str] = None


class FuzzIn(BaseModel):
    variables: dict[str, str]
    premises: list[str] = []
    claim: str
    trials: int = Field(2000, ge=1, le=20000)


class LawIn(BaseModel):
    x_values: list[float]
    y_values: list[float]


class LawNDIn(BaseModel):
    features: dict[str, list[float]]
    target: list[float]


class SimIn(BaseModel):
    code: str
    timeout_seconds: int = Field(10, ge=1, le=30)


class CriticIn(BaseModel):
    claim: str
    domain: Optional[str] = None
    assumptions: list[str] = []


class LogIn(BaseModel):
    title: str
    claim: str
    assumptions_questioned: list[str] = []
    risky_predictions: list[str] = []
    parent_id: Optional[str] = None


class SearchIn(BaseModel):
    features: dict[str, list[float]]
    target: list[float]
    units: Optional[dict[str, str]] = None
    target_units: Optional[str] = None
    max_size: int = Field(5, ge=1, le=7)
    time_limit: float = Field(30.0, gt=0, le=120)


class EvaluateIn(BaseModel):
    candidates: list[str]
    features: dict[str, list[float]]
    target: list[float]
    units: Optional[dict[str, str]] = None
    target_units: Optional[str] = None


class TrajectoryIn(BaseModel):
    trajectory: dict[str, list[float]]
    candidates: list[str]
    rel_tol: float = Field(1e-6, gt=0, le=1)


class DiscoverInvariantsIn(BaseModel):
    trajectory: dict[str, list[float]]
    basis: Optional[list[str]] = None
    max_terms: int = Field(3, ge=1, le=4)
    tol: float = Field(1e-5, gt=0, le=1)


class StatusIn(BaseModel):
    status: str
    evidence_note: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/verify_math", dependencies=AUTH)
def api_verify_math(body: VerifyMathIn) -> dict:
    return verify_math(body.operation, body.expression, target=body.target, variable=body.variable)


@app.post("/check_dimensions", dependencies=AUTH)
def api_check_dimensions(body: CheckDimsIn) -> dict:
    return check_dimensions(body.variables, body.equation)


@app.post("/check_logic", dependencies=AUTH)
def api_check_logic(body: CheckLogicIn) -> dict:
    return check_logic(body.variables, body.premises, body.claim)


@app.post("/fuzz_logic", dependencies=AUTH)
def api_fuzz_logic(body: FuzzIn) -> dict:
    return fuzz_logic(body.variables, body.premises, body.claim, trials=body.trials)


@app.post("/discover_law", dependencies=AUTH)
def api_discover_law(body: LawIn) -> dict:
    return discover_law(body.x_values, body.y_values)


@app.post("/discover_law_nd", dependencies=AUTH)
def api_discover_law_nd(body: LawNDIn) -> dict:
    return discover_law_nd(body.features, body.target)


@app.post("/run_simulation", dependencies=AUTH)
def api_run_simulation(body: SimIn) -> dict:
    if os.environ.get("NEWTON_ENABLE_SIMULATION") != "1":
        raise HTTPException(status_code=403, detail="simulation endpoint is disabled (set NEWTON_ENABLE_SIMULATION=1)")
    return run_simulation(body.code, timeout_seconds=body.timeout_seconds)


@app.post("/adversarial_audit_plan", dependencies=AUTH)
def api_critic(body: CriticIn) -> dict:
    return generate_falsification_checklist(body.claim, body.domain, body.assumptions)


@app.post("/search_formulas", dependencies=AUTH)
def api_search(body: SearchIn) -> dict:
    return search_formulas(body.features, body.target, units=body.units, target_units=body.target_units,
                           max_size=body.max_size, time_limit=body.time_limit)


@app.post("/evaluate_candidate_formulas", dependencies=AUTH)
def api_evaluate(body: EvaluateIn) -> dict:
    return evaluate_candidate_formulas(body.candidates, body.features, body.target,
                                       units=body.units, target_units=body.target_units)


@app.post("/check_invariants", dependencies=AUTH)
def api_check_invariants(body: TrajectoryIn) -> dict:
    return check_invariants(body.trajectory, body.candidates, rel_tol=body.rel_tol)


@app.post("/discover_invariants", dependencies=AUTH)
def api_discover_invariants(body: DiscoverInvariantsIn) -> dict:
    return discover_linear_invariants(body.trajectory, basis=body.basis, max_terms=body.max_terms, tol=body.tol)


@app.get("/ledger/tree", dependencies=AUTH)
def api_tree() -> dict:
    return get_default_ledger().get_tree()


@app.get("/ledger/survivors", dependencies=AUTH)
def api_survivors() -> dict:
    return get_default_ledger().surviving_paths()


@app.get("/ledger", dependencies=AUTH)
def api_ledger() -> dict:
    return get_default_ledger().get_ledger()


@app.post("/ledger/hypotheses", dependencies=AUTH)
def api_log(body: LogIn) -> dict:
    return get_default_ledger().log_hypothesis(
        body.title, body.claim, body.assumptions_questioned, body.risky_predictions, body.parent_id)


@app.post("/ledger/hypotheses/{hypothesis_id}/status", dependencies=AUTH)
def api_status(hypothesis_id: str, body: StatusIn) -> dict:
    return get_default_ledger().update_hypothesis(hypothesis_id, body.status, body.evidence_note)
