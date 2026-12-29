"""Adversarial falsification checklists. Generates the attack plan; it does not run it."""

from __future__ import annotations

from typing import Any, Optional

GENERIC_CHECKS = [
    "Restate the claim as a precise, testable statement.",
    "Test boundary inputs: 0, negatives, very large and very small values, non-integers.",
    "Search for a counterexample. If none is found, report 'none found in N tests', never 'proved'.",
    "Check whether the result is already known (literature search) before calling it new.",
    "List what must be true for the claim to hold. Mark each item as checked or assumed.",
]

DOMAIN_CHECKS: dict[str, list[str]] = {
    "physics": [
        "Run check_dimensions on every equation. A unit mismatch falsifies it.",
        "Check limiting cases (zero, very large, very small inputs) against known physics.",
        "Check conservation laws and symmetries the claim should respect.",
        "Find a known limit where the claim must reduce to an accepted result, and check it.",
    ],
    "math": [
        "Verify identities with verify_math (equivalent or simplify).",
        "Run fuzz_logic on the claim with edge inputs (0, ±1, negatives, extremes).",
        "Attempt a formal proof with check_logic and record any counterexample it finds.",
        "Look for hidden division by zero or domain restrictions (sqrt, log, division).",
    ],
    "logic": [
        "Run check_logic. Check that the premises are consistent, or the result is vacuous.",
        "Rewrite the claim in the formal encoding and confirm the encoding matches the intent.",
    ],
    "simulation": [
        "Re-run with several random seeds and report the variance.",
        "Vary the simulation size and check convergence.",
        "Unit-test the rule itself separately from the simulation loop.",
    ],
    "empirical": [
        "State the experiment and the outcome that would falsify the claim before running it.",
        "Hold out data that was not used to fit the formula.",
        "Check for confounders, measurement error, and selection effects.",
    ],
}


def generate_falsification_checklist(
    claim: str,
    domain: Optional[str] = None,
    assumptions: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Build a checklist of attacks for a claim, tailored by domain and assumptions."""
    if not isinstance(claim, str) or not claim.strip():
        return {"status": "error", "message": "claim must be a non-empty string"}
    dom = (domain or "general").strip().lower()
    items: list[str] = []
    for i, assumption in enumerate(assumptions or [], start=1):
        items.append(f"Assumption {i} ('{assumption}'): describe what you would observe if it were false, then test that case.")
    items.extend(GENERIC_CHECKS)
    items.extend(DOMAIN_CHECKS.get(dom, []))
    return {
        "status": "ok",
        "claim": claim,
        "domain": dom,
        "checklist": items,
        "falsifier": "Before testing, write the single observation that would make you abandon this claim.",
    }
