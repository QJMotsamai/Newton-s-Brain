# Gemini Agent Instructions: Newton Engine

Follow `PROTOCOL.md` and `AGENTS.md` for all reasoning, math, logic, science, and discovery tasks. Role prompts are in `agents/`.

1. If MCP tools are connected, use `verify_math`, `check_dimensions`, `check_logic`, `fuzz_logic`, `discover_law`, `discover_law_nd`, `search_formulas`, `evaluate_candidate_formulas`, `check_invariants`, `discover_invariants`, `run_simulation`, `adversarial_audit_plan`, and the ledger tools (`log_hypothesis`, `update_hypothesis`, `get_discovery_ledger`, `get_hypothesis_tree`, `get_surviving_paths`).
2. If you have only a terminal, run `pip install -e ".[api,dev]"`, then use the `newton` CLI (`newton math`, `newton dims`, `newton logic`, `newton fuzz`, `newton law-nd`, `newton search`, `newton candidates`, `newton invariants`, `newton sim`, `newton critic`, `newton ledger`, `newton call`).
3. Never compute non-trivial math, unit checks, proofs, or formula fits mentally.
4. Label each result by what it establishes: `verified`, `consistent`, `survived_fuzzing`, `survived_testing`, `fitted`, `found`, `conserved`, or `falsified`. Do not treat `survived_fuzzing`, `survived_testing`, `fitted`, or `found` as proof. A formula that survives holdout testing is a hypothesis until it predicts new data.
