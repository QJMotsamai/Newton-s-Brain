# Agent Instructions: Newton Engine

When this repository is open in an agent session, follow `PROTOCOL.md` for all math, science, logic, and discovery work. Role prompts for each step of the loop are in `agents/`.

The engine verifies math, units, logic, simulations, and formulas against data. It does not establish physical truth.

## Bootstrap (if the MCP tools are not connected)

1. Install in editable mode: `pip install -e ".[api,dev]"`
2. Use the `newton` CLI as the execution engine. `python -m newton_engine.cli` works too.

| Task | Command |
|---|---|
| Algebra equivalence | `newton math --op equivalent --expr "(x+1)**2" --target "x**2+2*x+1"` |
| Unit check | `newton dims --vars '{"F":"M*L*T^-2","m":"M","a":"L*T^-2"}' --eq "F = m * a"` |
| Proof | `newton logic --vars '{"x":"int"}' --premises '["x > 5"]' --claim "x > 2"` |
| Counterexample search | `newton fuzz --vars '{"x":"float"}' --premises '["x > 0"]' --claim "x**2 >= x"` |
| 1D law fit | `newton law --x '[1,2,3,4]' --y '[100,25,11.1111111,6.25]'` |
| Multivariable law fit | `newton law-nd --features '{"m1":[1,2,3,4,5],"m2":[2,3,1,5,2],"r":[1,2,1,2,3]}' --target '[2,1.5,3,5,1.1111111111]'` |
| Search formulas over data | `newton search --features '{"x":[...]}' --target '[...]' --max-size 5` |
| Test your own formulas | `newton candidates --candidates '["m1*m2/r**2"]' --features '{...}' --target '[...]' --units '{...}' --target-units 'M^2*L^-2'` (add `--log` to record in the ledger) |
| Check a conserved quantity | `newton invariants check --trajectory '{"x":[...],"v":[...]}' --candidates '["x**2+v**2"]'` |
| Find conserved combinations | `newton invariants find --trajectory '{"x":[...],"v":[...]}' --max-terms 2` |
| Simulation | `newton sim --code "print(sum(range(101)))"` |
| Falsification plan | `newton critic --claim "..." --domain physics` |
| Any registry tool | `newton call <tool> --args '{...}'` |
| Ledger | `newton ledger list` / `newton ledger log --title ... --claim ...` / `newton ledger update --id ... --status falsified --note ...` / `newton ledger tree` / `newton ledger survivors` |

## Other models and runners

- Any MCP client: run `newton-engine`.
- Any OpenAI-compatible endpoint or Anthropic: `newton-agent --preset <name> --model <model> --prompt "..."` (see README).
- No tools at all: give the model `newton_bundle.py` and have it run `python newton_bundle.py`.

## Rules

- Do not do non-trivial math, unit checks, proofs, or formula fitting mentally. Run them through the CLI or MCP tools and quote the output.
- Do not invent tool output. Report errors as they are.
- Record every hypothesis in the ledger, including the ones that fail.
- A formula that survives holdout testing is a hypothesis. Test it on new data before calling it a law.
- If `search_formulas` returns `truncated: true`, the search was not exhaustive. Say so.
- If you cannot run anything, label your results `[UNVERIFIED - REQUIRES EXECUTION]`.
