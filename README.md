# newton-engine

Newton Engine is a discovery and verification toolkit for LLM agents. The model proposes hypotheses, formulas, and laws. The engine searches for formulas in your data, tests proposed formulas on held-out rows, checks units and logic, and keeps a ledger of every hypothesis, including the failed ones.

It works with any model or agent that can call a tool, or run a shell command, or read a file. It has no vendor dependency: MCP clients, the `newton` CLI, an HTTP API, a single stdlib-only file, and plain instruction files for coding agents.

## Attach it to a chat

Chats differ: some can clone a repo, some can connect an MCP server, and some can only run an attached file. **See [ATTACH.md](ATTACH.md)** for the route that matches your chat, with paste-in prompts.

## What it does, and what it does not

**It verifies:** algebraic identities (SymPy), unit consistency (SI dimensional analysis), logical claims (Z3), counterexamples (fuzzing), simulation output (subprocess run), and empirical formulas against held-out data.

**It does not establish physical truth.** A formula that fits your data and survives held-out rows is a hypothesis. Only a prediction on new data, or an experiment, can test it against the world.

**The loop:**

1. You (or the model) propose candidate formulas and name every variable. The engine cannot invent variables.
2. `evaluate_candidate_formulas` tests each proposal: syntax, units, data domain, held-out fit, domain probing.
3. `search_formulas` enumerates formulas over the features you supplied and ranks those that generalise.
4. `check_invariants` / `discover_invariants` look for quantities that stay constant along a trajectory (for example, energy).
5. Survivors and failures go into the ledger. Failures are kept. A survivor is a hypothesis until it is tested on new data.

## Status vocabulary

Every tool result uses these labels. None of them is a proof on its own.

| Status | Returned by | Meaning | What it does NOT establish |
|---|---|---|---|
| `verified` | `check_logic`, `verify_math`, ledger | Proved by Z3 or exact SymPy under the stated encoding | That the encoding matches your intent |
| `consistent` | `check_dimensions`, `check_logic` | Units match on both sides; or premises are consistent | That the equation is correct (necessary, not sufficient) |
| `survived_fuzzing` | `fuzz_logic` | No counterexample among N sampled inputs | Anything about unsampled inputs |
| `survived_testing` | `evaluate_candidate_formulas`, `search_formulas` | Held-out rows fit (R² ≥ 0.99) and units match, if supplied | That it is a law; test on new data |
| `fitted` | `discover_law`, `discover_law_nd`, `search_formulas` | Best empirical fit, ranked by BIC | That it is a law |
| `found` / `conserved` | `discover_invariants`, `check_invariants` | Combination or expression is constant on this trajectory | That it holds for other initial conditions |
| `no_generalizing_formula` / `none_found` | `search_formulas`, `discover_invariants` | Nothing in the searched space met the threshold | That no formula exists outside the search space |
| `falsified` / `not_conserved` | most checks | A counterexample, unit mismatch, or failed holdout | Anything beyond the stated failure |
| `inconclusive` / `unknown` / `timeout` | fuzz, Z3, search | The check could not decide | Either way |
| `error` / `rejected` | any | Unsafe or malformed input | The truth of the claim |

## Quick start

```bash
pip install -e ".[api,dev]"

newton math --op equivalent --expr "(x+1)**2" --target "x**2+2*x+1"
newton dims --vars '{"F":"M*L*T^-2","m":"M","a":"L*T^-2"}' --eq "F = m * a"
newton logic --vars '{"x":"int"}' --premises '["x > 5"]' --claim "x > 2"
newton fuzz --vars '{"x":"float"}' --premises '["x > 0"]' --claim "x**2 >= x"
newton law --x '[1,2,3,4]' --y '[100,25,11.1111111,6.25]'
newton law-nd --features '{"m1":[1,2,3,4,5],"m2":[2,3,1,5,2],"r":[1,2,1,2,3]}' --target '[2,1.5,3,5,1.1111111111]'
newton search --features '{"x":[1,2,3,4,5,6,7,8]}' --target '[100,25,11.1111111,6.25,4,2.7777778,2.0408163,1.5625]' --max-size 5
newton candidates --candidates '["m1*m2/r**2","m1*m2/r"]' --features '{"m1":[1,2,3,4,5,2,3,1,4],"m2":[2,3,1,5,2,1,4,2,3],"r":[1,2,1,2,3,1,2,3,1]}' --target '[2,1.5,3,5,1.1111111111,2,3,0.2222222222,12]' --units '{"m1":"M","m2":"M","r":"L"}' --target-units 'M^2*L^-2'
newton invariants check --trajectory '{"x":[1,0.8,0.6,0,-0.6,-0.8,-1,-0.8],"v":[0,0.6,0.8,1,0.8,0.6,0,-0.6]}' --candidates '["x**2+v**2","x"]'
newton invariants find --trajectory '{"x":[1,0.8,0.6,0,-0.6,-0.8,-1,-0.8],"v":[0,0.6,0.8,1,0.8,0.6,0,-0.6]}' --max-terms 2
newton sim --code "print(sum(range(101)))"
newton critic --claim "F = m*v + t" --domain physics
newton ledger list
newton ledger tree
newton ledger survivors
newton call check_dimensions --args '{"variables":{"F":"M*L*T^-2","m":"M","a":"L*T^-2"},"equation":"F = m*a"}'

pytest
```

The `newton` CLI prints JSON and exits 1 only when a result has `status: "error"`. A falsified claim is a valid result and exits 0. `newton call <tool> --args '{...}'` runs any tool in the registry by its name.

The `candidates` example data is exact: every target value equals m1·m2/r² for its row (for example, row 5 gives 5·2/3² = 1.111).

## Use it with any model

Pick the route that matches your tool. None of them depends on one vendor.

| Your setup | Route | Command or file |
|---|---|---|
| Any model in an MCP client (Claude Desktop, Cursor, Windsurf, and others) | MCP server | `newton-engine` |
| Any OpenAI-compatible API: OpenAI, xAI Grok, DeepSeek, Qwen, Groq, Ollama, LM Studio, vLLM, Gemini's compatibility endpoint | Built-in runner | `newton-agent --preset xai --model <model> --prompt "..."` |
| Anthropic Claude API | Built-in runner | `newton-agent --preset anthropic --model <model> --prompt "..."` |
| Any agent framework or script | HTTP API or CLI | `newton_engine.api_server:app`, or `newton call <tool> --args '{...}'` |
| A chat with a Python sandbox and no tools | Single file | `newton_bundle.py` |
| A coding agent with a terminal | CLI and instruction files | `AGENTS.md`, `newton` |

The runner needs `NEWTON_LLM_API_KEY` (not needed for local endpoints such as Ollama) and `NEWTON_LLM_MODEL` or `--model`. It uses only the standard library. Presets are in `src/newton_engine/llm_runner.py`. Base URLs come from each provider's documentation. Check them before you rely on one.

What is tested: the runner's tool-calling loop, both wire formats, and the CLI, against local mock servers that follow the OpenAI and Anthropic formats. What is not tested: a live call to any real provider from this repo. Run one with your own key to confirm it.

## Ways to use it

| Mode | Entry point | Best for |
|---|---|---|
| MCP server | `newton-engine` (stdio, or `--transport streamable-http`) | Claude Desktop, Cursor, Windsurf, any MCP client |
| CLI | `newton` / `python -m newton_engine.cli` | Coding agents with a terminal (Claude Code, Codex, Gemini CLI) |
| Single file | `newton_bundle.py` (stdlib only) | Web chats with a Python sandbox (ChatGPT, Claude, Gemini, Grok, DeepSeek, Qwen, Llama) |
| HTTP API | `newton_engine.api_server:app` (uvicorn) | Custom GPT Actions, remote agents, any HTTP client |

Agent instruction files (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `.windsurfrules`, `.github/copilot-instructions.md`, `llms.txt`) all point to `PROTOCOL.md`, the single source of truth for the discovery loop. Role prompts for the multi-step loop are in `agents/`.

## Tools

One registry (`RAW_TOOL_SPECS` in `universal_adapter.py`) defines every tool. The MCP server, the adapter schemas (OpenAI-style and Gemini), and the dispatcher all come from it. `tests/test_registry.py` checks that the API routes, MCP tools, and handlers cover the same set.

| Tool | Purpose |
|---|---|
| `verify_math` | SymPy: simplify, evaluate, equivalent, solve, diff, integrate |
| `check_dimensions` | Unit consistency using SI base dimensions |
| `check_logic` | Z3 proof of a claim from premises, or a counterexample |
| `fuzz_logic` | Edge-case and random counterexample search (falsifies only) |
| `discover_law` | 1D fits (constant, linear, quadratic, power, exponential), ranked by BIC |
| `discover_law_nd` | Multivariable linear and power-law fits, exponents snapped to simple values |
| `search_formulas` | Formula search over your features, with unit pruning and held-out validation |
| `evaluate_candidate_formulas` | Tests formulas you propose: syntax, units, domain, held-out fit, domain probing |
| `check_invariants` | Is each candidate expression constant along a trajectory? |
| `discover_invariants` | Linear combinations of basis terms that are constant along a trajectory |
| `run_simulation` | Runs Python simulation code in a subprocess (see Security) |
| `adversarial_audit_plan` | Falsification checklist for a claim (CLI: `newton critic`) |
| `log_hypothesis` | Add a hypothesis to the ledger, optionally under a `parent_id` |
| `update_hypothesis` | Change a hypothesis status with an evidence note |
| `get_discovery_ledger` | Flat list of all hypotheses with counts |
| `get_hypothesis_tree` | Ledger nested by `parent_id`; rivals are siblings |
| `get_surviving_paths` | Root-to-hypothesis chains for every surviving hypothesis, with ancestors' statuses |

HTTP routes for the same tools are listed in `PROTOCOL.md`, section 6.

## Formula discovery: scope and limits

Discovery is a search over a fixed grammar, not open-ended invention. Read these limits before quoting a result.

**What is searched**

- Only the features (variables) you pass in. The engine never adds a variable.
- Constants `1`, `2`, `3`, `0.5`. The bundle searches `1`, `2`, `0.5`.
- Operators: `+` and `-` (only between terms with the same units, when units are given), `*`, `/`, powers with a constant exponent from the constant set, `sqrt`, and `log`/`exp` applied to dimensionless terms.
- Each formula is fitted with a free scale and offset (`y ≈ a·f(x) + b`).

**How a result is judged**

- Rows are split 70% training and 30% holdout with a fixed permutation (seed 0). A formula must reach R² ≥ 0.99 on the holdout, not only on training rows.
- Survivors are ranked by BIC. The best formula is not the only valid one; read the top candidates.
- With `units` and `target_units`, formulas whose units do not match are pruned or falsified before fitting.
- A domain probe evaluates each formula on a grid including 0, ±1, 2, 0.5, 1e-6, 1e6, and −1e3. It reports the fraction of points where the formula is undefined. A formula is valid only where it is defined.

**Budgets (main package)**

- At most 6 features (`MAX_FEATURES`).
- `max_size` from 1 to 7 counts nodes; `m1*m2/r**2` has size 7. Default 5.
- `time_limit` default 30 s; `max_nodes` default 200,000.
- If a budget runs out, the result has `truncated: true`. A truncated search is **not** exhaustive. Raise the budget or narrow the features before claiming there is no formula.

**Bundle (`newton_bundle.py`)**: stdlib only. `max_size` up to 5, node cap 50,000, no units, no ledger, validation on every third row.

**Invariants**

- `check_invariants` tests the expressions you propose, with a relative drift tolerance (default 1e-6).
- `discover_invariants` searches linear combinations of basis terms (default: each variable, its square, pairwise products; constant variables are reported and excluded). A result is constant on the trajectory you gave. It is not a conservation law until it holds for other initial conditions.
- Numerical integrator error appears as drift. Set `tol` (or `rel_tol`) to match the integrator.

## Hypothesis ledger

- Stored as JSON at `NEWTON_LEDGER` (default `~/.newton/ledger.json`). Writes are atomic. History is append-only: a status change adds to `history`, and nothing is deleted.
- Statuses: `proposed`, `verified`, `survived_testing`, `falsified`.
- Each hypothesis may have a `parent_id`. The tree view nests children under parents, and competing hypotheses appear as siblings. `surviving_paths` returns every root-to-leaf chain that ends in a surviving hypothesis, and it keeps falsified ancestors in the chain so the reasoning stays visible.
- The ledger is a local file. It is not safe for concurrent writes from several processes.

## Security

- Expressions are checked against a whitelist before evaluation. Attribute access, dunder names, brackets, and quotes are rejected. This is a guard, **not** a sandbox.
- `run_simulation` blocks obvious escape routes (imports of `os`, `subprocess`, `socket`, `open(...)`, and so on) and enforces a timeout and CPU limit. A determined attacker can still find ways around a regex blocklist. **Do not expose simulation to untrusted users. Run the server on an isolated host with no access to anything you care about.**
- The HTTP API fails closed: it returns 503 unless `NEWTON_API_KEY` is set, and requires that key in `X-API-Key`. `/health` is open.
- The simulation endpoint is off by default. Enable it with `NEWTON_ENABLE_SIMULATION=1` only on an isolated host with no network access.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `NEWTON_LEDGER` | `~/.newton/ledger.json` | Path to the hypothesis ledger |
| `NEWTON_PROTOCOL_PATH` | auto-detected | Location of `PROTOCOL.md` for the MCP resource |
| `NEWTON_API_KEY` | unset (API refuses requests) | API key for the HTTP server |
| `NEWTON_ENABLE_SIMULATION` | `0` | Enables `/run_simulation` in the API |

## Limitations

- Z3 can return `unknown` on hard nonlinear problems. Fuzzing can miss counterexamples that sampling never hits.
- Formula search covers only the grammar above. If the true law needs a variable you did not supply, or an operator outside the grammar, the search cannot find it.
- Truncated searches are not exhaustive.
- A formula that survives holdout rows of one dataset can still fail on other data. Test on new data before relying on it.
- Physical truth needs experiments. The engine can say a claim is mathematically consistent and name the test that would confirm or kill it.
- The `[VERIFIED]`-style tags in `PROTOCOL.md` are a prompting convention. The engine does not enforce them; the agent is responsible for applying them honestly.
- Literature novelty is not checked by the engine.

## Development

```bash
pip install -e ".[api,dev]"
pytest -q
python newton_bundle.py --selftest
```

Verification status: the test suite, the README commands, the MCP server (stdio, streamable HTTP, and SSE), the attach routes, and the HTTP API were run in a development sandbox. `examples/gemini_agent.py` has NOT been run against the live Gemini API. Live calls to other model providers have not been run either.

The `mcp` dependency is pinned to `>=1.9,<2` because the FastMCP API used here is version 1.x. Version 2 renamed it.

## Roadmap

- Literature novelty check as a tool (requires a search connector)
- Held-out validation split in `discover_law_nd`
- Property-based tests for the fuzzer
- Versioned ledger schema with migrations

## License

MIT. See `LICENSE`.
