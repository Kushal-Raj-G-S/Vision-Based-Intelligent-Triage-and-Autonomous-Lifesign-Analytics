# Era 27 — the live triage crew's empty-response bug, fixed

2026-11-16. `agents/llm_pool.py` / `agents/crew.py` / ARIA chat (`web/routes.py`) had the exact same bug that
Era 26's isolated POC-LLM pool found and fixed in its own, separate pool: `nvidia/nemotron-3.5-lightning-30b-a3b`
is a reasoning model and, without being told not to, spends its whole token budget on hidden chain-of-thought
and returns an **empty** visible answer. This is the `''` response the live crew kept producing — never raised
as an error, so a live session just looked like the narrative was stuck retrying for no reason (observed:
`[CREW] ... Error executing listener call_llm_and_parse: Invalid response from LLM call - None or empty` x3,
~70-90s of retries before falling back to deterministic text).

## Fix

`chat_template_kwargs: {"thinking": false}` in the NVIDIA NIM request body. Reproduced directly against the
live key before touching any code: `LLM(model="nvidia/nemotron-3.5-lightning-30b-a3b", max_tokens=500).call(...)`
-> `''`; with `additional_params={"extra_body": {"chat_template_kwargs": {"thinking": False}}}` -> real text.

- **`agents/llm_pool.py`**: `CANDIDATES` is now `(model, tier, extra_body_or_None)` 3-tuples; added
  `extra_body_for(model)`. `_probe_one` applies the extra body when probing, so the live/dead ranking reflects
  the FIXED behaviour, not the broken one.
- **`agents/crew.py::_worker()`**: passes `additional_params={"extra_body": extra}` to CrewAI's `LLM` for any
  candidate that needs it — verified CrewAI forwards `additional_params` as-is into the params dict litellm
  receives.
- **`web/routes.py` (ARIA chat)**: uses a DIFFERENT client (`ChatNVIDIA` from `langchain_nvidia_ai_endpoints`,
  not CrewAI's `LLM`), which takes `chat_template_kwargs` as a direct constructor kwarg instead (it auto-forwards
  it into `model_kwargs` with a one-line warning — verified it still works). **This call site also had a separate,
  real bug**: `[m for m, _ in llm_pool.CANDIDATES[:4]]` unpacked the old 2-tuple shape — changing `CANDIDATES` to
  3-tuples without touching this line would have crashed the chat's cold-start fallback path the first time
  `llm_pool.ranked()` returned nothing. Fixed alongside the real one.

## Verified

- Reproduced the bug and the fix directly against the live `NVIDIA_API_KEY`, both for CrewAI's `LLM` and for
  `ChatNVIDIA` independently.
- Full pool probe with the fix in place: `nemotron-3.5-lightning-30b-a3b` now probes alive and ranks FIRST
  (tier 1, since the tier-0 candidates are currently all dead on this key) — previously it would have been
  marked dead the instant it returned empty.
- **One real end-to-end triage crew run** (`build_triage_crew().kickoff(...)`, realistic vitals, real deterministic
  assessment + grounding context): finished in **34.6 s** with a real narrative, where this model alone used to
  cost 70-90+ s of empty-response retries before falling back to deterministic text.
- The LLM's restated `priority_score` in that run (`"0"`) did NOT match the deterministic engine's real value
  (`14`) — expected and unrelated to this fix; see the "one rule that matters most" at the top of `CLAUDE.md` and
  Era 8's 6.2% narration-faithfulness figure. Nothing in the app uses the LLM's restated numbers for real
  triage decisions.
- Did NOT re-run the full 8-scenario `scripts/evaluate_agent_reliability.py` suite — out of scope for this fix,
  since it tests narration faithfulness against the deterministic engine, which this change does not touch; one
  real crew run was enough to confirm the actual empty-response failure mode is gone.
