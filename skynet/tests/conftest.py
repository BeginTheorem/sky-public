"""Keep the gate's suite verdict about the code, not the operator's deployment.

The service exports SKYNET_SESSION_NAMING=1 and PARTICLE_ENABLED=false. Both
switches change the code under test, so inheriting them turns a code verdict
into an environment verdict: on an untouched tree the suite fails 14 tests
(measured 2026-12-18, tests/test_reactor.py + test_run_split.py +
test_plan_tool.py). The gate's suite stage inherits the deployment environment
because ``GATE_SUITE_ENV_EXCLUSIONS`` lives in the harness, which a proposal
cannot change, so the exclusions cannot be widened from here. Unsetting them
before collection restores the code-only verdict the gate is supposed to make.

The deployment paths are dropped for a second, sharper reason (measured
2026-12-23): the live service exports SKYNET_STATE and SKYNET_WORKTREE_ROOT, so
tests that construct SelfImprovementManager without an explicit state_dir wrote
fixture proposals into ~/.skynet/state/self-improvement-proposals.json and
fixture events into the live runtime.jsonl while the real reactor was running.
Every SKYNET_* variable is operator configuration, never part of the code under
test; tests that need one set it explicitly with patch.dict. Provider flags the
harness already excludes are stripped here too for direct `pytest` runs.
"""

import os

for _leaked in (
    [name for name in os.environ if name.startswith("SKYNET_")]
    + ["PARTICLE_ENABLED", "NVIDIA_ENABLED", "DEEPSEEK_ENABLED", "OLLAMA_ENABLED"]
):
    os.environ.pop(_leaked, None)
