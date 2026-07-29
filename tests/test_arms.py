"""Loop-dynamics tests for the four arms, all offline through the mock backend.

The repair loop is where this project is most likely to be quietly wrong: an
off-by-one on the repair budget, feedback carried from the wrong round, a
repaired spec that never gets re-executed, or — worst — a loop that keeps
retrying until it stumbles onto the right answer, which would make the whole
comparison meaningless. None of those crash. They just move the headline number.

So these assert on trajectory, not only on the final verdict: how many calls
were made, what the feedback said, and specifically that a wrong-but-running
spec is *accepted* rather than retried.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nsa import dataset  # noqa: E402
from nsa.arms import (  # noqa: E402
    CORRECT,
    LOUD_FAILURE,
    SILENT_WRONG,
    NeurosymbolicArm,
    SelfConsistencyArm,
    SingleShotArm,
)
from nsa.backends import MockBackend  # noqa: E402
from nsa.backends.mock import (  # noqa: E402
    BANNED_IMPORT,
    BROKEN_NAME,
    BROKEN_SYNTAX,
    NO_CODE_AT_ALL,
    unsat_spec,
    working_spec,
)
from nsa.ledger import REPAIR, TRANSLATE, TokenLedger  # noqa: E402

PILOT = os.path.join(os.path.dirname(__file__), "..", "data", "pilot.jsonl")


@pytest.fixture
def problem():
    """pilot-order-1: answer is Ana=4, Ben=3, Cleo=1, Dan=2, Eve=5."""
    return next(p for p in dataset.load(PILOT) if p.id == "pilot-order-1")


TRUE_ANSWER = {"Ana": 4, "Ben": 3, "Cleo": 1, "Dan": 2, "Eve": 5}
WRONG_ANSWER = {"Ana": 1, "Ben": 2, "Cleo": 3, "Dan": 4, "Eve": 5}


def _direct(payload: dict) -> str:
    import json

    return "ANSWER_JSON: " + json.dumps(
        {"satisfiable": True, "assignment": payload}
    )


# --------------------------------------------------------------------------
# Arm D — the repair loop
# --------------------------------------------------------------------------


def test_first_spec_works_means_no_repairs(problem) -> None:
    backend = MockBackend(working_spec(TRUE_ANSWER))
    [r] = NeurosymbolicArm(max_repairs=3).run([problem], [0], backend)
    assert r.correct and r.failure_mode == CORRECT
    assert r.n_calls == 1 and r.repair_rounds == 0


def test_repairs_until_it_works(problem) -> None:
    backend = MockBackend.failing_then(
        [BROKEN_SYNTAX, BROKEN_NAME], working_spec(TRUE_ANSWER)
    )
    [r] = NeurosymbolicArm(max_repairs=3).run([problem], [0], backend)
    assert r.correct and r.n_calls == 3 and r.repair_rounds == 2
    assert [a.outcome for a in r.attempts] == [
        "syntax_error",
        "runtime_error",
        "solved",
    ]


def test_repair_budget_is_respected(problem) -> None:
    """max_repairs=3 means 4 calls total, then a loud failure. Never 5."""
    backend = MockBackend(BROKEN_SYNTAX)
    [r] = NeurosymbolicArm(max_repairs=3).run([problem], [0], backend)
    assert r.n_calls == 4
    assert r.failure_mode == LOUD_FAILURE
    assert not r.correct


@pytest.mark.parametrize("budget", [0, 1, 2, 5])
def test_call_count_is_exactly_budget_plus_one(problem, budget: int) -> None:
    backend = MockBackend(BROKEN_SYNTAX)
    [r] = NeurosymbolicArm(max_repairs=budget).run([problem], [0], backend)
    assert r.n_calls == budget + 1


def test_a_running_but_wrong_spec_is_accepted_not_retried(problem) -> None:
    """The loop must not iterate on wrongness — it cannot see wrongness.

    If this ever fails, the repair loop has become an oracle: it would be using
    ground truth it is not entitled to, and every result downstream would be
    meaningless. This is the single most important assertion in the suite.
    """
    backend = MockBackend(working_spec(WRONG_ANSWER))
    [r] = NeurosymbolicArm(max_repairs=3).run([problem], [0], backend)
    assert r.n_calls == 1, "loop retried a spec that ran cleanly"
    assert not r.correct
    assert r.failure_mode == SILENT_WRONG
    assert r.outcome == "solved"


def test_unsat_assertion_on_a_satisfiable_problem_is_silent_wrong(problem) -> None:
    backend = MockBackend(unsat_spec())
    [r] = NeurosymbolicArm(max_repairs=3).run([problem], [0], backend)
    assert r.failure_mode == SILENT_WRONG and r.outcome == "unsat_asserted"
    assert r.n_calls == 1


def test_feedback_reaches_the_repair_prompt(problem) -> None:
    backend = MockBackend.failing_then([BANNED_IMPORT], working_spec(TRUE_ANSWER))
    NeurosymbolicArm(max_repairs=2).run([problem], [0], backend)
    repair_prompt = backend.calls[1][0]
    assert "not permitted" in repair_prompt, "policy refusal not fed back"
    assert "import os" in repair_prompt, "failed program not quoted back"
    assert "repair attempt 1" in repair_prompt


def test_prose_reply_is_repairable_not_fatal(problem) -> None:
    backend = MockBackend.failing_then([NO_CODE_AT_ALL], working_spec(TRUE_ANSWER))
    [r] = NeurosymbolicArm(max_repairs=2).run([problem], [0], backend)
    assert r.correct and r.n_calls == 2
    assert r.attempts[0].outcome == "no_code"
    assert "no Python program" in backend.calls[1][0]


def test_ledger_records_stages(problem) -> None:
    ledger = TokenLedger()
    backend = MockBackend.failing_then([BROKEN_SYNTAX], working_spec(TRUE_ANSWER), ledger)
    NeurosymbolicArm(max_repairs=3).run([problem], [0], backend)
    stages = ledger.by_stage()
    assert stages[TRANSLATE].calls == 1
    assert stages[REPAIR].calls == 1


def test_arm_c_never_repairs(problem) -> None:
    backend = MockBackend(BROKEN_SYNTAX)
    arm = NeurosymbolicArm(max_repairs=0)
    [r] = arm.run([problem], [0], backend)
    assert arm.name == "C_nosymbolic_repair"
    assert r.n_calls == 1 and r.failure_mode == LOUD_FAILURE


def test_batching_keeps_trials_independent(problem) -> None:
    """Two seeds in one batch must not share a repair trajectory."""
    problems = dataset.load(PILOT)
    # "Cleo" appears only in the ordering problem, so the responder keys off
    # the prompt's own content rather than a substring that also occurs in the
    # boilerplate shared by every prompt.
    backend = MockBackend(
        lambda p, s, i: working_spec(TRUE_ANSWER) if "Cleo" in p else BROKEN_SYNTAX
    )
    results = NeurosymbolicArm(max_repairs=1).run(problems, [0, 1], backend)
    assert len(results) == len(problems) * 2
    by_id = {}
    for r in results:
        by_id.setdefault(r.problem_id, []).append(r)
    assert all(r.correct for r in by_id["pilot-order-1"])
    assert all(not r.correct for r in by_id["pilot-zebra-1"])
    assert all(r.n_calls == 2 for r in by_id["pilot-zebra-1"])


# --------------------------------------------------------------------------
# Arms A and B — LLM only
# --------------------------------------------------------------------------


def test_single_shot_correct(problem) -> None:
    backend = MockBackend(_direct(TRUE_ANSWER))
    [r] = SingleShotArm().run([problem], [0], backend)
    assert r.correct and r.failure_mode == CORRECT and r.n_calls == 1


def test_single_shot_wrong_is_silent(problem) -> None:
    """An LLM-only arm has no loud-failure channel when it does answer."""
    backend = MockBackend(_direct(WRONG_ANSWER))
    [r] = SingleShotArm().run([problem], [0], backend)
    assert r.failure_mode == SILENT_WRONG


def test_single_shot_no_answer_is_loud(problem) -> None:
    backend = MockBackend("I am not sure how to solve this.")
    [r] = SingleShotArm().run([problem], [0], backend)
    assert r.failure_mode == LOUD_FAILURE


def test_self_consistency_majority_wins(problem) -> None:
    """Two wrong, three right -> right."""
    replies = [
        _direct(WRONG_ANSWER),
        _direct(TRUE_ANSWER),
        _direct(WRONG_ANSWER),
        _direct(TRUE_ANSWER),
        _direct(TRUE_ANSWER),
    ]
    # One batched pass per sample index, one problem: call i uses replies[i].
    backend = MockBackend(lambda p, s, i: replies[i])
    [r] = SelfConsistencyArm(n_samples=5).run([problem], [0], backend)
    assert r.correct
    assert "vote 3/5" in r.grade_reason


def test_self_consistency_abstains_rather_than_voting_for_nothing(problem) -> None:
    """Unparseable replies must not out-vote real answers."""
    replies = ["no idea", "still no idea", _direct(TRUE_ANSWER)]
    backend = MockBackend(lambda p, s, i: replies[i])
    [r] = SelfConsistencyArm(n_samples=3).run([problem], [0], backend)
    assert r.correct, "abstentions outvoted the only real answer"
    assert "vote 1/1 of 3" in r.grade_reason


def test_self_consistency_charges_every_sample(problem) -> None:
    ledger = TokenLedger()
    backend = MockBackend(_direct(TRUE_ANSWER), ledger)
    SelfConsistencyArm(n_samples=4).run([problem], [0], backend)
    assert ledger.by_arm()["B_llm_selfconsistency"].calls == 4


def test_self_consistency_samples_are_not_identical_seeds(problem) -> None:
    """Each sample must draw with a distinct seed, else k samples are one."""
    backend = MockBackend(_direct(TRUE_ANSWER))
    SelfConsistencyArm(n_samples=4).run([problem], [0], backend)
    seeds = [seed for _, seed in backend.calls]
    assert len(set(seeds)) == 4, f"samples shared seeds: {seeds}"
