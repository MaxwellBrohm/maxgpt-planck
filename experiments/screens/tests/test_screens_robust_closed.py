"""SCREENS.txt ROBUSTNESS CLOSED (2026-12-02): plans/CURRENT names robustness_closed, whose plan trains nothing; the
acceptance (robust_closed_lib.rclosed_state) on scratch states; the same-code guard of robustness_k5 no longer reads the
code; the entry's record line, its place after the robustness reading's two entries, and its statements against the
files. No model.
  ~/.venvs/planck/bin/python -m pytest -q experiments/screens/tests/test_screens_robust_closed.py
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import closed_lib as C  # noqa: E402
import privacy  # noqa: E402
import robust_closed_lib as RC  # noqa: E402
import robust_lib as RB  # noqa: E402
import replay_lib as R  # noqa: E402
import screens_lib as L  # noqa: E402
from test_screens_replay_code import current  # noqa: E402


def flat(s: str) -> str:
    return " ".join(s.split())


def test_current_is_the_closed_plan_and_it_trains_nothing():
    assert [current()] == RC.RCLOSED_PLANS == ["robustness_closed"] and RC.rclosed_state()
    lines = [ln.strip() for ln in open(RC.RCLOSED_PLAN) if ln.strip() and not ln.startswith("#")]
    assert lines == ["wait_mark SCREENS SCREENS ROBUSTNESS K5 DONE", "stop"]
    assert not [ln for ln in lines if ln.split()[0] in ("train", "mark")]
    assert open(RB.ROBUST_PLAN).read().splitlines()[-1] == RB.END == "mark SCREENS ROBUSTNESS K5 DONE"


def test_the_code_guards_read_no_code_now():
    assert current() not in RB.ROBUST_PLANS and current() not in R.REPLAY_PLANS and current() not in C.CLOSED_PLANS
    # test_screens_robust_code.py's and test_screens_replay_code.py's first tests skip by design


def write(tmp_path, body: str) -> str:
    p = tmp_path / "robustness_closed.txt"
    p.write_text(body)
    return str(p)


GOOD = "# fixture\nwait_mark SCREENS SCREENS ROBUSTNESS K5 DONE\nstop\n"


@pytest.mark.parametrize("body,why", [
    ("# fixture\nwait_mark SCREENS SCREENS ROBUSTNESS K5 DONE\ntrain base_s103\nstop\n", "a train line"),
    ("# fixture\nwait_mark SCREENS SCREENS ROBUSTNESS K5 DONE\nmark SCREENS X\n", "a mark in place of stop"),
    ("# fixture\nwait_mark SCREENS SCREENS BASE REPLAY DONE\nstop\n", "a wait on batch 1's earlier mark"),
    ("# fixture\nstop\n", "no wait"),
    ("wait_mark SCREENS SCREENS ROBUSTNESS K5 DONE\nstop\n", "no comment line"),
])
def test_acceptance_refuses_other_plans(tmp_path, body, why):
    with pytest.raises(AssertionError):
        RC.rclosed_state(write(tmp_path, body), robust={"x"})


def test_acceptance_needs_the_robust_state_the_reading_and_the_entry(tmp_path):
    p = write(tmp_path, GOOD)
    assert RC.rclosed_state(p, robust={"x"}) and not RC.rclosed_state(str(tmp_path / "absent.txt"))
    with pytest.raises(AssertionError, match="no ROBUSTNESS state"):
        RC.rclosed_state(p, robust=set())
    txt = RC.entry_text()
    with pytest.raises(AssertionError, match="no ROBUSTNESS CLOSED entry"):
        RC.rclosed_state(p, robust={"x"}, text=txt.replace(RC.RECORD, "  CLOSED: something else"))
    with pytest.raises(StopIteration):
        RC.rclosed_state(p, robust={"x"}, text=txt.replace("\n" + RC.HEAD, "\nROBUSTNESS STAGE CLOSED ("))
    for h in RC.READ_HEADS:                       # each of the reading's two entries is needed, before this one
        with pytest.raises(AssertionError, match="after its reading was read"):
            RC.rclosed_state(p, robust={"x"}, text=txt.replace("\n" + h, "\nX" + h))
    sec = RC.section()
    moved = txt.replace("\n" + sec + "\n", "\n").replace("\n" + RC.READ_HEADS[0], "\n" + sec + "\n\n" + RC.READ_HEADS[0])
    with pytest.raises(AssertionError, match="after its reading was read"):
        RC.rclosed_state(p, robust={"x"}, text=moved)


def test_the_entry():
    sec = RC.section()
    f = flat(sec)
    assert sec.startswith(RC.HEAD + "2026-12-02") and RC.RECORD in sec
    assert "2026-10-12 17:32:46" in f and "2026-10-12 17:38:46" in f       # the queue's mark, the waiter's DONE
    assert "c64f227" in f and "00620d9" in f and "198d0cd75103832dca1c61d975a3e6ff776691e0" in f
    assert "robust_waiter.sh" in f and "plan says stop" in f and "boot.d/40_screens.sh" in f
    assert "tests/test_screens_robust_code.py" in f and "77ab43f" in f
    assert "every registered k = 2 verdict" in f and "S004.canonac" in f and "exploratory" in f
    assert "33 lines" in f and "files.bytes" in f and "created" in f
    assert not privacy.hits(sec) and "\u2014" not in sec and "\u2013" not in sec
    assert all(len(ln) <= 119 for ln in sec.splitlines())
    txt = RC.entry_text()
    at = [txt.index("\n" + h) for h in RC.READ_HEADS]
    assert at[0] < at[1] < txt.index("\n" + RC.HEAD) and txt.count("\n" + RC.HEAD) == 1
    cur = open(os.path.join(L.HERE, "plans", "CURRENT")).read()
    assert cur.count("ROBUSTNESS CLOSED") == 1 and "SCREENS_ROBUSTNESS_K5_DONE" in cur
