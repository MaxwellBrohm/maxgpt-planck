"""The ROBUSTNESS CLOSED state (SCREENS.txt ROBUSTNESS CLOSED, 2026-12-02): plans/CURRENT names robustness_closed, a
plan that waits on robustness_k5's end mark and stops, training nothing, so CURRENT no longer names robustness_k5 and
tests/test_screens_robust_code.py no longer pins harness/, data_prep/, tokenizer/, corpus/ and the E2 run files at
77ab43f (it reads the code only while CURRENT names robustness_k5). The tests that pin plans/CURRENT's sequence accept
that state only through rclosed_state(), which is False while plans/robustness_closed.txt does not exist. When it
exists: the ROBUSTNESS state holds (robust_lib.robust_configs is not empty), the plan is a comment, the wait on
robustness_k5's end mark and "stop", with no train or mark line, and SCREENS.txt holds the entry with its record line,
after the robustness reading's two entries. Data and functions; no test here.
"""
import os

import screens_lib as L

RCLOSED_PLANS = ["robustness_closed"]          # after ROBUST_PLANS (robust_lib)
RCLOSED_PLAN = os.path.join(L.HERE, "plans", "robustness_closed.txt")
HEAD = "ROBUSTNESS CLOSED ("
RECORD = "  CLOSED: plans/CURRENT = robustness_closed (stop), after robustness_k5's mark SCREENS ROBUSTNESS K5 DONE"
READ_HEADS = ("ROBUSTNESS READING, THE READ (", "MAX'S ANSWER TO THE ROBUSTNESS READING'S FLAG (1) (")


def entry_text() -> str:
    from test_screens_configs import SCREENS_TXT
    return open(SCREENS_TXT).read()


def section(text: str | None = None) -> str:
    lines = (entry_text() if text is None else text).splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.startswith(HEAD))
    j = next((j for j in range(i, len(lines)) if not lines[j].strip()), len(lines))
    return "\n".join(lines[i:j])


def rclosed_state(plan: str = RCLOSED_PLAN, robust=None, text=None) -> bool:
    """True when plans/robustness_closed.txt exists and the state above holds (asserted); False while it does not."""
    if not os.path.exists(plan):
        return False
    from robust_lib import END, robust_configs
    rb = robust_configs() if robust is None else robust
    assert rb, "the robustness stage closes after AMENDMENT SEEDS-103-105's plan: no ROBUSTNESS state"
    lines = open(plan).read().splitlines()
    assert len(lines) == 3 and lines[0].startswith("# "), lines
    assert lines[1:] == ["wait_mark SCREENS " + END[len("mark "):], "stop"], lines
    txt = entry_text() if text is None else text
    assert RECORD in section(txt), "SCREENS.txt has no ROBUSTNESS CLOSED entry with its record line"
    at = [txt.find("\n" + h) for h in READ_HEADS]
    assert -1 < at[0] < at[1] < txt.index("\n" + HEAD), "the robustness stage closes only after its reading was read"
    return True
