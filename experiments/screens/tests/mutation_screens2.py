"""Mutation check for SCREENS2's tools (screens2.py, screens2_lib.py, screens2_reg.py, analyze2_lib.py, analyze2_pool.py,
analyze2.py, analyze2_b6.py, rep_rate.py, the queue, its watcher, sampler, fingerprint, Q2, diag_runner2 and the boot
draft): batch 1's runner (mutation_screens.py: scratch copies only, the repo is never edited) on MUTANTS_SCREENS2 and
MUTANTS_SCREENS2B, MUTANTS_SCREENS2C, MUTANTS_SCREENS2D, MUTANTS_SCREENS2E, MUTANTS_SCREENS2F, MUTANTS_SCREENS2G,
MUTANTS_SCREENS2H and MUTANTS_SCREENS2I alone, so batch 1's list and its count tests stay as they are. Its scratch
tree adds what batch 2's tests read beyond batch 1's copy: the S01x and S02x screen directories, SCREENS2.txt and
pc/wsl/boot.d (read only).
  ~/.venvs/planck/bin/python experiments/screens/tests/mutation_screens2.py [--scratch DIR] [--only NAME,...]
"""
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_screens as MS  # noqa: E402
from mutants_screens2 import MUTANTS_SCREENS2  # noqa: E402
from mutants_screens2b import MUTANTS_SCREENS2B  # noqa: E402
from mutants_screens2c import MUTANTS_SCREENS2C  # noqa: E402  (S021 tools, 2026-11-21)
from mutants_screens2d import MUTANTS_SCREENS2D  # noqa: E402  (the 5070 kit's record, 2026-12-02)
from mutants_screens2e import MUTANTS_SCREENS2E  # noqa: E402  (critique round 5, 2026-12-03)
from mutants_screens2f import MUTANTS_SCREENS2F  # noqa: E402  (the rule's Monte Carlo, 2026-12-03)
from mutants_screens2g import MUTANTS_SCREENS2G  # noqa: E402  (critique round 6, 2026-12-03)
from mutants_screens2h import MUTANTS_SCREENS2H  # noqa: E402  (critique round 7, 2026-12-04)
from mutants_screens2i import MUTANTS_SCREENS2I  # noqa: E402  (critique round 8, 2026-12-04)
from mutants_screens2j import MUTANTS_SCREENS2J  # noqa: E402  (critique round 9, 2026-12-04)
from mutants_screens2k import MUTANTS_SCREENS2K  # noqa: E402  (FREEZE, FIXED, ORDER 0 MET, 2026-12-05)
from mutants_screens2l import MUTANTS_SCREENS2L  # noqa: E402  (LAUNCH RECORD, SELECTION RESULT, 2026-12-06)
from mutants_screens2m import MUTANTS_SCREENS2M  # noqa: E402  (EXTENSION 1 RESULT, 2026-12-06)
from mutants_screens2n import MUTANTS_SCREENS2N  # noqa: E402  (LOOK 1 RESULT, 2026-12-10)
from mutants_screens2o import MUTANTS_SCREENS2O  # noqa: E402  (LOOK 2 RESULT, 2026-12-11)

_copy = MS.copy_tree


def copy_tree2(dst: str) -> None:
    _copy(dst)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    extra = [os.path.relpath(p, MS.ROOT) for g in ("S01?_*", "S02?_*") for p in glob.glob(os.path.join(MS.ROOT, "experiments", g))]
    for rel in extra + ["pc/wsl/boot.d"]:
        shutil.copytree(os.path.join(MS.ROOT, rel), os.path.join(dst, rel), ignore=ign, dirs_exist_ok=True)
    for rel in ("experiments/SCREENS2.txt",):
        shutil.copy(os.path.join(MS.ROOT, rel), os.path.join(dst, rel))


if __name__ == "__main__":
    MS.MUTANTS[:] = (MUTANTS_SCREENS2 + MUTANTS_SCREENS2B + MUTANTS_SCREENS2C + MUTANTS_SCREENS2D + MUTANTS_SCREENS2E +
                     MUTANTS_SCREENS2F + MUTANTS_SCREENS2G + MUTANTS_SCREENS2H +
                     MUTANTS_SCREENS2I + MUTANTS_SCREENS2J + MUTANTS_SCREENS2K + MUTANTS_SCREENS2L +
                     MUTANTS_SCREENS2M + MUTANTS_SCREENS2N + MUTANTS_SCREENS2O)
    MS.copy_tree = copy_tree2
    sys.exit(MS.main())
