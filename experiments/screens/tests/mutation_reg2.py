"""Mutation check for batch 2's registry lines (MUTANTS_REG2, mutants_reg2.py): batch 2's runner (mutation_screens2.py's
scratch tree, the repo is never edited) with models/ added, on MUTANTS_REG2 alone. Each mutant is applied ALONE in its
own scratch copy and its named test must fail; the unmutated copy must pass the same tests first.
  ~/.venvs/planck/bin/python -B experiments/screens/tests/mutation_reg2.py [--scratch DIR] [--only NAME,...]
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutation_screens as MS  # noqa: E402
import mutation_screens2 as MS2  # noqa: E402
from mutants_reg2 import MUTANTS_REG2  # noqa: E402


def copy_tree_reg2(dst: str) -> None:
    MS2.copy_tree2(dst)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(os.path.join(MS.ROOT, "models"), os.path.join(dst, "models"), ignore=ign, dirs_exist_ok=True)


if __name__ == "__main__":
    MS.MUTANTS[:] = MUTANTS_REG2
    MS.copy_tree = copy_tree_reg2
    sys.exit(MS.main())
