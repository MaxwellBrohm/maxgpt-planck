"""SCREENS2 ORDER 0's CUDA kit builder, pc2/make_s2cuda_kit.sh, run on the Mac against a scratch commit in a disposable
shared clone (2026-11-22). The kit is the PC plan's first step. Its dry run on 2026-11-22 showed it had never built:
zsh read "$FULL:harness/config.py" as the :h modifier (".arness/config.py"), so every commit was refused as having no
batch 2 flags.
  builds    a commit of this tree's batch 2 paths gives s2cuda_ref.tgz, s2cuda_new.tgz, s2cuda.sha256 and s2cuda.sh;
            the sha256 list matches; ref holds 77ab43f's harness and new the commit's (path.py only in new); the kit's
            s2cuda.sh is the committed one, never the working tree's.
  refuses   a commit without S021's wiring (no harness/path.py); an OUT inside the repo.
  step E    in the extracted new tree (no .git), "screens2.py smoke S021.path --setting m8" writes s021_path_g1_s1 and
            base2m8_s101 at the mask engine, micro 8 x accum 2, with the arm's two keys (what s2cuda.sh runs first in
            step E); v8 is refused.
The scratch commit is the source repo's HEAD plus this tree's harness/*.py, experiments/screens (no tests/, no
private/), the S0xx screen directories and SCREENS2.txt, so it also runs in a mutation scratch copy that sits inside a
clone. Skipped without zsh, git, a repo above this tree or commit 77ab43f. Every git call runs with every GIT_* variable
removed from its environment; the clone and the kit live in pytest's tmp_path.
"""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
KIT = "experiments/screens/pc2/make_s2cuda_kit.sh"
REF = "77ab43f"


def env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def git(cwd: str, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", cwd, *a], capture_output=True, text=True, timeout=120, env=env())


def tree_files() -> list[str]:
    """This tree's batch 2 paths, relative to ROOT (never a tests/, private/ or sealed/ directory)."""
    skip = {"__pycache__", ".pytest_cache", "private", "sealed", "tests"}
    out = [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "harness", "*.py"))]
    dirs = [SX] + sorted(glob.glob(os.path.join(ROOT, "experiments", "S0[0-2][0-9]_*")))
    for top in dirs:
        for d, sub, names in os.walk(top):
            sub[:] = [s for s in sub if s not in skip]
            out += [os.path.relpath(os.path.join(d, n), ROOT) for n in names if not n.endswith(".pyc")]
    return sorted(out + ["experiments/SCREENS2.txt"])


@pytest.fixture(scope="module")
def clone(tmp_path_factory):
    if not shutil.which("zsh") or not shutil.which("git"):
        pytest.skip("zsh or git unavailable")
    top = git(ROOT, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or git(ROOT, "cat-file", "-e", f"{REF}^{{commit}}").returncode != 0:
        pytest.skip(f"no repo above this tree, or no commit {REF}")
    c = str(tmp_path_factory.mktemp("kit") / "clone")
    r = subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", top.stdout.strip(), c], capture_output=True,
                       text=True, timeout=120, env=env())
    assert r.returncode == 0, r.stderr
    assert git(c, "read-tree", "HEAD").returncode == 0
    files = tree_files()
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(c, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(c, rel))
    assert git(c, "add", "--", *files).returncode == 0
    ci = ["-c", "user.name=kit-test", "-c", "user.email=fixture", "-c", "commit.gpgsign=false"]
    r = git(c, *ci, "commit", "-q", "--no-verify", "--allow-empty", "-m", "scratch: this tree's batch 2 paths")
    assert r.returncode == 0, r.stderr
    good = git(c, "rev-parse", "HEAD").stdout.strip()
    assert git(c, "rm", "-q", "--cached", "harness/path.py").returncode == 0
    assert git(c, *ci, "commit", "-q", "--no-verify", "-m", "scratch: no PaTH").returncode == 0
    nopath = git(c, "rev-parse", "HEAD").stdout.strip()
    with open(os.path.join(c, "experiments/screens/pc2/s2cuda.sh"), "a") as f:
        f.write("# a working-tree edit after the commit: the kit must not carry it\n")
    return c, good, nopath


def make(c: str, commit: str, out: str) -> subprocess.CompletedProcess:
    return subprocess.run(["zsh", os.path.join(c, KIT), commit, out], capture_output=True, text=True, timeout=600,
                          env=env())


@pytest.fixture(scope="module")
def kit(clone, tmp_path_factory):
    c, good, _ = clone
    out = str(tmp_path_factory.mktemp("kitout") / "out")
    r = make(c, good, out)
    assert r.returncode == 0, r.stdout + r.stderr
    return c, good, out


def members(tgz: str) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(tgz) as t:
        return {m.name.removeprefix("./"): m for m in t.getmembers()}


def read(tgz: str, name: str) -> bytes:
    with tarfile.open(tgz) as t:
        return t.extractfile(t.getmember("./" + name)).read()


def test_kit_builds_from_the_commit(kit):
    c, good, out = kit
    assert sorted(os.listdir(out)) == ["s2cuda.sh", "s2cuda.sha256", "s2cuda_new.tgz", "s2cuda_ref.tgz"]
    sums = dict(reversed(line.split()) for line in open(os.path.join(out, "s2cuda.sha256")).read().splitlines())
    assert set(sums) == {"s2cuda_ref.tgz", "s2cuda_new.tgz"}
    for n, h in sums.items():
        assert hashlib.sha256(open(os.path.join(out, n), "rb").read()).hexdigest() == h
    ref, new = (os.path.join(out, f"s2cuda_{k}.tgz") for k in ("ref", "new"))
    full_ref = git(c, "rev-parse", f"{REF}^{{commit}}").stdout.strip()
    assert read(ref, "COMMIT").decode().strip() == full_ref and read(new, "COMMIT").decode().strip() == good
    mr, mn = members(ref), members(new)
    assert "harness/path.py" in mn and "harness/path.py" not in mr
    assert read(new, "harness/model.py") == git(c, "show", f"{good}:harness/model.py").stdout.encode()
    assert read(ref, "harness/model.py") == git(c, "show", f"{full_ref}:harness/model.py").stdout.encode()
    for top in ("harness", "data_prep", "tokenizer", "corpus"):
        assert any(n.startswith(top + "/") for n in mr) and any(n.startswith(top + "/") for n in mn)
    assert any(n.startswith("experiments/S021_path_attn/") for n in mn) and not any(n.startswith("experiments/") for n in mr)


def test_kit_script_is_the_committed_one(kit):
    c, good, out = kit
    committed = git(c, "show", f"{good}:experiments/screens/pc2/s2cuda.sh").stdout
    assert open(os.path.join(out, "s2cuda.sh")).read() == committed
    assert "a working-tree edit" in open(os.path.join(c, "experiments/screens/pc2/s2cuda.sh")).read()


def test_kit_refuses_a_commit_without_path_and_an_out_in_the_repo(clone, tmp_path):
    c, good, nopath = clone
    r = make(c, nopath, str(tmp_path / "out1"))
    assert r.returncode == 1 and "no S021 PaTH wiring" in r.stdout
    assert not glob.glob(str(tmp_path / "out1" / "*.tgz"))
    r = make(c, good, os.path.join(c, "kit_out"))
    assert r.returncode == 1 and "OUT is inside the repo" in r.stdout


def test_step_e_configs_in_the_extracted_tree(kit, tmp_path):
    _, _, out = kit
    x = tmp_path / "new"
    x.mkdir()
    with tarfile.open(os.path.join(out, "s2cuda_new.tgz")) as t:
        t.extractall(x, filter="data")
    assert not (x / ".git").exists()
    sx = x / "experiments" / "screens"

    def smoke(setting):
        return subprocess.run([sys.executable, "-B", "screens2.py", "smoke", "S021.path", "--setting", setting],
                              cwd=sx, capture_output=True, text=True, timeout=300, env=env())
    r = smoke("v8")
    assert r.returncode == 1 and "not a registered choice" in r.stderr
    r = smoke("m8")
    assert r.returncode == 0, r.stdout + r.stderr
    arm = x / "experiments" / "S021_path_attn" / "configs" / "s021_path_g1_s1.yaml"
    base = sx / "configs2" / "base2m8_s101.yaml"
    assert [os.path.realpath(p) for p in r.stdout.split()] == [os.path.realpath(p) for p in (arm, base)]
    a, b = arm.read_text(), base.read_text()
    for t in (a, b):
        assert "train: {doc_attn: mask, micro_batch: 8, grad_accum: 2}" in t
    assert "model: {path_attn: true, mlp_hidden: 465}" in a and "model:" not in b
