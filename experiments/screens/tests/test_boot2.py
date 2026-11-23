"""experiments/screens/boot2/45_screens2.sh, the DRAFT of batch 2's boot resume for W4 (pc/ is W4's: it installs the file
as pc/wsl/boot.d/45_screens2.sh). pc/wsl/boot.d/40_screens.sh and bootlib.sh are read, never edited.
  same     the draft is the installed 40_screens.sh with exactly boot2/SUBS.json's substitutions plus its header, so it
           inherits 40_screens.sh's tested behaviour and a change there shows here
  dry run  a SCREENS2 log cut mid-run resumes queue_screens2.sh on the start line's plans2 plan and clone; a log ending
           in "plan finished:" resumes nothing; a batch 1 (SCREENS) log is never read by it
"""
import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SX = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SX))
BOOTD = os.path.join(ROOT, "pc", "wsl", "boot.d")
DRAFT = os.path.join(SX, "boot2", "45_screens2.sh")
DEV = "/Library/Developer/CommandLineTools"


def test_draft_is_40_screens_with_the_registered_substitutions():
    src = open(os.path.join(BOOTD, "40_screens.sh")).read()
    for a, b in json.load(open(os.path.join(SX, "boot2", "SUBS.json"))):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    draft = open(DRAFT).read()
    body = draft.split("\n", 6)
    assert draft.startswith("#!/bin/bash\n# 45_screens2.sh (DRAFT for W4") and "#!/bin/bash\n" + body[6] == src


def git(d, *a):
    env = {**os.environ, "DEVELOPER_DIR": DEV}
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", *a], env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


def home(tmp, last_line):
    h = tmp / "planck"
    os.makedirs(h / "boot.d")
    shutil.copy(os.path.join(BOOTD, "bootlib.sh"), h / "boot.d")
    shutil.copy(DRAFT, h / "boot.d" / "45_screens2.sh")
    d = tmp / "clone"
    x = d / "experiments" / "screens"
    os.makedirs(x / "plans2")
    (x / "queue_screens2.sh").write_text("#!/bin/bash\nsleep 4\n")
    (x / "plans2" / "screens2_seeds.txt").write_text("train base2_s101\n")
    git(d, "init", "-q")
    git(d, "add", "-A")
    git(d, "commit", "-qm", "x")
    ref = git(d, "rev-parse", "HEAD")
    os.makedirs(h / "qcode")
    os.rename(d, h / "qcode" / ref[:12])
    psha = subprocess.run(["shasum", "-a", "256", str(h / "qcode" / ref[:12] / "experiments/screens/plans2/screens2_seeds.txt")],
                          capture_output=True, text=True).stdout[:16]
    out = h / "runs" / "SCREENS2"
    os.makedirs(out)
    (out / "queue_screens2.txt").write_text(
        f"2026-10-20 01:00:00 queue start: exp SCREENS2, plan screens2_seeds.txt (sha256 {psha}), code commit {ref}\n"
        f"{last_line}\n")
    os.makedirs(h / "runs" / "SCREENS")
    (h / "runs" / "SCREENS" / "queue_screens.txt").write_text(
        "2026-10-12 01:00:00 queue start: exp SCREENS, plan robustness_k5.txt (sha256 0), code commit " + "a" * 40 + "\n")
    b = tmp / "bin"
    os.makedirs(b)
    (b / "sha256sum").write_text('#!/bin/sh\nexec shasum -a 256 "$@"\n')
    os.chmod(b / "sha256sum", 0o755)
    return h, ref


def dry(tmp, h):
    env = {**os.environ, "PLANCK_HOME": str(h), "BOOT_D": str(h / "boot.d"), "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}",
           "DEVELOPER_DIR": DEV, "HOME": str(tmp)}
    r = subprocess.run(["bash", str(h / "boot.d" / "45_screens2.sh"), "--dry-run"], env=env, capture_output=True,
                       text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


def test_dry_run_resumes_a_cut_batch2_queue(tmp_path):
    h, ref = home(tmp_path, "2026-10-20 01:05:00 train base2_s101.yaml --require-committed")
    rc, out = dry(tmp_path, h)
    c = h / "qcode" / ref[:12] / "experiments" / "screens"
    assert rc == 0 and f"DRY RUN, would start: bash {c}/queue_screens2.sh --code {h / 'qcode' / ref[:12]} --plan " \
        f"{c}/plans2/screens2_seeds.txt" in out, out


def test_dry_run_leaves_a_finished_queue(tmp_path):
    h, _ = home(tmp_path, "2026-10-20 03:00:00 plan finished: screens2_seeds.txt")
    rc, out = dry(tmp_path, h)
    assert rc == 0 and "nothing to resume" in out and "would start" not in out
