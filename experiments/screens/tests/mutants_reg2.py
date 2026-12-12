"""Mutants for batch 2's registry lines (reg2_lines.py, models/registry.jsonl's SCREENS2 lines; models/MODELS.md section
16) and test_registry_c6_inputs2.py. Read by mutation_reg2.py (name, file, old, new, test file::-k expr); each is
applied alone in a scratch copy and must make the one named test fail.
"""
import json
import os
import sys

GEN, RG = "experiments/screens/tests/reg2_lines.py", "models/registry.jsonl"
RT, C6 = "test_reg2_lines.py", "test_registry_c6_inputs2.py"
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ROOT, "models"))
import registry as _R  # noqa: E402


def _line(run: str, edit) -> tuple[str, str]:
    """(the committed SCREENS2 line of run, the same line with edit(entry) applied), both in registry.py's form."""
    (x,) = [x.rstrip("\n") for x in open(os.path.join(_ROOT, RG)) if f'"pc:~/planck/runs/SCREENS2/{run}"' in x]
    e = json.loads(x)
    edit(e)
    return x, _R.dumps(e)


def _set(path: str, value):
    def edit(e):
        *head, last = path.split(".")
        for k in head:
            e = e[k]
        e[last] = value(e[last]) if callable(value) else value
    return edit


PIN = RT + "::test_the_committed_lines_are_pinned"
MUTANTS_REG2 = [
    ("r2_ind_role_first", GEN, "            if key in seen:\n", "            if key not in seen:\n",
     RT + "::test_roles"),
    ("r2_gap_id_final", GEN, 'rid = f"{n[\'id\']}/killed-', 'rid = f"{n[\'id\']}/final" or f"{n[\'id\']}/killed-',
     RT + "::test_ids_unique_and_the_scheme"),
    ("r2_gap_state_completed", GEN, '"state": "killed" if gap else "completed"', '"state": "completed"',
     RT + "::test_the_gap_line"),
    ("r2_missing_file_not_refused", GEN, "    miss = [f for f in NEEDED if not os.path.isfile(os.path.join(d, f))]",
     "    miss = []", RT + "::test_a_run_missing_from_the_copies_is_refused"),
    ("r2_missing_folder_not_refused", GEN, '    if not os.path.isdir(d):\n        raise Refused(f"{run}: no copy of its '
     'run folder")', '    if not os.path.isdir(d):\n        return {}', RT + "::test_a_run_missing_from_the_copies_is_refused"),
    ("r2_done_line_unchecked", GEN, 'if q["done"] is None or q["done"][1] != 0 or q["gap"] is not None:',
     'if q["gap"] is not None:', RT + "::test_a_run_missing_from_the_copies_is_refused"),
    ("r2_fingerprint_commit_unchecked", GEN, '    if f["fp"].get("commit") != commit:', '    if False:',
     RT + "::test_a_run_missing_from_the_copies_is_refused"),
    ("r2_plan_count_off", GEN, '"screens2_ext1": 10, "screens2_seeds"', '"screens2_ext1": 11, "screens2_seeds"',
     RT + "::test_one_line_per_train_line_of_each_plan"),
    ("r2_body_counts_the_embedding", GEN, '"params_body": f["params"] - tokemb,', '"params_body": f["params"],',
     RT + "::test_config_hash_commit_and_code_list"),
    ("r2_code_list_window_shut", GEN, "if m and 0 <= (t0 - dt.datetime", "if m and 0 < (t0 - dt.datetime",
     RT + "::test_config_hash_commit_and_code_list"),
    ("r2_tokens_off_by_one", GEN, '"tokens_seen": f["last"]["tokens"]', '"tokens_seen": f["last"]["tokens"] - 1',
     RT + "::test_config_hash_commit_and_code_list"),
    ("r2_ended_at_last_train", GEN, "        ended = iso(q[\"done\"][0], f[\"off\"])",
     "        ended = iso(q[\"trains\"][-1], f[\"off\"])", RT + "::test_config_hash_commit_and_code_list"),
    ("r2_config_hash_unsorted", GEN, "chash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str)",
     "chash = hashlib.sha256(json.dumps(cfg, sort_keys=False, default=str)",
     RT + "::test_config_hash_commit_and_code_list"),
    ("r2_line_role_swapped", RG, '"id": "SCREENS2/S021_path/g2_s1/final", "experiment": "SCREENS2", "arm": "S021_path", '
     '"role": "lr_search"', '"id": "SCREENS2/S021_path/g2_s1/final", "experiment": "SCREENS2", "arm": "S021_path", '
     '"role": "scored"', RT + "::test_the_committed_lines"),
    ("r2_line_config_hash", RG, '"config_sha256": "20b629ae87bbd2bb551a4d4128e3a1d50e9eeba539e25301ba80c1c644b568b3"',
     '"config_sha256": "20b629ae87bbd2bb551a4d4128e3a1d50e9eeba539e25301ba80c1c644b568b4"',
     RT + "::test_the_committed_lines"),
    ("c6_final_file_renamed", RG, '"files": [{"path": "final_00007630.pt", "bytes": null, "sha256": null}], '
     '"locations": ["pc:~/planck/runs/SCREENS2/s015_meta_g1_s103"]', '"files": [{"path": "final_00007497.pt", '
     '"bytes": null, "sha256": null}], "locations": ["pc:~/planck/runs/SCREENS2/s015_meta_g1_s103"]',
     C6 + "::test_every_checkpoint_the_c6_pass_scores_is_a_registered_final"),
    ("c6_gap_line_success", RG, '"status": "failure", "run": {"state": "killed"',
     '"status": "success", "run": {"state": "killed"', C6 + "::test_the_list_is_190_distinct_plan_runs_without_the_gap"),
    # R16 F1 to F3 and F5 (the checker's names where it named one)
    ("m_g_armkeys_empty", GEN, '"arm_keys": L2.registered(n["sid"], n["arm"]) if n["sid"] else {},', '"arm_keys": {},',
     RT + "::test_config_hash_commit_and_code_list"),
    ("m_g_ind_result_as_scored", GEN, '    elif role == "ind_matched_lr":\n', '    elif False:\n', RT + "::test_roles"),
    ("m_g_tokenizer_sha_wrong", GEN, '"sha256": prov["tokenizer_sha256"]}', '"sha256": prov["shard_manifest_sha256"]}',
     RT + "::test_config_hash_commit_and_code_list"),
    ("m_g_relation_post_run", GEN, '"relation": "pre_run"', '"relation": "post_run"',
     RT + "::test_config_hash_commit_and_code_list"),
    ("m_g_crashes_unchecked", GEN, '    if resumed != f["crashes"]:', '    if False:',
     RT + "::test_a_run_missing_from_the_copies_is_refused and gap_no_crashes"),
    # REG2-FIX-CHECK note 2 (2026-12-12): the second direction of the crashes check, a crashes.txt on a one-train run
    ("m_g_crashes_one_way", GEN, '    if resumed != f["crashes"]:', '    if resumed and not f["crashes"]:',
     RT + "::test_a_run_missing_from_the_copies_is_refused and scored_with_crashes"),
    ("m_g_plan_check_off", GEN, '    if q["start"]["plan"] != plan:', '    if False:',
     RT + "::test_a_run_missing_from_the_copies_is_refused and start_names_another_plan"),
    ("m_g_gap_tokens_note", GEN, '("" if gap else "; tokens_seen from log.jsonl\'s last event")',
     '"; tokens_seen from log.jsonl\'s last event"', RT + "::test_the_gap_line"),
    ("m_l_seed_changed", RG, *_line("s015_meta_g1_s103", _set("seed", 104)), PIN),
    ("m_l_commit_changed", RG, *_line("s009_qkshare_g0.5_s1",
                                      _set("code.git_commit", "0483e135336895e3a833b261eb12a32d955655d2")), PIN),
    ("m_l_tokens_plus1", RG, *_line("base2_s105", _set("hparams.tokens_seen", lambda v: v + 1)), PIN),
    ("m_l_params_changed", RG, *_line("s016_mos_g2_s102", _set("params_total", lambda v: v + 1)), PIN),
    ("m_l_select_diagnostic", RG, *_line("s010_relu2_g1_s1", _set("status", "diagnostic")), PIN),
]
