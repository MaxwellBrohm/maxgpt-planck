"""SCREENS batch 2 import rule mutants (2026-11-29; SCREENS2.txt BATCH 2 KIT FIXES, problem A): each puts a batch 2
module back on the flags-off path, or lets a gate skip a value its settings function refuses. Imported at the end of
mutants_path.py (mutation_check.py --group b2_imports)."""
from mutants import mut

G, T = "b2_imports", ["test_screen2_imports.py"]
mut("imp_blocks_eager", G, "blocks.py", 'arch2 = OnUse("arch2")\npath_attn_lib = OnUse("path")\n',
    "import arch2\nimport path as path_attn_lib\n", "blocks imports arch2 and path at module level", tests=T)
mut("imp_blocks_path_eager", G, "blocks.py", 'path_attn_lib = OnUse("path")\n', "import path as path_attn_lib\n",
    "blocks imports path at module level", tests=T)
mut("imp_linear_cls_always", G, "blocks.py",
    "Lin = arch2.linear_cls(cfg) if cfg.multipliers else nn.Linear", "Lin = arch2.linear_cls(cfg)",
    "every Attention reads arch2.linear_cls (the flags-off build imports arch2)", tests=T)
mut("imp_mlp_linear_cls_always", G, "blocks.py",
    "arch2.linear_cls(cfg) if cfg.multipliers else nn.Linear)", "arch2.linear_cls(cfg))",
    "every MLP reads arch2.linear_cls", tests=T)
mut("imp_model_eager", G, "model.py", 'arch2 = OnUse("arch2")', "import arch2",
    "model imports arch2 at module level", tests=T)
mut("imp_decode_eager", G, "decode.py", 'arch2, path_attn_lib = OnUse("arch2"), OnUse("path")',
    "import arch2\nimport path as path_attn_lib", "decode imports arch2 and path at module level", tests=T)
mut("imp_attn_diag_eager", G, "attn_diag.py", 'path_attn_lib = OnUse("path")', "import path as path_attn_lib",
    "attn_diag imports path at module level", tests=T)
mut("imp_trainer_eager", G, "trainer.py", "from optim import set_lr\n", "from optim import set_lr\nimport span\n",
    "trainer imports span at module level", tests=T)
mut("imp_train_top_always", G, "train.py", 'if tc.get("top", False) is not False:', "if True:",
    "train imports top on every run", tests=T)
mut("imp_train_span_always", G, "train.py", 'if tc.get("span_curriculum") is not None:', "if True:",
    "train imports span on every run", tests=T)
mut("imp_top_gate_true_only", G, "train.py", 'if tc.get("top", False) is not False:', 'if tc.get("top") is True:',
    "a non-boolean train.top is skipped (off) instead of refused", tests=T)
mut("imp_span_gate_truthy", G, "train.py", 'if tc.get("span_curriculum") is not None:', 'if tc.get("span_curriculum"):',
    "an empty or zero span_curriculum is skipped (off) instead of refused", tests=T)
