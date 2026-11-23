"""MaxGPT-Planck model configuration.

One dataclass describes every architecture arm the harness can build. Field names
follow MaxGPT-Ultra's model/config.py (Max's AI Model/maxgpt-ultra) so configs read the
same; the Planck-only fields are the sharing and looping switches at the bottom.

Layer vocabulary used everywhere in the harness:
  unique layer     = a Block with its own parameters (counted once)
  effective layer  = one application of a Block in the forward pass
  prelude + core + coda: the unique layers. The core is applied n_loops times.
  effective depth  = n_prelude + n_layers * n_loops + n_coda
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass
class PlanckConfig:
    # --- core dimensions ---
    vocab_size: int = 8192
    d_model: int = 192
    n_layers: int = 8            # unique CORE layers (prelude and coda are extra)
    n_heads: int = 3             # query heads
    n_kv_heads: int = 3          # key/value heads (GQA when fewer than n_heads)
    head_dim: int = 64           # per-head width; n_heads * head_dim need not equal d_model
    mlp_hidden: int = 512        # SwiGLU inner width; 0 = attention-only blocks
    seq_len: int = 2048

    # --- block knobs (Max's validated block, all on in the Planck baseline) ---
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    qk_norm: bool = True         # RMSNorm on per-head Q and K
    attn_gate: bool = True       # per-head sigmoid gate on the attention output
    value_residual: bool = True  # normalized value residual from effective layer 0
    norm_scaling: bool = True    # 1/sqrt(effective depth index) on pre-norm outputs
    rms_eps: float = 1e-5
    init_std: float = 0.02

    # --- sharing and looping (P-110, P-111, P-150) ---
    n_loops: int = 1             # the core is applied this many times
    loop_order: str = "cyclic"   # "cyclic": ABCABC, "immediate": AABBCC
    n_prelude: int = 0           # unique layers before the looped core
    n_coda: int = 0              # unique layers after the looped core
    qk_share: int = 1            # consecutive unique layers sharing one W_q and W_k
    kv_tie: bool = False         # K = V: no separate value projection

    # --- S004 Canon layers (P-148; experiments/S004_canon/notes.txt). Default off. ---
    canon: str = ""              # "" off; sites: "A" before attention, "C" before the MLP ("AC"); S019: "ACD" adds
                                 # site D inside the MLP (gate and up branches, before the activation)
    canon_kernel: int = 4        # causal depthwise taps per Canon conv (used only when canon is on)

    # --- S005 forget gate on attention logits (P-020; experiments/S005_forget_gate/notes.txt). Default off.
    forget_gate: bool = False    # per head f = sigmoid(w.a + b); logit (i, j) += sum over (j, i] of log f

    # --- S007 smeared keys (P-024; experiments/S007_smeared_key/notes.txt). Default off. ---
    smear_key: bool = False      # raw key k_t + alpha_h * k_(t-1) in the same document; alpha per KV head, 0 at init

    # --- SCREENS batch 2 (experiments/SCREENS2.txt; arch2.py). Every one defaults off and leaves to_dict when off.
    mlp_act: str = "swiglu"      # S010: "swiglu" or "relu2" (down(relu(up x)^2), no gate)
    multipliers: bool = False    # S011: learnable row and column multipliers on the 7 block matrices, ones at init
    dwa: bool = False            # S013: DenseFormer depth-weighted averaging after every block, identity at init
    hyper_connections: int = 0   # S013: dynamic hyper-connections with this many streams (0 off; >= 2)
    role_segments: list = field(default_factory=list)   # S014: [system, user, assistant, tool] token ids; [] off
    meta_tokens: int = 0         # S015: learnable meta tokens prepended to every document (0 off)
    mos: int = 0                 # S016: mixture-of-softmaxes output with this many components (0 off; >= 2)
    smear_site: str = "raw"      # S020: "raw" (S007's form) or "post_norm" (the smear on the QK-normed key)
    smear_value: bool = False    # S020: values v_t + beta_h * v_(t-1) in the same document as well (beta per KV head)
    path_attn: bool = False      # S021: PaTH attention (path.py) in place of RoPE in every layer; the mask engine only

    def __post_init__(self) -> None:
        assert self.vocab_size > 0 and self.d_model > 0
        assert self.n_layers >= 1, "need at least one core layer"
        assert self.n_heads >= 1 and self.n_kv_heads >= 1
        assert self.n_heads % self.n_kv_heads == 0, \
            f"n_heads ({self.n_heads}) must be a multiple of n_kv_heads ({self.n_kv_heads})"
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"
        assert self.mlp_hidden >= 0
        assert self.n_loops >= 1 and self.n_prelude >= 0 and self.n_coda >= 0
        assert self.loop_order in ("cyclic", "immediate"), self.loop_order
        assert self.qk_share >= 1
        assert self.canon in ("", "A", "C", "AC", "ACD"), \
            f"canon must be '', 'A', 'C', 'AC' or 'ACD', got {self.canon!r}"
        assert self.canon_kernel >= 2, "canon_kernel must be >= 2 (tap 0 is the token itself)"
        assert isinstance(self.forget_gate, bool), f"forget_gate must be true or false, got {self.forget_gate!r}"
        assert isinstance(self.smear_key, bool), f"smear_key must be true or false, got {self.smear_key!r}"
        self._check_batch2()

    def _check_batch2(self) -> None:
        """SCREENS batch 2 values; each flag is one arm, so combinations no screen registers are refused."""
        assert self.mlp_act in ("swiglu", "relu2"), f"mlp_act must be 'swiglu' or 'relu2', got {self.mlp_act!r}"
        for k in ("multipliers", "dwa"):
            assert isinstance(getattr(self, k), bool), f"{k} must be true or false, got {getattr(self, k)!r}"
        for k in ("hyper_connections", "meta_tokens", "mos"):
            v = getattr(self, k)
            assert isinstance(v, int) and not isinstance(v, bool) and v >= 0, f"{k} must be an int >= 0, got {v!r}"
        assert self.hyper_connections != 1, "hyper_connections 1 is refused (the paper: n = 1 does not improve)"
        assert self.mos != 1, "mos 1 is a plain softmax: use 0 (off) or a mixture of >= 2"
        assert not (self.dwa and self.hyper_connections), "dwa and hyper_connections are two arms, not one"
        if self.dwa or self.hyper_connections:
            assert self.n_loops == 1, "dwa / hyper_connections are non-looped forms (P-112; P-111 is the looped bet)"
        r = self.role_segments
        assert isinstance(r, list), f"role_segments must be a list of 4 token ids or [], got {r!r}"
        if r:
            assert len(r) == 4 and len(set(r)) == 4 and all(
                isinstance(i, int) and not isinstance(i, bool) and 0 <= i < self.vocab_size for i in r), \
                f"role_segments must be 4 distinct token ids [system, user, assistant, tool], got {r!r}"
        if self.meta_tokens:
            assert not (self.forget_gate or self.smear_key), "meta_tokens with forget_gate or smear_key is refused"
        assert self.smear_site in ("raw", "post_norm"), f"smear_site must be 'raw' or 'post_norm', got {self.smear_site!r}"
        assert isinstance(self.smear_value, bool), f"smear_value must be true or false, got {self.smear_value!r}"
        if self.smear_site != "raw":           # S020: a site of S007's smear
            assert self.smear_key and self.qk_norm, "smear_site post_norm needs smear_key and qk_norm"
        if self.smear_value:
            assert self.smear_key and not self.kv_tie, "smear_value needs smear_key and refuses kv_tie"
        assert isinstance(self.path_attn, bool), f"path_attn must be true or false, got {self.path_attn!r}"
        if self.path_attn:                     # S021: one change; batch 1's attention-side flags are refused with it
            assert not (self.forget_gate or self.smear_key), "path_attn with forget_gate or smear_key is refused"
            assert not (self.canon or self.qk_share != 1 or self.kv_tie), \
                "path_attn with canon, qk_share or kv_tie is refused"
        if self.canon == "ACD":                # S019: site D sits inside the MLP
            assert self.mlp_hidden > 0, "canon ACD needs an MLP (site D is inside it)"
        on = [k for k, v in (("mlp_act", self.mlp_act != "swiglu"), ("multipliers", self.multipliers), ("dwa", self.dwa),
                             ("hyper_connections", self.hyper_connections), ("role_segments", self.role_segments),
                             ("meta_tokens", self.meta_tokens), ("mos", self.mos), ("canon ACD", self.canon == "ACD"),
                             ("smear_site", self.smear_site != "raw"), ("smear_value", self.smear_value),
                             ("path_attn", self.path_attn)) if v]
        assert len(on) <= 1, f"one batch 2 flag per arm (SCREENS2 B2), got {on}"

    # ------------------------------------------------------------------ #
    # Derived layer bookkeeping (used by both the model and the counter)
    # ------------------------------------------------------------------ #
    @property
    def n_unique(self) -> int:
        return self.n_prelude + self.n_layers + self.n_coda

    @property
    def depth(self) -> int:
        """Effective depth: how many Block applications one forward pass makes."""
        return self.n_prelude + self.n_layers * self.n_loops + self.n_coda

    def schedule(self) -> list[int]:
        """Unique block index for each effective layer, in forward order."""
        pre = list(range(self.n_prelude))
        core_ids = [self.n_prelude + i for i in range(self.n_layers)]
        if self.loop_order == "cyclic":
            core = core_ids * self.n_loops
        else:
            core = [c for c in core_ids for _ in range(self.n_loops)]
        coda = [self.n_prelude + self.n_layers + i for i in range(self.n_coda)]
        return pre + core + coda

    def vr_blocks(self) -> set[int]:
        """Unique blocks that ever run at an effective position > 0. Only these get
        value-residual mixing parameters (Ultra gives them to every layer but the first)."""
        if not self.value_residual:
            return set()
        return {u for pos, u in enumerate(self.schedule()) if pos > 0}

    def qk_owner(self, u: int) -> int:
        """Unique block whose W_q/W_k block u uses (the first of its share group)."""
        return (u // self.qk_share) * self.qk_share

    def canon_sites(self) -> str:
        """Canon sites of width d_model every block has: "A" (before attention), "C" (before the MLP, so only
        when mlp_hidden > 0). S019's site D (inside the MLP, width 2 x mlp_hidden) is canon_d()."""
        return "".join(s for s in self.canon if s == "A" or (s == "C" and self.mlp_hidden > 0))

    def canon_d(self) -> bool:
        """S019: Canon site D on cat(gate, up) inside the MLP (canon "ACD"; config refuses it without an MLP)."""
        return "D" in self.canon and self.mlp_hidden > 0

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if not self.canon:   # S004 off: exactly the pre-flag dict (checkpoint model_cfg, resume
            del d["canon"], d["canon_kernel"]   # and init_from checks against older checkpoints)
        if not self.forget_gate:   # S005 off: the same rule
            del d["forget_gate"]
        if not self.smear_key:     # S007 off: the same rule
            del d["smear_key"]
        for k, off in (("mlp_act", "swiglu"), ("multipliers", False), ("dwa", False), ("hyper_connections", 0),
                       ("role_segments", []), ("meta_tokens", 0), ("mos", 0), ("smear_site", "raw"),
                       ("smear_value", False), ("path_attn", False)):
            if d[k] == off and type(d[k]) is type(off):   # batch 2 off: the same rule
                del d[k]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PlanckConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - valid
        assert not unknown, f"unknown config keys: {sorted(unknown)}"
        return cls(**d)

    def replace(self, **kw) -> "PlanckConfig":
        return dataclasses.replace(self, **kw)
