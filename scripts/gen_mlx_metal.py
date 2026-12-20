"""Regenerate the vendored MLX Metal sources (the mlx_metal attention kernel): crowdgpt/client/model/mlx_metal_source.py.

    git clone https://github.com/ml-explore/mlx /tmp/mlx && git -C /tmp/mlx checkout <commit>
    python3 scripts/gen_mlx_metal.py /tmp/mlx

Flattens MLX's steel attention forward, its steel GEMM and its SDPA backward helper kernels (MIT, Apple)
into four strings for torch.mps.compile_shader and rewrites the block between the GENERATED markers in
the module. Each header is inlined once; comments and blank lines are dropped. Function constants and
kernel parameters become compile-time values that kernels.py fills in per shape (placeholders MLXA_* for
the attention forward, MLXG_* for the GEMM)."""

import os
import re
import subprocess
import sys

ROOT = sys.argv[1]
K = "mlx/backend/metal/kernels/"
CLIENT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "crowdgpt", "client", "model", "mlx_metal_source.py"
)
BEGIN = "# --- BEGIN GENERATED: scripts/gen_mlx_metal.py (do not edit by hand) ---\n"
END = "# --- END GENERATED: scripts/gen_mlx_metal.py ---\n"


def flatten(rels, seen):
    def inline(rel):
        if rel in seen:
            return ""
        seen.add(rel)
        out = []
        with open(os.path.join(ROOT, rel)) as fh:
            lines = fh.readlines()
        for line in lines:
            m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
            if m:
                out.append(inline(m.group(1)))
                continue
            if line.strip() == "#pragma once":
                continue
            out.append(line)
        return "".join(out)

    return "".join(inline(r) for r in rels)


def strip(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"(?m)^\s*//.*\n", "", src)
    src = re.sub(r"(?m)(\S)\s+//[^\"\n]*$", r"\1", src)
    return "\n".join(l.rstrip() for l in src.splitlines() if l.strip()) + "\n"


def sub1(src, old, new):
    assert src.count(old) == 1, old[:80]
    return src.replace(old, new)


def common():
    return flatten([K + "utils.h"], set())


def attention():
    src = flatten([K + "steel/attn/kernels/steel_attention.h"], {K + "utils.h"} | _common_seen())
    src = src[
        : src.index("template <\n    typename T,\n    int BQ,\n    int BK,\n    int BD,\n    int WM,")
    ]  # drop attention_split
    for name, val in (
        ("align_Q", "true"),
        ("align_K", "true"),
        ("has_mask", "false"),
        ("do_causal", "true"),
        ("has_sinks", "false"),
        ("save_lse", "true"),
    ):
        src, n = re.subn(
            rf"constant bool {name} \[\[function_constant\(\d+\)\]\];", f"constant constexpr bool {name} = {val};", src
        )
        assert n == 1, name
    src, n = re.subn(
        r"constant int window_size \[\[function_constant\(\d+\)\]\];", "constant constexpr int window_size = 0;", src
    )
    assert n == 1
    sig = re.search(
        r"    const constant AttnParams\* params \[\[buffer\(4\)\]\],.*?device float\* lse \[\[buffer\(8\), function_constant\(save_lse\)\]\],\n",
        src,
        re.DOTALL,
    )
    src = src.replace(sig.group(0), "    device float* lse [[buffer(4)]],\n")
    src = sub1(
        src,
        "  // Pacifying compiler\n  (void)lid;\n",
        "  (void)lid;\n  const constant AttnParams* params = &MLXA_PARAMS;\n"
        "  const constant AttnMaskParams* mask_params = nullptr; const device MaskType* mask = nullptr;\n"
        "  const device T* sinks = nullptr;\n",
    )
    return sub1(src, "constant constexpr bool align_Q", "MLXA_PRELUDE\nconstant constexpr bool align_Q")


def gemm():
    src = flatten(
        [K + "steel/gemm/gemm.h", K + "steel/gemm/kernels/steel_gemm_fused.h"], {K + "utils.h"} | _common_seen()
    )
    for name in ("has_batch", "use_out_source", "do_axpby", "align_M", "align_N", "align_K"):
        src, n = re.subn(
            rf"constant bool {name} \[\[function_constant\(\d+\)\]\];",
            f"constant constexpr bool {name} = MLXG_{name.upper()};",
            src,
        )
        assert n == 1, name
    for old in (
        "    const device T* C [[buffer(2), function_constant(use_out_source)]],\n",
        "    const constant GEMMParams* params [[buffer(4)]],\n",
        "    const constant GEMMAddMMParams* addmm_params [[buffer(5), function_constant(use_out_source)]],\n",
        "    const constant int* batch_shape [[buffer(6), function_constant(has_batch)]],\n",
        "    const constant int64_t* batch_strides [[buffer(7), function_constant(has_batch)]],\n",
    ):
        src = sub1(src, old, "")
    src = sub1(src, "device T* D [[buffer(3)]],", "device T* D [[buffer(2)]],")
    src = sub1(
        src,
        "  // Pacifying compiler\n  (void)lid;\n\n  using gemm_kernel",
        "  (void)lid;\n"
        "  const constant GEMMParams* params = &MLXG_PARAMS;\n"
        "  const constant int* batch_shape = MLXG_BSHAPE; const constant int64_t* batch_strides = MLXG_BSTRIDES;\n"
        "  const device T* C = nullptr; const constant GEMMAddMMParams* addmm_params = nullptr;\n\n  using gemm_kernel",
    )
    return sub1(src, "constant constexpr bool has_batch", "MLXG_PRELUDE\nconstant constexpr bool has_batch")


def vjp():
    with open(os.path.join(ROOT, K + "scaled_dot_product_attention_vjp.metal")) as fh:
        src = fh.read().split("// Instantiations")[0]
    src = sub1(src, '#include "mlx/backend/metal/kernels/utils.h"', "")
    return src + (
        'instantiate_kernel("sdpa_vjp_ds", sdpa_vjp_ds, float, float);\n'
        'instantiate_kernel("sdpa_vjp_reduce_add", sdpa_vjp_reduce, float, float, true);\n'
        'instantiate_kernel("sdpa_vjp_reduce_set", sdpa_vjp_reduce, float, float, false);\n'
    )


_CS = []


def _common_seen():
    if not _CS:
        s = set()
        flatten([K + "utils.h"], s)
        _CS.append(s)
    return set(_CS[0])


rev = subprocess.run(
    ["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
).stdout.strip()
with open(os.path.join(ROOT, "LICENSE")) as fh:
    lic = fh.read().strip()
parts = {"_MLX_COMMON": common(), "_MLX_ATTN": attention(), "_MLX_GEMM": gemm(), "_MLX_VJP": vjp()}
block = [BEGIN, f"# Vendored from https://github.com/ml-explore/mlx at {rev}, under this licence:\n#\n"]
block += [f"#   {l}".rstrip() + "\n" for l in lic.splitlines()]
for name, src in parts.items():
    s = strip(src)
    # Double quotes, as ruff format writes them, so a regenerated file is already formatted.
    assert '"""' not in s and not s.rstrip().endswith((chr(92), '"')), name
    block.append(f'{name} = r"""\n{s}"""\n')
block.append(END)
with open(CLIENT) as fh:
    text = fh.read()
a, b = text.index(BEGIN), text.index(END) + len(END)
with open(CLIENT, "w") as fh:
    fh.write(text[:a] + "".join(block) + text[b:])
print({n: len(strip(s)) for n, s in parts.items()}, "total", sum(len(strip(s)) for s in parts.values()))
