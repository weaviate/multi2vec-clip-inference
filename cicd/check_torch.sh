#!/usr/bin/env bash
# Checks that the active venv's torch sees the GPU and computes the same results
# on it as on the CPU. Run it from an activated venv: ./cicd/check_torch.sh
# Set PYTHON to use another interpreter. Exits with 1 if any check fails.

set -euo pipefail

PYTHON="${PYTHON:-python}"

"$PYTHON" - <<'EOF'
import sys
import warnings

warnings.simplefilter("always")

import torch
import torch.nn.functional as F

failed = []

def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not ok:
        failed.append(name)

print("== environment")
print(f"  python:       {sys.version.split()[0]}")
print(f"  torch:        {torch.__version__}")
print(f"  built cuda:   {torch.version.cuda}")
print(f"  cudnn:        {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}")

print("== cuda")
check("cuda available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("\nGPU not usable, skipping GPU checks")
    sys.exit(1)

major, minor = torch.cuda.get_device_capability(0)
arch_list = torch.cuda.get_arch_list()
print(f"  device:       {torch.cuda.get_device_name(0)}")
print(f"  capability:   {major}.{minor}")
print(f"  arch list:    {' '.join(arch_list)}")
total = torch.cuda.get_device_properties(0).total_memory
print(f"  memory:       {total / 2**30:.1f} GiB")
if f"sm_{major}{minor}" not in arch_list:
    print(f"  note: sm_{major}{minor} is not in the arch list, kernels run from a compatible arch")

print("== GPU vs CPU (float32)")
torch.manual_seed(0)
cuda = torch.device("cuda")
# TF32 would round inputs to 10 mantissa bits and blur the comparison.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def compare(name, fn, *inputs, tol):
    try:
        cpu = fn(*inputs)
        gpu = fn(*(t.to(cuda) for t in inputs)).cpu()
        torch.cuda.synchronize()
        diff = (cpu - gpu).abs().max().item()
        check(name, diff <= tol, f"max diff {diff:.3g} (tol {tol:g})")
    except Exception as e:
        check(name, False, f"{type(e).__name__}: {e}")

a, b = torch.randn(512, 512), torch.randn(512, 512)
compare("matmul", torch.matmul, a, b, tol=1e-2)
compare("elementwise", lambda x, y: x * y + x, a, b, tol=1e-5)
compare("softmax", lambda x: torch.softmax(x, dim=-1), a, tol=1e-5)
compare("layer_norm", lambda x: F.layer_norm(x, x.shape[-1:]), a, tol=1e-4)
compare("gelu", F.gelu, a, tol=1e-5)
compare("rms_norm", lambda x: F.rms_norm(x, x.shape[-1:]), a, tol=1e-4)

img, w2d = torch.randn(2, 3, 224, 224), torch.randn(16, 3, 3, 3)
compare("conv2d", F.conv2d, img, w2d, tol=1e-3)
# Qwen3-VL's vision patch embedding is a 3D convolution.
vid, w3d = torch.randn(1, 3, 2, 112, 112), torch.randn(16, 3, 2, 14, 14)
compare("conv3d", lambda x, w: F.conv3d(x, w, stride=(2, 14, 14)), vid, w3d, tol=1e-3)

q, k, v = (torch.randn(2, 8, 128, 64) for _ in range(3))
compare("attention", F.scaled_dot_product_attention, q, k, v, tol=1e-4)
compare("causal attention", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True), q, k, v, tol=1e-4)

print("== half precision on GPU (vs float32 CPU)")
for dtype, tol in ((torch.float16, 0.5), (torch.bfloat16, 2.0)):
    name = str(dtype).removeprefix("torch.")
    try:
        ref = a @ b
        out = (a.to(cuda, dtype) @ b.to(cuda, dtype)).float().cpu()
        diff = (ref - out).abs().max().item()
        check(f"matmul {name}", diff <= tol, f"max diff {diff:.3g} (tol {tol:g})")
    except Exception as e:
        check(f"matmul {name}", False, f"{type(e).__name__}: {e}")

print("== memory")
try:
    x = torch.empty(256 * 2**20, dtype=torch.uint8, device=cuda)  # 256 MiB
    x.fill_(1)
    check("allocate 256 MiB", x.sum().item() == x.numel())
    del x
    torch.cuda.empty_cache()
except Exception as e:
    check("allocate 256 MiB", False, f"{type(e).__name__}: {e}")

print()
if failed:
    print(f"FAILED: {', '.join(failed)}")
    sys.exit(1)
print("All checks passed")
EOF
