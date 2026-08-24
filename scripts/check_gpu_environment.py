"""Check the CUDA, FlashAttention2, and FAISS GPU environment.

Run from the repository root:

    uv run python scripts/check_gpu_environment.py

The command exits non-zero if any required GPU component fails.
"""

import os
import sys
import time
import traceback
from collections.abc import Callable


def run(name: str, fn: Callable[[], object]) -> bool:
    """Run one environment check and return whether it passed."""
    print(f"\n=== {name} ===")
    try:
        fn()
    except Exception as exc:
        print(f"FAIL: {exc}")
        traceback.print_exc(limit=3)
        return False

    print("OK")
    return True


def python_test() -> None:
    print(sys.version.replace("\n", " "))


def torch_test() -> None:
    import torch

    print("torch:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")

    props = torch.cuda.get_device_properties(0)
    print("gpu:", props.name, "cc:", f"{props.major}.{props.minor}", "vram:", f"{props.total_memory / 1e9:.1f}GB")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    started = time.time()
    _ = x @ x
    torch.cuda.synchronize()
    print("matmul fp16:", f"{time.time() - started:.3f}s")


def flash_attn_test() -> None:
    import torch

    try:
        from flash_attn import flash_attn_func
    except ImportError:
        from flash_attn.flash_attn_interface import flash_attn_func

    batch, sequence_length, heads, head_dimension = 2, 256, 8, 64
    q = torch.randn(batch, sequence_length, heads, head_dimension, device="cuda", dtype=torch.float16)
    k = torch.randn(batch, sequence_length, heads, head_dimension, device="cuda", dtype=torch.float16)
    v = torch.randn(batch, sequence_length, heads, head_dimension, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    started = time.time()
    output = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
    torch.cuda.synchronize()
    print("out shape:", tuple(output.shape), "time:", f"{time.time() - started:.3f}s")


def faiss_test() -> None:
    os.environ.setdefault("_FAISS_WHEEL_DISABLE_CUDA_PRELOAD", "1")

    import faiss
    import numpy as np

    print("faiss:", faiss.__version__)
    gpu_count = faiss.get_num_gpus()
    print("faiss num_gpus:", gpu_count)
    if gpu_count < 1:
        raise RuntimeError("faiss.get_num_gpus() < 1")

    dimensions, vectors = 64, 20_000
    embeddings = np.random.random((vectors, dimensions)).astype("float32")
    resources = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(resources, 0, faiss.IndexFlatL2(dimensions))
    index.add(embeddings)
    distances, indices = index.search(embeddings[:5], 5)
    print("D[0]:", distances[0], "\nI[0]:", indices[0])


def main() -> int:
    print("Testing Python, PyTorch/CUDA, FlashAttention2, and FAISS GPU")
    checks = [
        run("Python", python_test),
        run("Torch / CUDA", torch_test),
        run("FlashAttention2", flash_attn_test),
        run("FAISS (GPU)", faiss_test),
    ]
    failures = checks.count(False)
    print(f"\n{len(checks) - failures} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
