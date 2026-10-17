#!/usr/bin/env python3
"""GPU が bf16 / fp16 / fp32 をどれだけ速く回せるかを確認する (V100 で bf16 を使ってよいかの判断用)。

usage: CUDA_VISIBLE_DEVICES=0 python repro/check_gpu.py
"""
import time

import torch


def bench(dtype, n=4096, iters=20):
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    dt = (time.time() - t) / iters
    return 2 * n ** 3 / dt / 1e12


def main():
    assert torch.cuda.is_available(), "CUDA が使えません"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"device: {name}  compute capability: {cap[0]}.{cap[1]}")
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  arch_list={torch.cuda.get_arch_list()}")
    try:
        print("is_bf16_supported (native):", torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        print("is_bf16_supported:", torch.cuda.is_bf16_supported())
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        try:
            print(f"  matmul {str(dt):15s} {bench(dt):6.1f} TFLOPS")
        except Exception as e:  # noqa: BLE001
            print(f"  matmul {str(dt):15s} FAILED: {type(e).__name__}: {e}")
    # attention (SDPA) が bf16 で動くか
    try:
        q = torch.randn(4, 16, 1024, 128, device="cuda", dtype=torch.bfloat16)
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.cuda.synchronize()
        print("  SDPA bf16: OK")
    except Exception as e:  # noqa: BLE001
        print(f"  SDPA bf16: FAILED: {type(e).__name__}: {e}")
    print("free/total GiB:", [round(x / 2**30, 1) for x in torch.cuda.mem_get_info(0)])


if __name__ == "__main__":
    main()
