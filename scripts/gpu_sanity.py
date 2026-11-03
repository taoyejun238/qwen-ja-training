"""Container sanity check on a compute node (launch with torchrun --nproc-per-node 8).

1. bf16 matmul vs fp32 reference (cuBLAS)
2. Transformer Engine Linear forward + backward (TE kernels; fp8 is not used on A100)
3. NCCL all-reduce across all ranks + bus bandwidth
4. A Triton kernel (JIT-compiled to PTX -> cubin, the step most likely to break on an old driver)
"""
import os
import time

import torch
import torch.distributed as dist


def log(msg):
    if int(os.environ.get("RANK", 0)) == 0:
        print(msg, flush=True)


def check_matmul():
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    ref = a @ b
    out = (a.bfloat16() @ b.bfloat16()).float()
    rel = ((out - ref).norm() / ref.norm()).item()
    torch.cuda.synchronize()
    t = time.time()
    x, y = a.bfloat16(), b.bfloat16()
    for _ in range(50):
        x @ y
    torch.cuda.synchronize()
    tflops = 50 * 2 * 4096**3 / (time.time() - t) / 1e12
    log(f"[matmul] bf16 rel err {rel:.2e}, {tflops:.0f} TFLOP/s")
    assert rel < 1e-2


def check_te():
    import transformer_engine
    import transformer_engine.pytorch as te

    lin = te.Linear(1024, 4096, bias=True, params_dtype=torch.bfloat16).cuda()
    x = torch.randn(8, 2048, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = lin(x)
    y.float().pow(2).mean().backward()
    ref = x.detach().float() @ lin.weight.detach().float().t() + lin.bias.detach().float()
    rel = ((y.float() - ref).norm() / ref.norm()).item()
    log(f"[TE {transformer_engine.__version__}] Linear fwd rel err {rel:.2e}, "
        f"grad finite: {torch.isfinite(x.grad).all().item() and torch.isfinite(lin.weight.grad).all().item()}")
    assert rel < 1e-2 and torch.isfinite(lin.weight.grad).all()


def check_nccl():
    world = dist.get_world_size()
    n = 256 * 1024 * 1024 // 2  # 256 MB of bf16
    x = torch.ones(n, device="cuda", dtype=torch.bfloat16)
    dist.all_reduce(x)
    assert x[0].item() == world, x[0].item()
    for _ in range(3):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t = time.time()
    iters = 10
    for _ in range(iters):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = (time.time() - t) / iters
    busbw = 2 * (world - 1) / world * n * 2 / dt / 1e9
    log(f"[NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}] all-reduce 256MB x{world}: {dt*1e3:.2f} ms, busbw {busbw:.0f} GB/s")


import triton  # noqa: E402  (module level: @triton.jit resolves `tl` from the module globals)
import triton.language as tl  # noqa: E402


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)


def check_triton():
    x = torch.randn(10000, device="cuda")
    y = torch.randn(10000, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(10000, 1024),)](x, y, out, 10000, BLOCK=1024)
    assert torch.allclose(out, x + y)
    log(f"[triton {triton.__version__}] JIT kernel OK")


if __name__ == "__main__":
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    log(f"torch {torch.__version__}, CUDA {torch.version.cuda}, device {torch.cuda.get_device_name()}, "
        f"cap {torch.cuda.get_device_capability()}, arch list {torch.cuda.get_arch_list()}")
    for name, fn in [("matmul", check_matmul), ("te", check_te), ("triton", check_triton), ("nccl", check_nccl)]:
        try:
            fn()
        except Exception as e:  # report every failure instead of stopping at the first
            print(f"[rank {dist.get_rank()}] {name} FAILED: {type(e).__name__}: {e}", flush=True)
    dist.barrier()
    log("SANITY DONE")
    dist.destroy_process_group()
