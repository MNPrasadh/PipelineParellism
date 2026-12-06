import time

import torch
import torch.distributed as dist

from comms import PipelineComms, init_distributed


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_send_and_dot(pc, rank, world_size, device, shape=(1024, 1024), dtype=torch.float32):
    """Measure time to send/receive a tensor across pipeline ranks and compute its dot product."""
    dist.barrier()

    send_ms = None
    recv_ms = None

    if rank == 0:
        tensor = torch.randn(shape, dtype=dtype, device=device)

        _sync(device)
        t0 = time.perf_counter()
        pc.send_forward(tensor)
        _sync(device)
        send_ms = (time.perf_counter() - t0) * 1000

    elif rank < world_size - 1:
        _sync(device)
        t0 = time.perf_counter()
        tensor = pc.recv_forward(shape, device, dtype=dtype)
        _sync(device)
        recv_ms = (time.perf_counter() - t0) * 1000

        _sync(device)
        t0 = time.perf_counter()
        pc.send_forward(tensor)
        _sync(device)
        send_ms = (time.perf_counter() - t0) * 1000

    else:
        _sync(device)
        t0 = time.perf_counter()
        tensor = pc.recv_forward(shape, device, dtype=dtype)
        _sync(device)
        recv_ms = (time.perf_counter() - t0) * 1000

    # Time the dot product of the tensor with itself
    flat = tensor.reshape(-1)
    _sync(device)
    t0 = time.perf_counter()
    dot_result = torch.dot(flat, flat)
    _sync(device)
    dot_ms = (time.perf_counter() - t0) * 1000

    parts = [f"[Rank {rank} | {device}]"]
    if recv_ms is not None:
        parts.append(f"recv: {recv_ms:.3f} ms")
    if send_ms is not None:
        parts.append(f"send: {send_ms:.3f} ms")
    parts.append(f"dot: {dot_ms:.3f} ms (value={dot_result.item():.2f})")
    print(" | ".join(parts), flush=True)

    return {
        "rank": rank,
        "send_ms": send_ms,
        "recv_ms": recv_ms,
        "dot_ms": dot_ms,
        "dot_result": dot_result.item(),
    }


if __name__ == "__main__":
    rank, world_size, device = init_distributed()
    pc = PipelineComms(rank, world_size)

    benchmark_send_and_dot(pc, rank, world_size, device, shape=(1024, 1024))

    dist.destroy_process_group()