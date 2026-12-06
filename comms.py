import os

import torch
import torch.distributed as dist

def init_distributed():

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")

    elif torch.cpu.is_available():
        device = torch.device("cpu")

    else:
        exit()

    if torch.cuda.is_available():
        dist.init_process_group(
            backend="nccl", world_size=world_size, rank=rank, device_id=device
        )

    else:
        dist.init_process_group(
            backend="gloo", world_size=world_size, rank=rank
        )

    return rank, world_size, device

class PipelineComms:
    def __init__(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size

        self.prev_rank = rank - 1 if rank > 0 else None
        self.next_rank = rank + 1 if rank < world_size - 1 else None

    def send_forward(self, tensor):
        dist.send(tensor.contiguous(), dst=self.next_rank)

    def recv_forward(self, shape, device, dtype=torch.float32):
        tensor = torch.zeros(shape, dtype=dtype, device=device)
        dist.recv(tensor.contiguous(), src=self.prev_rank)

        return tensor

    def send_backward(self, tensor):
        dist.send(tensor.contiguous(), dst=self.prev_rank)

    def recv_backward(self, shape, device, dtype=torch.float32):
        tensor = torch.zeros(shape, dtype=dtype, device=device)
        dist.recv(tensor=tensor, src=self.next_rank)

        return tensor

    def isend_forward(self, tensor):
        return dist.isend(tensor.contiguous(), dst=self.next_rank)