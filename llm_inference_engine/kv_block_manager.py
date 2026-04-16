import torch
from collections import deque
# import random


class KVBlockManager:
    def __init__(self, num_layers, num_heads, head_dim, block_size, max_blocks):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_blocks = max_blocks

        # Per layer block pools
        # shape: [max_blocks, heads, block_size, head_dim]
        self.k_blocks = [
            torch.zeros(max_blocks, num_heads, block_size, head_dim)
            for _ in range(num_layers)
        ]
        self.v_blocks = [
            torch.zeros(max_blocks, num_heads, block_size, head_dim)
            for _ in range(num_layers)
        ]

        self.free_blocks = deque(range(max_blocks))

    def allocate_block(self):
        if not self.free_blocks:
            raise RuntimeError("Out of KV blocks")
        return self.free_blocks.popleft()

    def free_request_blocks(self, block_ids):
        for block_id in block_ids:
            self.free_blocks.append(block_id)

    def write_token(self, layer_id, block_id, offset, k_token, v_token):
        """
        k_token, v_token shape: [heads, head_dim]
        """
        self.k_blocks[layer_id][block_id, :, offset, :] = k_token
        self.v_blocks[layer_id][block_id, :, offset, :] = v_token

    def debug_free_block_count(self):
        return len(self.free_blocks)
