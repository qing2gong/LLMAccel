class PagedKVCache:
    def __init__(self, block_manager):
        self.block_manager = block_manager
        self.num_layers = block_manager.num_layers
        self.block_size = block_manager.block_size

        # Per layer: physical block IDs
        self.block_tables = [[] for _ in range(self.num_layers)]

        # Number of tokens already stored for this request
        self.seq_len = 0

    def get_block_tables(self):
        return self.block_tables

    def update(self, new_kv, batch_index):
        """
        new_kv:
          [
            (K_layer, V_layer), ...
          ]

        Each K_layer/V_layer shape:
          [batch, heads, 1, head_dim]
        """
        token_pos = self.seq_len
        block_offset = token_pos % self.block_size

        for layer_id in range(self.num_layers):
            # Allocate a new block if this is the first token
            # or if the current block is full.
            if len(self.block_tables[layer_id]) == 0 or block_offset == 0:
                new_block_id = self.block_manager.allocate_block()
                self.block_tables[layer_id].append(new_block_id)

            current_block_id = self.block_tables[layer_id][-1]

            k_batch, v_batch = new_kv[layer_id]

            # Slice token for this request
            k_token = k_batch[batch_index, :, 0, :]   # [heads, head_dim]
            v_token = v_batch[batch_index, :, 0, :]   # [heads, head_dim]

            self.block_manager.write_token(
                layer_id=layer_id,
                block_id=current_block_id,
                offset=block_offset,
                k_token=k_token,
                v_token=v_token,
            )

        self.seq_len += 1

    def free(self):
        for layer_blocks in self.block_tables:
            self.block_manager.free_request_blocks(layer_blocks)
        self.block_tables = [[] for _ in range(self.num_layers)]
        self.seq_len = 0
