import torch

class DummyModel:
    def __init__(self, num_layers=2, vocab_size=10, num_heads=2, head_dim=4):
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        self.head_dim = head_dim

    def __call__(self, input_ids, block_tables_batch):
        """
        input_ids shape: [batch, 1]

        block_tables_batch is included to mimic real systems,
        though this dummy model does not use it.
        """
        batch_size = input_ids.shape[0]

        logits = torch.rand(batch_size, self.vocab_size)

        new_kv = []
        for _ in range(self.num_layers):
            k = torch.rand(batch_size, self.num_heads, 1, self.head_dim)
            v = torch.rand(batch_size, self.num_heads, 1, self.head_dim)
            new_kv.append((k, v))

        return logits, new_kv