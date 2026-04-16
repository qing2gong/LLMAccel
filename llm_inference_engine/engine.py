import torch


class InferenceEngine:
    def __init__(self, model, eos_token):
        self.model = model
        self.eos_token = eos_token

    def prefill(self, request, metrics=None):
        """
        Process the initial prompt tokens.
        In a real system, this would run the full prompt through the model
        and populate the KV cache. Here we simulate that by stepping through
        all prompt tokens except the last one.
        """
        prompt_tokens = request.tokens[:-1]

        for token in prompt_tokens:
            input_ids = torch.tensor([[token]])
            block_tables = [request.kv_cache.get_block_tables()]
            _, new_kv = self.model(input_ids, block_tables)
            request.kv_cache.update(new_kv, batch_index=0)

        request.prefilled = True

        if metrics is not None:
            metrics.record_prefill(len(prompt_tokens))

    def decode_step(self, active_requests, free_blocks=None, metrics=None):
        if not active_requests:
            return []

        batch_input_ids = []
        batch_block_tables = []

        for req in active_requests:
            batch_input_ids.append(req.tokens[-1])
            batch_block_tables.append(req.kv_cache.get_block_tables())

        input_ids = torch.tensor(batch_input_ids).unsqueeze(1)

        logits, new_kv = self.model(input_ids, batch_block_tables)

        finished_requests = []

        for i, req in enumerate(active_requests):
            next_token = torch.argmax(logits[i]).item()
            req.tokens.append(next_token)
            req.generated += 1
            req.kv_cache.update(new_kv, i)

            if next_token == self.eos_token or req.generated >= req.max_new_tokens:
                req.finished = True
                finished_requests.append(req)
                
        if metrics is not None:
            metrics.record_decode_step(
                batch_size=len(active_requests),
                free_blocks=free_blocks)
        
        return finished_requests
