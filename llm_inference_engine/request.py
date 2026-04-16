class Request:
    def __init__(self, tokens, kv_cache, name="req", max_new_tokens=6):
        self.tokens = list(tokens)
        self.kv_cache = kv_cache
        self.finished = False
        self.name = name
        self.max_new_tokens = max_new_tokens
        self.generated = 0
        self.prefilled = False
        