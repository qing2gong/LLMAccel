from collections import deque


class Scheduler:
    def __init__(self, max_batch_size=3):
        self.waiting_queue = deque()
        self.active_requests = []
        self.max_batch_size = max_batch_size

    def add_request(self, request):
        self.waiting_queue.append(request)

    def admit_requests(self):
        while len(self.active_requests) < self.max_batch_size and self.waiting_queue:
            req = self.waiting_queue.popleft()
            self.active_requests.append(req)

    def remove_finished(self):
        still_active = []
        finished = []

        for req in self.active_requests:
            if req.finished:
                finished.append(req)
            else:
                still_active.append(req)

        self.active_requests = still_active
        return finished
