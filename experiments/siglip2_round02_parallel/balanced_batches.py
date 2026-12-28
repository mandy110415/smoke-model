"""Fixed-budget balanced batch schedule with deterministic class-wise cycles."""
import random


class BalancedBatchSampler:
    def __init__(self, labels, batch_size, steps_per_epoch, seed):
        if batch_size < 2 or batch_size % 2 or steps_per_epoch < 1:
            raise ValueError("Batch size must be positive/even and steps must be positive.")
        self.groups = [[i for i, y in enumerate(labels) if y == c] for c in (0, 1)]
        if not all(self.groups) or sum(map(len, self.groups)) != len(labels):
            raise ValueError("Both binary classes required.")
        self.half = batch_size // 2
        self.steps = steps_per_epoch
        self.rngs = [random.Random(seed + c) for c in (0, 1)]
        self.order_rng = random.Random(seed + 100)
        self.pools = [[], []]
        self.cursors = [0, 0]

    def __len__(self):
        return self.steps

    def _take(self, c):
        if self.cursors[c] >= len(self.pools[c]):
            self.pools[c] = self.groups[c].copy()
            self.rngs[c].shuffle(self.pools[c])
            self.cursors[c] = 0
        i = self.pools[c][self.cursors[c]]
        self.cursors[c] += 1
        return i

    def __iter__(self):
        for _ in range(self.steps):
            batch = [self._take(c) for c in (0, 1) for _ in range(self.half)]
            self.order_rng.shuffle(batch)
            yield batch
