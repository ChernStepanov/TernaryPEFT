# SPDX-License-Identifier: Apache-2.0
"""Deterministic, epoch-cycling samplers for small SFT datasets."""
from __future__ import annotations

import random
from collections.abc import Iterator


def iter_cycled_indices(length: int, steps: int, seed: int) -> Iterator[tuple[int, int, int]]:
    """Yield ``(epoch, position, index)`` with shuffled, no-replacement epochs.

    Unlike drawing each example independently with replacement, this guarantees
    that a run of at least ``length`` steps observes every row once. Recreating
    the iterator with the same arguments is deterministic, which also lets a
    resumed run skip its already completed steps and recover its data position.
    """
    if length < 1:
        raise ValueError("dataset length must be positive")
    if steps < 0:
        raise ValueError("steps must be non-negative")
    rng = random.Random(seed)
    yielded = 0
    epoch = 0
    while yielded < steps:
        order = list(range(length))
        rng.shuffle(order)
        for position, index in enumerate(order):
            if yielded >= steps:
                break
            yield epoch, position, index
            yielded += 1
        epoch += 1
