"""Reconstruct the R 4.x Mersenne-Twister / Rejection allocation for a rare binary outcome."""
import numpy as np


class RSampler:
    def __init__(self, seed):
        # R seeds its MT state differently from numpy.random.seed.
        state = int(seed)
        for _ in range(50):
            state = (69069 * state + 1) % (2 ** 32)
        seeds = []
        for _ in range(625):
            state = (69069 * state + 1) % (2 ** 32)
            seeds.append(state)
        self.generator = np.random.RandomState()
        self.generator.set_state(('MT19937', np.array(seeds[1:], dtype=np.uint32), 624, 0, 0))

    def sample(self, values, size, replace=False):
        remaining = list(values)
        chosen = []
        for _ in range(size):
            bits = (len(remaining) - 1).bit_length()
            while True:
                random_bits = 0
                for _ in range(0, bits + 1, 16):
                    word = int(self.generator.randint(2 ** 32, dtype=np.uint32))
                    random_bits = (random_bits << 16) + (word >> 16)
                index = random_bits & ((1 << bits) - 1)
                if index < len(remaining):
                    break
            chosen.append(remaining[index])
            if not replace:
                remaining[index] = remaining[-1]
                remaining.pop()
        return np.array(chosen)


def caret_binary_folds(labels, groups=5, seed=42):
    """caret::createFolds with a *numeric* rare binary y puts both values in one bin."""
    labels = np.asarray(labels)
    breaks = np.unique(np.quantile(labels, np.linspace(0, 1, 5)))
    if list(breaks) != [0, 1]:
        raise ValueError('This reconstruction expects quantiles to yield just the endpoints 0 and 1.')
    rng = RSampler(seed)
    repeats, extras = divmod(len(labels), groups)
    ids = list(range(groups)) * repeats
    ids.extend(rng.sample(range(groups), extras))
    return rng.sample(ids, len(ids))


def glmnet_folds(size, groups=10, seed=42):
    ids = np.arange(size) % groups
    return RSampler(seed).sample(ids, size)
