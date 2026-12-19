import copy
from pathlib import Path

import numpy as np
import pytest

from benchgap.config import load_config
from benchgap.trace import Window, normalise

ROOT = Path(__file__).parent.parent


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config(ROOT / "configs/experiment.yaml"))


def make_window(n=600, seed=0, name="w0"):
    rng = np.random.default_rng(seed)
    ts = np.cumsum(rng.gamma(0.4, 2.5, n))
    inp = np.clip(rng.lognormal(6.2, 0.8, n).astype(int), 5, 3000)
    out = np.clip(rng.lognormal(5.2, 0.7, n).astype(int), 1, 1000)
    return Window(name, 0, normalise(ts), inp, out, 1.0, 0.5, 2.0)


@pytest.fixture
def window():
    return make_window()
