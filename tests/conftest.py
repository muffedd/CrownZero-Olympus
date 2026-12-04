import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.model import build_model, load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture
def model(cfg):
    return build_model(cfg, seed=cfg["seeds"][0]).eval()


def make_inputs(cfg, batch, seed=123):
    m = cfg["model"]
    g = torch.Generator().manual_seed(seed)
    spatial = torch.rand(batch, m["spatial_channels"], m["height"], m["width"], generator=g)
    global_vec = torch.rand(batch, m["global_dim"], generator=g)
    return spatial, global_vec
