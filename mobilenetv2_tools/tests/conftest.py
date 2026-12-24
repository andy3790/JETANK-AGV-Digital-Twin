from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from jetank_ml.common import contract

torch.set_num_threads(2)

@pytest.fixture
def spec():
    return contract()


@pytest.fixture
def photo_root():
    """Only read image fixtures from an explicitly supplied or local data tree."""
    import os
    requested = os.getenv("JETANK_TEST_DATA")
    root = Path(requested).resolve(strict=True) if requested else Path(__file__).resolve().parents[2]
    if not requested and not (root / "virtual_track/datasets/jetank_photo_v2_80").is_dir():
        pytest.skip("external photo_v2 fixtures required, set JETANK_TEST_DATA")
    return root
