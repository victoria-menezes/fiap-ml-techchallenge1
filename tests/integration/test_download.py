from __future__ import annotations

from pathlib import Path

import pytest

from telco_churn.data import download


@pytest.mark.integration
def test_can_download_from_kaggle(tmp_path: Path) -> None:
    """
    Checks that the real dataset can be downloaded from Kaggle.

    Parameters
    ---
    tmp_path : Path
        Temporary folder provided by pytest

    Returns
    ---
    None
    """
    # force=True skips the local cache, so Kaggle is really contacted.
    # The download function also verifies the checksum.
    result: Path = download.download_churn_data(tmp_path, force=True)

    assert result.is_file()