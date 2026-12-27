import pytest
from pathlib import Path

import telco_churn.utils.paths as paths

@pytest.fixture
def mock_project_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """
    Makes the temporary test folder act as the project root.

    Parameters
    ---
    monkeypatch : pytest.MonkeyPatch
        Used to temporarily replace get_project_root
    tmp_path : Path
        The temporary folder for the current test

    Returns
    ---
    Path
    """

    def fake_get_project_root(depth: int = 3) -> Path:
        """
        Returns the temporary folder instead of the real project root.

        Parameters
        ---
        depth : int
            Ignored, only here to match the real function

        Returns
        ---
        Path
        """
        return tmp_path

    monkeypatch.setattr(paths, 'get_project_root', fake_get_project_root)
    return tmp_path