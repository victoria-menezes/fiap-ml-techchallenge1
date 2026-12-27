from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from telco_churn.data import download

CONTENT: bytes = b'fake spreadsheet bytes'
CONTENT_SHA256: str = hashlib.sha256(CONTENT).hexdigest()


@pytest.fixture
def fake_kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """
    Replaces the Kaggle download with a local folder holding a fake file.

    Parameters
    ---
    tmp_path : Path
        Temporary folder provided by pytest
    monkeypatch : pytest.MonkeyPatch
        Pytest tool that undoes the replacement after each test

    Returns
    ---
    MagicMock
    """
    cache_dir: Path = tmp_path / 'cache'
    cache_dir.mkdir()
    (cache_dir / download.FILE_NAME).write_bytes(CONTENT)
    mock: MagicMock = MagicMock(return_value=str(cache_dir))
    monkeypatch.setattr(download.kagglehub, 'dataset_download', mock)
    return mock


@pytest.fixture
def output_path(tmp_path: Path) -> Path:
    """
    Gives a destination folder that does not exist yet.

    Parameters
    ---
    tmp_path : Path
        Temporary folder provided by pytest

    Returns
    ---
    Path
    """
    return tmp_path / 'raw'


def test_sha256_reads_all_chunks(tmp_path: Path) -> None:
    """Checks that reading in small pieces gives the right fingerprint."""
    path: Path = tmp_path / 'file.bin'
    path.write_bytes(CONTENT)
    assert download.sha256_of_file(path, chunk_size=4) == CONTENT_SHA256


def test_downloads_and_copies(fake_kaggle: MagicMock, output_path: Path) -> None:
    """Checks the normal download."""
    result: Path = download.download_churn_data(output_path, expected_sha256=CONTENT_SHA256)
    assert result.read_bytes() == CONTENT
    fake_kaggle.assert_called_once()


def test_existing_file_skips_download(fake_kaggle: MagicMock, output_path: Path) -> None:
    """Checks that a manually placed file works without Kaggle."""
    output_path.mkdir()
    (output_path / download.FILE_NAME).write_bytes(CONTENT)
    download.download_churn_data(output_path, expected_sha256=CONTENT_SHA256)
    fake_kaggle.assert_not_called()


def test_existing_wrong_file_is_rejected(fake_kaggle: MagicMock, output_path: Path) -> None:
    """Checks that a wrong manual file is reported and not deleted."""
    output_path.mkdir()
    output_file: Path = output_path / download.FILE_NAME
    output_file.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        download.download_churn_data(output_path, expected_sha256=CONTENT_SHA256)
    assert output_file.read_bytes() == b'wrong'


def test_bad_download_keeps_old_file(fake_kaggle: MagicMock, output_path: Path) -> None:
    """Checks that a bad forced download leaves the old file alone."""
    output_path.mkdir()
    output_file: Path = output_path / download.FILE_NAME
    output_file.write_bytes(b'old')
    with pytest.raises(ValueError):
        download.download_churn_data(output_path, force=True, expected_sha256='0' * 64)
    assert output_file.read_bytes() == b'old'
    assert list(output_path.iterdir()) == [output_file]


@pytest.mark.parametrize('error', [requests.HTTPError, requests.ConnectionError, requests.Timeout])
def test_network_errors_give_manual_steps(
    fake_kaggle: MagicMock, output_path: Path, error: type[requests.RequestException]
) -> None:
    """Checks that download failures explain what to do next."""
    fake_kaggle.side_effect = error('boom')
    with pytest.raises(download.DatasetUnavailableError, match='Manual option'):
        download.download_churn_data(output_path)


def test_missing_file_in_download(
    fake_kaggle: MagicMock, output_path: Path, tmp_path: Path
) -> None:
    """Checks the error when the dataset lacks the expected file."""
    (tmp_path / 'cache' / download.FILE_NAME).unlink()
    with pytest.raises(FileNotFoundError):
        download.download_churn_data(output_path)