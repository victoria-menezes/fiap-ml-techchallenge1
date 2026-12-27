from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import shutil

import requests
import kagglehub
from kagglehub.exceptions import KaggleApiHTTPError

from telco_churn.utils.paths import get_strpath_from_root

logger : logging.Logger = logging.getLogger(__name__)

KAGGLE_DATASET : str = 'yeanzc/telco-customer-churn-ibm-dataset'
FILE_NAME : str = 'Telco_customer_churn.xlsx'

EXPECTED_SHA256 : str | None = '1bcbc0ccc9b352175216979102628e579cfbde2c3ff57b005de168a433122640'

class DatasetUnavailableError(RuntimeError):
    """The dataset could not be downloaded from Kaggle."""

def sha256_of_file(
        path : Path,
        chunk_size : int = 1 << 20
    ) -> str:
    """
    Calculates the SHA-256 fingerprint of a file, reading it in pieces.
 
    Parameters
    ---
    path : Path
        The file to read
    chunk_size : int
        How many bytes to read at a time
 
    Returns
    ---
    str
    """
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()

def verify_checksum(path: Path, expected_sha256: str | None) -> None:
    """
    Raises an error if a file is not the one expected.
 
    Parameters
    ---
    path : Path
        The file to check
    expected_sha256 : str | None
        The expected fingerprint, or None to skip the check
 
    Returns
    ---
    None
    """
    if expected_sha256 is None:
        return
    actual_sha256: str = sha256_of_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f'Checksum mismatch for {path}: expected {expected_sha256}, got {actual_sha256}'
        )

def download_churn_data(
        output_path : Path | None = None,
        *,
        force : bool = False,
        expected_sha256 : str | None = EXPECTED_SHA256
    ) -> Path:
    """
    Downloads the churn dataset from Kaggle.
 
    kagglehub downloads into its own cache folder; the file is then copied
    into `output_path` so the project keeps a predictable data layout.
 
    Args
    ---
        output_path : Path
            Destination folder
        force : bool
            Re-download even if the file already exists
        expected_sha256 : str | None
            If given, the final file must match this checksum
 
    Returns
    ---
        Path
            Path to the file inside `output_path`
 
    Raises
    ---
        RuntimeError
            Kaggle rejected the request (network, auth or dataset access)
        FileNotFoundError
            Expected CSV not found in the downloaded dataset
        ValueError
            Checksum mismatch
    """
    if output_path is None:
        output_path = get_strpath_from_root('data/raw')
    output_file : Path = output_path / FILE_NAME

    if output_file.exists() and not force:
        verify_checksum(output_file, expected_sha256)
        logger.info(f'Dataset already present at {output_file}')
        return output_file

    logger.info(f'Downloading {KAGGLE_DATASET}...')

    try:
        cache_dir = Path(
            kagglehub.dataset_download(
                KAGGLE_DATASET,
                force_download=True
            )
        )
    except requests.RequestException as exc:
        raise DatasetUnavailableError(
            f'Could not download {KAGGLE_DATASET}. Check your connection and '
            'Kaggle credentials.\n'
            f'Manual option: download it from {f'https://www.kaggle.com/datasets/{KAGGLE_DATASET}'}, unzip if needed, '
            f'and save the file as {output_file}. Then run this again with force=False'
        ) from exc

    source : Path = cache_dir / FILE_NAME
    if not source.exists():
        raise FileNotFoundError(f"Expected file not found in download: {source}")

    output_path.mkdir(parents=True, exist_ok=True)
    temporary_file: Path = output_file.with_name(f'{FILE_NAME}.part')
    try:
        shutil.copy2(source, temporary_file)
        verify_checksum(temporary_file, expected_sha256)
        temporary_file.replace(output_file)
    finally:
        temporary_file.unlink(missing_ok=True)

    return output_file