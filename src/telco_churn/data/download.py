from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import shutil

import kagglehub
from kagglehub.exceptions import KaggleApiHTTPError

from telco_churn.utils.paths import get_strpath_from_root

logger : logging.Logger = logging.getLogger(__name__)

KAGGLE_DATASET : str = 'yeanzc/telco-customer-churn-ibm-dataset'
FILE_NAME : str = 'Telco_customer_churn.xlsx'

EXPECTED_SHA256 : str | None = '1bcbc0ccc9b352175216979102628e579cfbde2c3ff57b005de168a433122640'

def sha256_of_file(
        path : Path,
        chunk_size : int = 1 << 20
    ) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()

def download_churn_data(
        output_path : Path = get_strpath_from_root('data/raw'),
        *,
        force : bool = False,
        expected_sha256 : str | None = EXPECTED_SHA256
    ) -> Path:
    """
    Downloads the churn dataset from Kaggle.
 
    kagglehub downloads into its own cache folder; the file is then copied
    into `dest_dir` so the project keeps a predictable data layout.
 
    Args
    ---
        dest_dir : Path | str
            Destination folder, relative to the project root
        force : bool
            Re-download even if the file already exists
        expected_sha256 : str | None
            If given, the final file must match this checksum
 
    Returns
    ---
        Path
            Path to the file inside `dest_dir`
 
    Raises
    ---
        RuntimeError
            Kaggle rejected the request (network, auth or dataset access)
        FileNotFoundError
            Expected CSV not found in the downloaded dataset
        ValueError
            Checksum mismatch
    """
    output_file : Path = output_path / FILE_NAME

    if output_file.exists() and not force:
        logger.info(f'Dataset already present at {output_file}')
        return output_file

    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f'Downloading {KAGGLE_DATASET}...')

    try:
        cache_dir = Path(
            kagglehub.dataset_download(
                "yeanzc/telco-customer-churn-ibm-dataset",
                force_download=True
            )
        )
    except KaggleApiHTTPError as exc:
        raise RuntimeError(
            f"Kaggle request failed for {KAGGLE_DATASET}. Check your connection "
            "and, if needed, credentials (~/.kaggle/kaggle.json or the "
            "KAGGLE_USERNAME and KAGGLE_KEY environment variables)."
        ) from exc

    source : Path = cache_dir / FILE_NAME

    if not source.exists:
        raise FileNotFoundError(f"Expected file not found in download: {source}")

    shutil.copy2(source, output_file)

    if expected_sha256 is not None:
        new_sha256 = sha256_of_file(output_file)
        if new_sha256 != expected_sha256:
            output_file.unlink()
            
            raise ValueError(
                f"Checksum mismatch for {output_file.name}: expected {expected_sha256}, got {new_sha256}"
            )
    return output_file

download_churn_data()