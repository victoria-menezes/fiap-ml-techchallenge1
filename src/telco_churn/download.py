from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from telco_churn.utils import get_path_from_root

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

