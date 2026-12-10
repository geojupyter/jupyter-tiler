"""STAC helpers shared by the tile backends and the public datacube utilities."""

from threading import Lock
from typing import Any
from urllib.parse import parse_qs, urlparse

import pystac
import requests
from cachetools import TTLCache
from cachetools.keys import hashkey
from pystac_client.stac_api_io import StacApiIO
from stackstac.rio_env import LayeredEnv
from urllib3 import Retry

# GDAL config used when reading remote assets: unlike stackstac's default env,
# it sets HTTP timeouts/retries so a stalled request fails instead of blocking
# GDAL's shared curl handle forever (which would hang every concurrent tile).
GDAL_ENV = LayeredEnv(
    always={
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_TIMEOUT": "30",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "0.5",
    },
    open={
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "VSI_CACHE": True,
    },
    read={"VSI_CACHE": False},
)

# Timeout (seconds) for STAC API search requests.
STAC_HTTP_TIMEOUT = 30

# Microsoft Planetary Computer requires SAS-signed asset URLs (unsigned ones
# return 409). We sign Azure Blob hrefs directly against PC's SAS token
# endpoint, no extra dependency needed.
PLANETARY_COMPUTER_HOST = "planetarycomputer.microsoft.com"
_PC_SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"  # noqa: S105
_PC_BLOB_DOMAIN = ".blob.core.windows.net"
_sas_token_cache: Any = TTLCache(maxsize=64, ttl=3000)
_sas_token_lock = Lock()


def make_stac_api_io(
    *,
    retries: int = 3,
    backoff_factor: float = 0.0,
    headers: dict[str, str] | None = None,
) -> StacApiIO:
    """Build a ``StacApiIO`` with retries and a request timeout."""
    return StacApiIO(
        max_retries=Retry(total=retries, backoff_factor=backoff_factor),
        headers=headers or {},
        timeout=STAC_HTTP_TIMEOUT,
    )


def is_planetary_computer(stac_url: str) -> bool:
    """Whether a STAC API URL points to Microsoft Planetary Computer."""
    return PLANETARY_COMPUTER_HOST in stac_url


def pc_sas_token(account: str, container: str) -> str:
    """Fetch (and cache) a SAS token for an Azure account/container from PC."""
    key = hashkey(account, container)
    with _sas_token_lock:
        cached: str | None = _sas_token_cache.get(key)
    if cached is not None:
        return cached
    url = f"{_PC_SAS_TOKEN_URL}/{account}/{container}"
    resp = requests.get(
        url, headers={"Accept": "application/json"}, timeout=STAC_HTTP_TIMEOUT
    )
    resp.raise_for_status()
    token = str(resp.json()["token"])
    with _sas_token_lock:
        _sas_token_cache[key] = token
    return token


def sign_blob_url(href: str) -> str:
    """Append a SAS token to an Azure Blob URL; other URLs are unchanged."""
    parsed = urlparse(href)
    if not parsed.netloc.endswith(_PC_BLOB_DOMAIN):
        return href
    if {"st", "se", "sp", "sig"} & set(parse_qs(parsed.query)):
        return href  # already signed
    account = parsed.netloc.split(".")[0]
    container = parsed.path.lstrip("/").split("/", 1)[0]
    sep = "&" if parsed.query else "?"
    return f"{href}{sep}{pc_sas_token(account, container)}"


def sign_planetary_computer_items(items: list[pystac.Item]) -> list[pystac.Item]:
    """SAS-sign the asset hrefs of STAC items hosted on Planetary Computer."""
    for item in items:
        for asset in item.assets.values():
            asset.href = sign_blob_url(asset.href)
    return items
