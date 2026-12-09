"""CLIP embeddings through a hosted API (Jina CLIP v2) instead of a local model.

Nothing is downloaded and torch/transformers are not needed. The public surface is the same as before
(`get_clip_service()`, `encode_image(s)`, `encode_text`), so the rest of the app does not change.

The methods are blocking (plain `httpx.Client`) because the callers run them in a thread pool.
"""

import base64
import logging
import math
import random
import threading
import time
from io import BytesIO

import httpx
from PIL import Image

from app.core.config import settings

logger = logging.getLogger(__name__)

# Status codes worth retrying: rate limit and transient server errors.
_RETRY_STATUS = {429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """The embedding API could not produce vectors (bad key, quota, outage, unexpected answer)."""


class EmbeddingBusy(EmbeddingError):
    """TEMPORARY failure: rate limit (429), outage, timeout. The same request is expected to work a little later,
    so callers should answer "retry shortly" (HTTP 503) instead of reporting the image as failed."""


# When one request is rate limited, EVERY thread waits for the same cool-down instead of hammering the API.
_cooldown_lock = threading.Lock()
_cooldown_until = 0.0  # time.monotonic() value


def _start_cooldown(seconds: float) -> None:
    global _cooldown_until
    with _cooldown_lock:
        _cooldown_until = max(_cooldown_until, time.monotonic() + seconds)


def _wait_for_cooldown() -> None:
    while True:
        with _cooldown_lock:
            remaining = _cooldown_until - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 1.0))


class CLIPService:
    def __init__(self) -> None:
        if not settings.JINA_API_KEY:
            raise EmbeddingError("JINA_API_KEY is not set")

        self._dimensions = settings.EMBEDDING_DIMENSIONS
        # Caps simultaneous API calls (the pool has more threads than the API's rate limit likes).
        self._slots = threading.BoundedSemaphore(max(1, settings.EMBEDDING_CONCURRENCY))
        # httpx.Client is thread-safe, so the pool threads share one connection pool.
        self._client = httpx.Client(
            timeout=settings.EMBEDDING_TIMEOUT_SECONDS,
            headers={
                "Authorization": f"Bearer {settings.JINA_API_KEY}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        logger.info(
            "Using %s via API (%d dimensions)", settings.JINA_MODEL, self._dimensions
        )

    # ── HTTP ────────────────────────────────────────────────────────────────

    def _post(self, payload: dict) -> dict:
        attempts = max(1, settings.EMBEDDING_MAX_RETRIES)
        last_error: Exception | None = None

        for attempt in range(attempts):
            # 1s, 2s, 4s, 8s ... (max 15s) plus jitter, so waiting threads don't all retry at the same instant.
            delay = min(1.0 * (2**attempt), 15.0) + random.uniform(0, 0.5)
            _wait_for_cooldown()
            try:
                with self._slots:
                    response = self._client.post(settings.JINA_API_URL, json=payload)
            except httpx.TransportError as exc:  # timeouts, connection resets, DNS...
                last_error = exc
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in _RETRY_STATUS:
                    # 401/402/422... retrying will not help. Never include headers (the key) in the message.
                    raise EmbeddingError(
                        f"Embedding API returned {response.status_code}: {response.text[:300]}"
                    )
                last_error = EmbeddingError(f"Embedding API returned {response.status_code}")
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, min(float(retry_after), 30.0))
                if response.status_code == 429:
                    _start_cooldown(delay)  # tell the other threads to pause too

            if attempt < attempts - 1:
                logger.warning(
                    "Embedding request failed (%s), retrying in %.1fs", last_error, delay
                )
                time.sleep(delay)

        raise EmbeddingBusy(f"Embedding API unavailable: {last_error}") from last_error

    def _embed(self, items: list[dict], task: str | None = None) -> list[list[float]]:
        payload: dict = {
            "model": settings.JINA_MODEL,
            "dimensions": self._dimensions,  # Matryoshka: the API truncates to this size
            "normalized": True,
            "embedding_type": "float",
            "input": items,
        }
        if task:
            payload["task"] = task

        data = self._post(payload).get("data")
        if not isinstance(data, list) or len(data) != len(items):
            raise EmbeddingError("Embedding API returned an unexpected number of vectors")

        # Order by the API's own index so the vectors line up with the inputs.
        data = sorted(data, key=lambda row: row.get("index", 0))
        vectors = [self._normalized(row["embedding"]) for row in data]

        if any(len(v) != self._dimensions for v in vectors):
            raise EmbeddingError(
                f"Embedding API returned vectors that are not {self._dimensions}-dimensional"
            )
        return vectors

    @staticmethod
    def _normalized(vector: list[float]) -> list[float]:
        # The API already normalizes; doing it again guarantees cosine similarity == dot product.
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            return vector
        return [x / norm for x in vector]

    @staticmethod
    def _to_base64_jpeg(image: Image.Image) -> str:
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    # ── Public API (same as the old local service) ──────────────────────────

    def encode_images(self, images: list[Image.Image]) -> list[list[float]]:
        """Embed several images, batched to settings.EMBEDDING_BATCH_SIZE per request."""
        if not images:
            return []

        batch_size = max(1, settings.EMBEDDING_BATCH_SIZE)
        vectors: list[list[float]] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            items = [{"image": self._to_base64_jpeg(image)} for image in batch]
            vectors.extend(self._embed(items))
        return vectors

    def encode_image(self, image: Image.Image) -> list[float]:
        return self.encode_images([image])[0]

    def encode_text(self, text: str) -> list[float]:
        # "retrieval.query" is the task Jina recommends for a search query matched against image embeddings.
        return self._embed([{"text": text}], task="retrieval.query")[0]


_service: CLIPService | None = None
_service_lock = threading.Lock()


def get_clip_service() -> CLIPService:
    """The shared client, created the first time it is needed (importing this module stays side-effect free)."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = CLIPService()
    return _service