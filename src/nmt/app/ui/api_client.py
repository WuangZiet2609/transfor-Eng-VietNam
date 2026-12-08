"""Typed HTTP client wrapping the FastAPI translation endpoints for the Streamlit UI."""

from __future__ import annotations

from typing import Any

import httpx


class NMTAPIError(RuntimeError):
    """Raised when the FastAPI translation service returns an error or is unreachable."""


class NMTAPIClient:
    """Thin HTTPX client for `/health`, `/models`, `/translate`, `/compare`, and `/translate/file`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.RequestError as exc:
            raise NMTAPIError(f"Cannot connect to NMT API at {self.base_url}: {exc}") from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            raise NMTAPIError(f"API error ({response.status_code}): {detail}")
        return response

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def list_models(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models").json()

    def translate(
        self,
        text: str,
        model_key: str | None = None,
        decoding: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text}
        if model_key:
            payload["model_key"] = model_key
        if decoding:
            payload["decoding"] = decoding
        return self._request("POST", "/api/v1/translate", json=payload).json()

    def translate_batch(
        self,
        texts: list[str],
        model_key: str | None = None,
        decoding: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"texts": texts}
        if model_key:
            payload["model_key"] = model_key
        if decoding:
            payload["decoding"] = decoding
        return self._request("POST", "/api/v1/translate/batch", json=payload).json()

    def compare(
        self,
        text: str,
        model_a: str = "baseline",
        model_b: str = "production",
        decoding: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "model_a": model_a,
            "model_b": model_b,
        }
        if decoding:
            payload["decoding"] = decoding
        return self._request("POST", "/api/v1/compare", json=payload).json()

    def translate_file(
        self,
        filename: str,
        file_bytes: bytes,
        model_key: str | None = None,
        src_column: str = "src_en",
        num_beams: int | None = None,
    ) -> bytes:
        form_data: dict[str, Any] = {"src_column": src_column}
        if model_key:
            form_data["model_key"] = model_key
        if num_beams is not None:
            form_data["num_beams"] = str(num_beams)
        files = {"file": (filename, file_bytes)}
        resp = self._request("POST", "/api/v1/translate/file", data=form_data, files=files)
        return resp.content
