"""Minimal stdlib HTTP client for POST /v1/decisions.

Uses urllib (no SDK dependency) so the full request schema — question-level
images, detail levels, prompt cache breakpoints — is under our control and
easily mocked in tests.  The official Python SDK also exposes
`client.decisions.create(...)`; this client mirrors that payload shape.

Retries: exponential backoff on 429 / 5xx / timeouts.  A request whose
completion status is uncertain (timeout after send) is reported as
'uncertain' so the runner can log the duplicate-charge risk instead of
silently retrying forever.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

API_URL = "https://api.openai.com/v1/decisions"


@dataclass
class ApiResult:
    ok: bool
    status: int | None = None
    data: dict | None = None          # parsed response JSON
    error: str | None = None
    uncertain: bool = False           # sent but completion unknown (timeout)
    attempts: int = 0
    elapsed_s: float = 0.0


class DecisionsClient:
    def __init__(self, api_key: str | None = None, base_url: str = API_URL,
                 timeout_s: float = 120.0, transport=None, api_key_file: str = ""):
        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key and api_key_file:
            try:
                api_key = open(api_key_file).read().strip()
            except OSError:
                api_key = ""
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_s = timeout_s
        # transport(payload_dict, headers, timeout) -> (status, body_bytes)
        # injectable for tests; defaults to real HTTP
        self._transport = transport or self._http_transport

    @staticmethod
    def _http_transport(payload: dict, headers: dict, timeout: float):
        req = urllib.request.Request(
            API_URL, data=json.dumps(payload).encode(),
            headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()

    def create_decision(self, payload: dict, max_retries: int = 3,
                        backoff_s: float = 2.0, log=print) -> ApiResult:
        if not self.api_key:
            return ApiResult(ok=False, error="OPENAI_API_KEY not set")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        t0 = time.time()
        attempts = 0
        last: ApiResult | None = None
        for attempt in range(max_retries + 1):
            attempts += 1
            try:
                status, body = self._transport(payload, headers, self.timeout_s)
                data = json.loads(body.decode("utf-8", "replace"))
                if 200 <= status < 300:
                    return ApiResult(ok=True, status=status, data=data,
                                     attempts=attempts, elapsed_s=time.time() - t0)
                last = ApiResult(ok=False, status=status, data=data,
                                 error=f"HTTP {status}: {json.dumps(data)[:300]}",
                                 attempts=attempts, elapsed_s=time.time() - t0)
                retryable = status == 429 or status >= 500
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                last = ApiResult(ok=False, status=e.code,
                                 error=f"HTTP {e.code}: {body}",
                                 attempts=attempts, elapsed_s=time.time() - t0)
                retryable = e.code == 429 or e.code >= 500
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                # may have been sent — completion uncertain
                last = ApiResult(ok=False, error=f"transport error: {e}",
                                 uncertain=True, attempts=attempts,
                                 elapsed_s=time.time() - t0)
                retryable = True
            if not retryable or attempt >= max_retries:
                break
            sleep = backoff_s * (2 ** attempt)
            log(f"  retry {attempt + 1}/{max_retries} in {sleep:.0f}s "
                f"({last.error})" if last else "")
            time.sleep(sleep)
        return last or ApiResult(ok=False, error="unknown failure", attempts=attempts,
                                 elapsed_s=time.time() - t0)
