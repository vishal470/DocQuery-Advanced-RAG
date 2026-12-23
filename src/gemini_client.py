import re
import time

from google import genai
from google.genai.errors import APIError

from src.config import API_KEY, LLM_MODEL


client = genai.Client(api_key=API_KEY)
_REQUEST_INTERVAL_SECONDS = 4.1
_MAX_API_RETRIES = 3
_last_request_at = None


def _wait_for_request_slot():
    global _last_request_at

    if _last_request_at is not None:
        elapsed = time.monotonic() - _last_request_at
        remaining = _REQUEST_INTERVAL_SECONDS - elapsed

        if remaining > 0:
            time.sleep(remaining)

    _last_request_at = time.monotonic()


def _retry_delay(error):
    if isinstance(error.details, dict):
        error_details = error.details.get("error", {})
        if isinstance(error_details, dict):
            for detail in error_details.get("details", []):
                if not isinstance(detail, dict):
                    continue

                if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                    retry_delay = detail.get("retryDelay", "")
                    if isinstance(retry_delay, str):
                        match = re.fullmatch(r"(\d+(?:\.\d+)?)s", retry_delay)
                        if match:
                            return float(match.group(1)) + 1

    return 60


def generate_content(contents, config=None):
    for attempt in range(_MAX_API_RETRIES + 1):
        _wait_for_request_slot()

        try:
            request = {
                "model": LLM_MODEL,
                "contents": contents,
            }
            if config is not None:
                request["config"] = config

            return client.models.generate_content(**request)
        except APIError as error:
            if error.code == 429:
                delay = _retry_delay(error)
            elif error.code in {500, 502, 503, 504}:
                delay = 5 * (2 ** attempt)
            else:
                raise

            if attempt == _MAX_API_RETRIES:
                raise

            print(
                f"Gemini API returned {error.code}; "
                f"retrying in {delay:g} seconds."
            )
            time.sleep(delay)
