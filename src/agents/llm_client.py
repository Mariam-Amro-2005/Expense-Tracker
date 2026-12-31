"""Thin, resilient Google GenAI SDK client with structured outputs and retry handling."""

from __future__ import annotations

import logging
from typing import Optional, Type, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from src.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

TRANSIENT_CLIENT_CODES = {408, 429}


class LLMCallError(RuntimeError):
    """Error raised after retries/fallbacks when an LLM stage fails."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str,
        retry_count: int = 0,
        user_message: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retry_count = retry_count
        self.user_message = user_message or message


class _TransientRetryableError(Exception):
    """Internal marker exception for transient network/API errors."""


class GeminiClient:
    """Wrapper around `google.genai.Client` enforcing Pydantic structured outputs and retries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Optional[genai.Client] = None

    def _get_client(self) -> genai.Client:
        if not self.settings.has_api_key:
            raise LLMCallError(
                "GEMINI_API_KEY is missing. Please set it in your .env file.",
                error_type="MissingAPIKey",
                retry_count=0,
                user_message=(
                    "AI service is not configured yet (`GEMINI_API_KEY` is missing). "
                    "Your submission was safely recorded; please add the API key and retry."
                ),
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def generate_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        contents: list[object] | str,
        response_schema: Type[T],
        temperature: float = 0.1,
    ) -> tuple[T, int]:
        """Call Gemini with structured JSON output and retry transient errors.

        Returns `(parsed_model, retry_count)`.
        """
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=temperature,
        )

        attempts = 0
        last_exc: Optional[Exception] = None

        retrying = Retrying(
            stop=stop_after_attempt(self.settings.max_llm_retries),
            wait=wait_exponential_jitter(
                initial=self.settings.retry_min_wait_seconds,
                max=self.settings.retry_max_wait_seconds,
            ),
            retry=retry_if_exception_type(_TransientRetryableError),
            reraise=True,
        )

        try:
            for attempt in retrying:
                with attempt:
                    attempts += 1
                    try:
                        response = client.models.generate_content(
                            model=model,
                            contents=contents,
                            config=config,
                        )
                    except errors.ServerError as exc:
                        last_exc = exc
                        logger.warning("Gemini ServerError (attempt %s): %s", attempts, exc)
                        raise _TransientRetryableError(str(exc)) from exc
                    except errors.ClientError as exc:
                        code = getattr(exc, "code", None)
                        if code in TRANSIENT_CLIENT_CODES:
                            last_exc = exc
                            logger.warning("Gemini rate/timeout ClientError %s (attempt %s): %s", code, attempts, exc)
                            raise _TransientRetryableError(str(exc)) from exc
                        raise LLMCallError(
                            f"Gemini ClientError [{code}] (model={model}): {getattr(exc, 'message', str(exc))}",
                            error_type=f"ClientError_{code or 'unknown'}",
                            retry_count=attempts - 1,
                            user_message=(
                                f"The AI service rejected this request for model `{model}` "
                                "(check API key, model name, or quota). "
                                "Your message/receipt was saved safely and logged in Failures."
                            ),
                        ) from exc
                    except errors.APIError as exc:
                        last_exc = exc
                        logger.warning("Gemini APIError (attempt %s): %s", attempts, exc)
                        raise _TransientRetryableError(str(exc)) from exc
                    except (TimeoutError, ConnectionError, OSError) as exc:
                        last_exc = exc
                        logger.warning("Network error calling Gemini (attempt %s): %s", attempts, exc)
                        raise _TransientRetryableError(str(exc)) from exc

                    parsed = self._parse_response(response, response_schema, attempts - 1)
                    return parsed, attempts - 1

        except _TransientRetryableError as exc:
            detail = str(last_exc or exc)
            raise LLMCallError(
                f"Gemini transient failure after {attempts} attempt(s): {detail}",
                error_type="TransientAPIError",
                retry_count=max(0, attempts - 1),
                user_message=(
                    "The AI service is temporarily busy or unreachable after multiple retries. "
                    "Your submission was saved safely so nothing was lost—please try again shortly."
                ),
            ) from exc

        raise LLMCallError(
            "Unexpected termination during Gemini call.",
            error_type="UnexpectedLLMError",
            retry_count=max(0, attempts - 1),
        )

    @staticmethod
    def build_image_part(image_bytes: bytes, mime_type: str) -> types.Part:
        """Create an inline multimodal Part from receipt image bytes."""
        return types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    @staticmethod
    def _parse_response(response: object, response_schema: Type[T], retry_count: int) -> T:
        parsed_obj = getattr(response, "parsed", None)
        if isinstance(parsed_obj, response_schema):
            return parsed_obj
        if isinstance(parsed_obj, dict):
            try:
                return response_schema.model_validate(parsed_obj)
            except ValidationError as exc:
                raise LLMCallError(
                    f"Structured output validation failed: {exc}",
                    error_type="SchemaValidationError",
                    retry_count=retry_count,
                    user_message=(
                        "The AI returned an incomplete response format. "
                        "Your submission was saved safely and logged for review."
                    ),
                ) from exc

        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise LLMCallError(
                "Gemini returned an empty response.",
                error_type="EmptyResponseError",
                retry_count=retry_count,
                user_message=(
                    "The AI returned an empty response. "
                    "Your submission was saved safely—please try again."
                ),
            )
        try:
            return response_schema.model_validate_json(raw_text)
        except ValidationError as exc:
            raise LLMCallError(
                f"JSON validation failed: {exc}",
                error_type="SchemaValidationError",
                retry_count=retry_count,
                user_message=(
                    "The AI response could not be validated into an expense record. "
                    "Your submission was saved safely and logged in Failures."
                ),
            ) from exc
