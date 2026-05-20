import asyncio
import base64
import logging
from typing import List, Optional, Tuple, Any

logger = logging.getLogger(__name__)


class UserMessage:
    def __init__(self, text: str = ""):
        self.text = text


class LlmChat:
    """
    Thin async wrapper around Anthropic (Claude) and Google Gemini APIs.

    Parameters
    ----------
    api_key       : API key forwarded to the chosen vendor.
    session_id    : Arbitrary identifier for logging / tracing.
    system_message: System prompt sent to the model.
    model_vendor  : ``"anthropic"`` for Claude, ``"gemini"`` for Gemini.
    model_name    : Exact model string (e.g. ``"claude-sonnet-4-5-20250929"``).
    modalities    : List of output modalities, e.g. ``["text"]`` or
                    ``["image", "text"]``.  Only relevant for Gemini.
    """

    def __init__(
        self,
        api_key: str = "",
        session_id: str = "",
        system_message: str = "",
        model_vendor: str = "anthropic",
        model_name: str = "claude-sonnet-4-5-20250929",
        modalities: Optional[List[str]] = None,
    ):
        self.api_key = api_key
        self.session_id = session_id
        self.system_message = system_message
        self.model_vendor = model_vendor.lower()
        self.model_name = model_name
        self.modalities = modalities or ["text"]

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def send_message(self, msg: "UserMessage") -> str:
        """Send *msg* to the configured LLM and return the text response."""
        if self.model_vendor == "anthropic":
            return await self._call_anthropic(msg.text)
        elif self.model_vendor == "gemini":
            text, _ = await self._call_gemini(msg.text)
            return text
        else:
            raise ValueError(f"Unsupported model_vendor: {self.model_vendor!r}")

    async def send_message_multimodal_response(
        self, msg: "UserMessage"
    ) -> Tuple[str, List[dict]]:
        """
        Send *msg* and return ``(text, images)`` where *images* is a list of
        dicts with keys ``"data"`` (base-64 string) and ``"mime_type"``.
        """
        if self.model_vendor == "gemini":
            return await self._call_gemini(msg.text)
        elif self.model_vendor == "anthropic":
            text = await self._call_anthropic(msg.text)
            return text, []
        else:
            raise ValueError(f"Unsupported model_vendor: {self.model_vendor!r}")

    # ------------------------------------------------------------------
    # Vendor implementations
    # ------------------------------------------------------------------

    async def _call_anthropic(self, user_text: str) -> str:
        """Call the Anthropic Claude API and return the text response."""
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required for Claude calls. "
                "Add it to requirements.txt."
            ) from exc

        client = anthropic.AsyncAnthropic(api_key=self.api_key)

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": user_text}],
        }
        if self.system_message:
            kwargs["system"] = self.system_message

        message = await client.messages.create(**kwargs)

        # Extract text from the first content block
        for block in message.content:
            if hasattr(block, "text"):
                return block.text

        logger.warning(
            "Anthropic response contained no text block (session=%s)", self.session_id
        )
        return ""

    async def _call_gemini(self, user_text: str) -> Tuple[str, List[dict]]:
        """
        Call the Google Gemini API and return ``(text, images)``.

        Images are returned as a list of dicts::

            {"data": "<base64-string>", "mime_type": "image/png"}
        """
        try:
            from google import genai
            from google.genai import types as genai_types
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for Gemini calls. "
                "Add it to requirements.txt."
            ) from exc

        client = genai.Client(api_key=self.api_key)

        # Build generation config
        response_modalities = [m.upper() for m in self.modalities]

        config = genai_types.GenerateContentConfig(
            response_modalities=response_modalities,
        )
        if self.system_message:
            config.system_instruction = self.system_message

        # Run the blocking SDK call in a thread so we don't block the event loop
        def _sync_call():
            return client.models.generate_content(
                model=self.model_name,
                contents=user_text,
                config=config,
            )

        response = await asyncio.get_event_loop().run_in_executor(None, _sync_call)

        text_parts: List[str] = []
        images: List[dict] = []

        for candidate in response.candidates or []:
            for part in (candidate.content.parts or []):
                if hasattr(part, "text") and part.text:
                    text_parts.append(part.text)
                elif hasattr(part, "inline_data") and part.inline_data:
                    raw = part.inline_data.data
                    # SDK may return bytes or an already-encoded string
                    if isinstance(raw, (bytes, bytearray)):
                        encoded = base64.b64encode(raw).decode("utf-8")
                    else:
                        encoded = raw
                    images.append(
                        {
                            "data": encoded,
                            "mime_type": part.inline_data.mime_type or "image/png",
                        }
                    )

        return "\n".join(text_parts), images
