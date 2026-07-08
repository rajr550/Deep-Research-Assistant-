"""
LLM Client
===========
Centralized Google Gemini LLM client with retry logic and token tracking.
All agents use this client to interact with the language model.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Type

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from contextvars import ContextVar

current_llm_provider: ContextVar[str] = ContextVar("current_llm_provider", default="")
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_not_exception_type

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None

from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def get_llm(
    temperature: float = 0.1,
    model: str | None = None,
    max_output_tokens: int = 8192,
) -> BaseChatModel:
    """
    Get a configured Chat model instance with Gemini/Groq fallback.

    Args:
        temperature: Sampling temperature (0 = deterministic, 1 = creative).
        model: Model name override. Defaults to settings.
        max_output_tokens: Maximum tokens in response.

    Returns:
        Configured LLM instance.
    """
    settings = get_settings()
    
    provider_choice = current_llm_provider.get()
        
    use_groq = "Groq" in provider_choice
    
    if use_groq:
        if not settings.GROQ_API_KEY:
            raise ValueError("Groq selected in UI, but GROQ_API_KEY is missing in .env")
        if not ChatGroq:
            raise ImportError("langchain-groq is not installed")
        
        logger.info("Initializing Groq LLM based on UI selection")
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=settings.GROQ_API_KEY,
            temperature=temperature,
        )
        
    if settings.GEMINI_API_KEY:
        if "Pro" in provider_choice:
            actual_model = "gemini-2.5-pro"
        else:
            actual_model = model or settings.GEMINI_MODEL
            
        return ChatGoogleGenerativeAI(
            model=actual_model,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            convert_system_message_to_human=True,
            transport="rest",
        )
        
    raise ValueError("No valid API key found for Gemini or Groq.")





@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_not_exception_type((ValueError, ImportError)),
    reraise=True,
)
async def invoke_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    model: str | None = None,
    output_schema: Optional[Type[BaseModel]] = None,
) -> tuple[str, int]:
    """
    Invoke the LLM with retry logic and optional structured output.

    Args:
        system_prompt: System instructions for the LLM.
        user_prompt: User message / task description.
        temperature: Sampling temperature.
        model: Model override.
        output_schema: Optional Pydantic model for structured JSON output.

    Returns:
        Tuple of (response_text, estimated_tokens_used).
    """
    llm = get_llm(temperature=temperature, model=model)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    if output_schema:
        # Add JSON formatting instructions
        schema_str = json.dumps(output_schema.model_json_schema(), indent=2)
        messages[0] = SystemMessage(
            content=f"{system_prompt}\n\n"
            f"You MUST respond with valid JSON matching this schema:\n"
            f"```json\n{schema_str}\n```\n"
            f"Do NOT include markdown code fences in your response. Return raw JSON only."
        )

    import asyncio
    await asyncio.sleep(2.0)
    try:
        response = await llm.ainvoke(messages)
        response_text = response.content
    except Exception as e:
        if "429" in str(e) or "quota" in str(e).lower() or "exhausted" in str(e).lower():
            settings = get_settings()
            if settings.GROQ_API_KEY and ChatGroq and not isinstance(llm, ChatGroq):
                logger.warning(f"LLM quota exhausted, falling back to Groq.")
                fallback_llm = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    api_key=settings.GROQ_API_KEY,
                    temperature=temperature
                )
                response = await fallback_llm.ainvoke(messages)
                response_text = response.content
            else:
                raise e
        else:
            raise e

    # Estimate tokens
    input_tokens = (len(system_prompt) + len(user_prompt)) // 4
    output_tokens = len(response_text) // 4
    total_tokens = input_tokens + output_tokens

    return response_text, total_tokens


async def invoke_llm_structured(
    system_prompt: str,
    user_prompt: str,
    output_schema: Type[BaseModel],
    temperature: float = 0.1,
    model: str | None = None,
) -> tuple[Any, int]:
    """
    Invoke the LLM and parse the response into a Pydantic model.

    Args:
        system_prompt: System instructions.
        user_prompt: User message.
        output_schema: Pydantic model to parse response into.
        temperature: Sampling temperature.
        model: Model override.

    Returns:
        Tuple of (parsed_model_instance, estimated_tokens_used).
    """
    response_text, tokens = await invoke_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        model=model,
        output_schema=output_schema,
    )

    # Clean response (remove markdown code fences if present)
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        parsed = output_schema.model_validate_json(cleaned)
        return parsed, tokens
    except Exception as e:
        logger.warning(f"Failed to parse structured output: {e}. Attempting JSON extraction.")
        # Try to extract JSON from the response
        try:
            import re
            json_match = re.search(r"\{[\s\S]*\}", cleaned)
            if json_match:
                parsed = output_schema.model_validate_json(json_match.group())
                return parsed, tokens
        except Exception:
            pass
        raise ValueError(f"Could not parse LLM response into {output_schema.__name__}: {e}")
