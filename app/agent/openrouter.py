"""LangChain's OpenAI chat model with the one thing it drops from an OpenRouter answer: which provider served the call
("Google", "Google AI Studio"). For diagnostics: providers of one model treat schemas and caching differently."""

from __future__ import annotations

from langchain_openai import ChatOpenAI


class ChatOpenRouter(ChatOpenAI):
    """`response_metadata["provider"]` of the answer, when OpenRouter names it (app/services/usage.py reads it)."""

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        extra = response if isinstance(response, dict) else getattr(response, "model_extra", None) or {}
        if isinstance(provider := extra.get("provider"), str):
            for generation in result.generations:
                generation.message.response_metadata["provider"] = provider
        return result
