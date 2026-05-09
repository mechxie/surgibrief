"""
SurgiBrief
src/core/model_client.py

Unified model client supporting:
  - Ollama / DeepSeek-R1 (local, free)
  - OpenAI GPT-4o (API)
  - Anthropic Claude (API)

DeepSeek-R1 chain-of-thought thinking tags are
stripped automatically before returning responses.

Author: S Xie
"""

import os
import re
import yaml
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Thinking Tag Stripper ─────────────────────────────────────────────────────

def strip_thinking(response: str) -> str:
    """
    Strips DeepSeek-R1 chain-of-thought thinking tags.

    DeepSeek-R1 wraps its reasoning in <think>...</think>
    before producing the final response. We want only the
    final response for downstream JSON parsing.

    Safe for models that do not use thinking tags —
    returns original response unchanged.
    """
    stripped = re.sub(
        r"<think>[\s\S]*?</think>",
        "",
        response,
        flags=re.IGNORECASE,
    ).strip()

    return stripped if stripped else response


# ── Abstract Base ─────────────────────────────────────────────────────────────

class BaseModelClient(ABC):
    """
    Abstract base class for all model clients.
    Single interface: .complete(system, user) -> str
    """

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        pass

    @abstractmethod
    def provider_name(self) -> str:
        pass


# ── Ollama Client ─────────────────────────────────────────────────────────────

class OllamaClient(BaseModelClient):
    """
    Local Ollama client with DeepSeek-R1 thinking tag stripping.
    Free, privacy-preserving, no API key needed.
    """

    def __init__(self, config: dict):
        import ollama
        self._ollama = ollama
        self._model = config["model"]["ollama"]["model"]
        self._temperature = config["model"]["ollama"].get(
            "temperature", 0.0
        )
        self._num_predict = config["model"]["ollama"].get(
            "num_predict", 2000
        )

    def complete(self, system: str, user: str) -> str:
        response = self._ollama.chat(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            options={
                "temperature": self._temperature,
                "num_predict": self._num_predict,
            },
        )
        raw = response["message"]["content"]
        # Strip DeepSeek thinking tags automatically
        return strip_thinking(raw)

    def provider_name(self) -> str:
        return f"ollama/{self._model}"


# ── OpenAI Client ─────────────────────────────────────────────────────────────

class OpenAIClient(BaseModelClient):
    """OpenAI GPT-4o API client."""

    def __init__(self, config: dict):
        from openai import OpenAI
        self._client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self._model = config["model"]["openai"]["model"]
        self._temperature = config["model"]["openai"].get(
            "temperature", 0.0
        )
        self._max_tokens = config["model"]["openai"].get(
            "max_tokens", 2000
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        )
        return response.choices[0].message.content

    def provider_name(self) -> str:
        return f"openai/{self._model}"


# ── Anthropic Client ──────────────────────────────────────────────────────────

class AnthropicClient(BaseModelClient):
    """Anthropic Claude API client."""

    def __init__(self, config: dict):
        import anthropic
        self._client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )
        self._model = config["model"]["anthropic"]["model"]
        self._temperature = config["model"]["anthropic"].get(
            "temperature", 0.0
        )
        self._max_tokens = config["model"]["anthropic"].get(
            "max_tokens", 2000
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[
                {"role": "user", "content": user},
            ],
        )
        return response.content[0].text

    def provider_name(self) -> str:
        return f"anthropic/{self._model}"


# ── Factory ───────────────────────────────────────────────────────────────────

def get_client(config: dict) -> BaseModelClient:
    """
    Returns the correct model client based on config.
    Switch provider in configs/config.yaml — no code changes needed.
    """
    provider = config["model"]["provider"]

    if provider == "ollama":
        client = OllamaClient(config)
    elif provider == "openai":
        client = OpenAIClient(config)
    elif provider == "anthropic":
        client = AnthropicClient(config)
    else:
        raise ValueError(
            f"Unknown provider: '{provider}'. "
            f"Choose from: ollama / openai / anthropic"
        )

    console.print(f"[dim]Model: {client.provider_name()}[/dim]")
    return client


# ── Connection Test ───────────────────────────────────────────────────────────

def test_connection(config: dict) -> bool:
    """Tests model connection before pipeline execution."""
    console.print(
        "\n[bold cyan]SurgiBrief — Model Connection Test[/bold cyan]"
    )
    try:
        client = get_client(config)
        console.print(
            f"[cyan]Provider:[/cyan] {client.provider_name()}"
        )
        response = client.complete(
            system="You are a helpful assistant.",
            user="Reply with exactly three words: Connection test successful.",
        )
        console.print(f"[green]Response:[/green] {response.strip()}")
        console.print(
            "[bold green]Connection test passed.[/bold green]\n"
        )
        return True
    except Exception as e:
        console.print(
            f"[bold red]Connection test failed: {e}[/bold red]\n"
        )
        return False


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    test_connection(config)