"""Optional trade rationale narrator with deterministic fallback and disk cache."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from src.models import Bond, Client, Proposal


class Narrator(Protocol):
    """Interface for generating a one-line rationale for a trade proposal."""

    def narrate(self, proposal: Proposal, bond: Bond, client: Client) -> str: ...


class DeterministicNarrator:
    """Zero-dependency template narrator used when LLM is disabled or unavailable."""

    def narrate(self, proposal: Proposal, bond: Bond, client: Client) -> str:
        return (
            f"{proposal.side.value} {proposal.quantity}x {bond.id} "
            f"({bond.rating.value}, {bond.sector}) for {client.risk_profile.value} client"
        )


class CachedLLMNarrator:
    """Optional LLM narrator backed by a JSON disk cache and deterministic fallback."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        cache_path: str | Path = "results/narrator_cache.json",
        llm_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.enabled = enabled
        self.cache_path = Path(cache_path)
        self._llm_fn = llm_fn
        self._fallback = DeterministicNarrator()
        self._cache: dict[str, str] = self._load_cache()

    def _load_cache(self) -> dict[str, str]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return dict(data) if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, sort_keys=True), encoding="utf-8")

    def narrate(self, proposal: Proposal, bond: Bond, client: Client) -> str:
        if not self.enabled or self._llm_fn is None:
            return self._fallback.narrate(proposal, bond, client)

        prompt = (
            f"One-line rationale for {proposal.side.value} {proposal.quantity} "
            f"{bond.id} ({bond.rating.value}, {bond.sector}) for {client.risk_profile.value}"
        )
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        if key in self._cache:
            return self._cache[key]

        try:
            response = self._llm_fn(prompt).strip().splitlines()[0][:160]
            if not response:
                return self._fallback.narrate(proposal, bond, client)
            self._cache[key] = response
            self._save_cache()
            return response
        except Exception:
            return self._fallback.narrate(proposal, bond, client)
