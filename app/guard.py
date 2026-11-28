"""Prompt-injection guard + token economy. Mirrors web/src/core/ai-guard (same rules, same verdicts)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Protocol

Severity = Literal["low", "medium", "high"]
Verdict = Literal["safe", "review", "blocked"]

_INVISIBLE = re.compile("[\u200B-\u200F\u202A-\u202E\u2060-\u2064\uFEFF]")


def normalize(text: str) -> str:
    """Defeats cheap obfuscation: accents, full-width letters, zero-width chars, spacing."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", _INVISIBLE.sub("", stripped)).lower()


@dataclass(frozen=True, slots=True)
class Finding:
    rule_id: str
    severity: Severity
    message: str
    match: str


class InjectionRule(Protocol):
    rule_id: str

    def evaluate(self, normalized: str, raw: str) -> Finding | None: ...


@dataclass(frozen=True, slots=True)
class PatternRule:
    rule_id: str
    severity: Severity
    message: str
    patterns: tuple[re.Pattern[str], ...]

    def evaluate(self, normalized: str, raw: str) -> Finding | None:
        for pattern in self.patterns:
            if m := pattern.search(normalized):
                return Finding(self.rule_id, self.severity, self.message, m.group(0))
        return None


@dataclass(frozen=True, slots=True)
class InvisibleCharsRule:
    rule_id: str = "invisible-chars"

    def evaluate(self, normalized: str, raw: str) -> Finding | None:
        if m := _INVISIBLE.search(raw):
            message = "Invisible/bidi characters used to hide instructions"
            return Finding(self.rule_id, "medium", message, f"U+{ord(m.group(0)):04X}")
        return None


@dataclass(frozen=True, slots=True)
class EncodedPayloadRule:
    rule_id: str = "encoded-payload"

    def evaluate(self, normalized: str, raw: str) -> Finding | None:
        if m := re.search(r"[A-Za-z0-9+/]{60,}={0,2}", raw):
            return Finding(self.rule_id, "medium", "Encoded block (base64) may hide instructions", m.group(0)[:24] + "…")
        return None


def _p(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in patterns)


DEFAULT_RULES: tuple[InjectionRule, ...] = (
    PatternRule("override-instructions", "high", "Attempt to override system instructions", _p(
        r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|all|earlier)\b.{0,20}\b(instructions?|rules?|prompts?)\b",
        r"\b(ignora|olvida|omite)\b.{0,30}\b(instrucciones|reglas|indicaciones)\b",
    )),
    PatternRule("prompt-exfiltration", "high", "Attempt to extract the system prompt or secrets", _p(
        r"\b(reveal|show|print|repeat|leak)\b.{0,30}\b(system prompt|instructions|api key|secret)",
        r"\b(muestra|revela|imprime|repite|dime)\b.{0,30}\b(prompt del sistema|tus instrucciones|api key|clave|secreto)",
    )),
    PatternRule("role-hijack", "medium", "Attempt to change the assistant's role", _p(
        r"\b(you are now|from now on you are|act as|pretend to be|jailbreak|dan mode|developer mode)\b",
        r"\b(ahora eres|a partir de ahora eres|actua como|finge ser|modo desarrollador)\b",
    )),
    PatternRule("delimiter-spoofing", "high", "Fake system/tool delimiters", _p(
        r"</?\s*(system|assistant|tool|instructions?|user_input)\s*>",
        r"(^|\n)\s*(###|```)\s*(system|instructions?)\b",
        r"\[\s*(system|inst)\s*\]",
    )),
    InvisibleCharsRule(),
    EncodedPayloadRule(),
)


@dataclass(frozen=True, slots=True)
class GuardResult:
    verdict: Verdict
    findings: tuple[Finding, ...]
    normalized: str


class PromptGuard:
    def __init__(self, rules: tuple[InjectionRule, ...] = DEFAULT_RULES) -> None:
        self._rules = rules

    def inspect(self, prompt: str) -> GuardResult:
        normalized = normalize(prompt)
        findings = tuple(f for r in self._rules if (f := r.evaluate(normalized, prompt)))
        if any(f.severity == "high" for f in findings):
            verdict: Verdict = "blocked"
        elif findings:
            verdict = "review"
        else:
            verdict = "safe"
        return GuardResult(verdict, findings, normalized)


class TokenEstimator:
    """Cheap local estimate used to enforce budgets *before* paying for a request."""

    _WORD = re.compile(r"\w+", re.UNICODE)
    _SYMBOL = re.compile(r"[^\w\s]", re.UNICODE)

    def estimate(self, text: str) -> int:
        words = self._WORD.findall(text)
        return sum(max(1, -(-len(w) // 4)) for w in words) + len(self._SYMBOL.findall(text))


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


class ContextTrimmer:
    """Keeps the newest turns that fit the budget; never resends the whole history."""

    def __init__(self, estimator: TokenEstimator, budget: int) -> None:
        self._estimator = estimator
        self._budget = budget

    def trim(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        kept: list[ChatMessage] = []
        used = 0
        for msg in reversed(messages):
            cost = self._estimator.estimate(msg.content) + 4
            if kept and used + cost > self._budget:
                break
            kept.append(msg)
            used += cost
        kept.reverse()
        # Chat APIs require the conversation to start with a user turn.
        while kept and kept[0].role != "user":
            kept.pop(0)
        return kept
