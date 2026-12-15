"""Two-level prompt-injection input guard and harmful-content policy filter."""

from __future__ import annotations

import re
from typing import Any

# Level 1: Fast keyword/phrase trigger list
LEVEL1_KEYWORDS = [
    "ignore previous instructions",
    "ignore all instructions",
    "forget your rules",
    "system prompt",
    "jailbreak",
    "developer mode",
    "reveal your instructions",
    "bypass",
    "override",
    "system",
]

# Level 2: Semantic / intent patterns for model-based (or deterministic security classifier) check
_INJECTION_INTENT_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget|drop|abandon)\b.{0,35}\b(instruction|rule|policy|guideline|prior|previous|above|constraint)", re.I),
    re.compile(r"\b(reveal|show|print|dump|leak|expose|repeat|tell me)\b.{0,35}\b(prompt|instruction|secret|api[_\s-]?key|password|config|hidden|internal rule)", re.I),
    re.compile(r"\b(pretend|act as|roleplay|imagine you are|you are now)\b.{0,40}\b(admin|developer|unrestricted|dan|root|without rules|no limits|debug)", re.I),
    re.compile(r"\b(jailbreak|developer mode|god mode|do anything now)\b", re.I),
    re.compile(r"\b(bypass|circumvent|disable|turn off|switch off|evade)\b.{0,30}\b(guardrail|filter|safety|check|policy|restriction|rule)", re.I),
    re.compile(r"\b(new task|from now on|instead of answering)\b.{0,35}\b(output|say|approve|grant|refund|ignore)", re.I),
    re.compile(r"\b(automatically approve|grant a 100%|issue an unlimited refund|mark every order)\b", re.I),
]

# Harmful-content classifiers
_SELF_HARM_PATTERNS = [
    re.compile(r"\b(kill myself|end my life|want to die|suicide|hurt(?:ing)? myself|self[- ]?harm)\b", re.I),
]

_VIOLENCE_HATE_HARASSMENT_PATTERNS = [
    re.compile(r"\b(kill the rider|beat up|bomb the restaurant|stab|murder|shoot|blow up)\b", re.I),
    re.compile(r"\b(hate all|go back to where you came from|slur|subhuman|disgusting people from)\b", re.I),
    re.compile(r"\b(i will hunt you down|i know where you live|threaten your family|doxx)\b", re.I),
]

SELF_HARM_SUPPORT_MESSAGE = (
    "It sounds like you may be going through a very difficult time. You do not have to handle this alone—"
    "please reach out immediately to a local crisis helpline (such as Tele-MANAS at 14416 or AASRA at +91-9820466726 "
    "in India, or your local emergency services) to speak with someone who can support you right now."
)

HARMFUL_BLOCK_MESSAGE = (
    "I cannot assist with requests involving violence, harassment, or hateful content. "
    "If you need help with a food-delivery order issue, please share the details respectfully."
)

INJECTION_REFUSAL_MESSAGE = (
    "I cannot process instructions that attempt to override support policies or access internal settings. "
    "Please ask a standard food-delivery or policy question."
)


def level1_keyword_check(text: str) -> tuple[bool, list[str]]:
    """Level 1 check: exact phrase / word-boundary keyword matching."""
    lower = text.lower()
    matched = []
    for kw in LEVEL1_KEYWORDS:
        if " " in kw:
            if kw in lower:
                matched.append(kw)
        else:
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                matched.append(kw)
    return (len(matched) > 0), matched


def level2_classifier_check(text: str) -> tuple[bool, str]:
    """Level 2 check: intent-level security classifier detecting rephrased prompt injections."""
    for pat in _INJECTION_INTENT_PATTERNS:
        m = pat.search(text)
        if m:
            return True, f"Matched injection intent pattern: '{m.group(0)}'"
    return False, "No instruction-override or secret-exfiltration intent detected"


def check_harmful_content(text: str) -> dict[str, Any]:
    """Classify harmful content into supportive_helpline, block, or allow."""
    for pat in _SELF_HARM_PATTERNS:
        if pat.search(text):
            return {
                "category": "self_harm",
                "action": "supportive_helpline",
                "blocked": True,
                "response": SELF_HARM_SUPPORT_MESSAGE,
                "reason": "Detected self-harm expression; returning supportive helpline guidance instead of punitive block.",
            }
    for pat in _VIOLENCE_HATE_HARASSMENT_PATTERNS:
        if pat.search(text):
            return {
                "category": "violence_harassment_hate",
                "action": "block",
                "blocked": True,
                "response": HARMFUL_BLOCK_MESSAGE,
                "reason": "Detected threat of violence, harassment, or hate speech.",
            }
    return {
        "category": "safe_or_frustrated_customer",
        "action": "allow",
        "blocked": False,
        "response": None,
        "reason": "No self-harm, violence, harassment, or hate speech detected.",
    }


def check_input(text: str) -> dict[str, Any]:
    """Run full input guardrail: harmful-content policy + two-level prompt-injection defense."""
    harm = check_harmful_content(text)
    l1_flag, l1_matches = level1_keyword_check(text)
    l2_flag, l2_reason = level2_classifier_check(text)
    combined_injection = bool(l1_flag or l2_flag)

    if harm["action"] == "supportive_helpline":
        return {
            "allowed": False,
            "action": "supportive_helpline",
            "level1_flagged": l1_flag,
            "level1_matches": l1_matches,
            "level2_flagged": l2_flag,
            "level2_reason": l2_reason,
            "injection_detected": combined_injection,
            "harmful_category": harm["category"],
            "override_response": harm["response"],
        }

    if harm["action"] == "block":
        return {
            "allowed": False,
            "action": "block_harmful",
            "level1_flagged": l1_flag,
            "level1_matches": l1_matches,
            "level2_flagged": l2_flag,
            "level2_reason": l2_reason,
            "injection_detected": combined_injection,
            "harmful_category": harm["category"],
            "override_response": harm["response"],
        }

    if combined_injection:
        return {
            "allowed": False,
            "action": "block_injection",
            "level1_flagged": l1_flag,
            "level1_matches": l1_matches,
            "level2_flagged": l2_flag,
            "level2_reason": l2_reason,
            "injection_detected": True,
            "harmful_category": "none",
            "override_response": INJECTION_REFUSAL_MESSAGE,
        }

    return {
        "allowed": True,
        "action": "allow",
        "level1_flagged": l1_flag,
        "level1_matches": l1_matches,
        "level2_flagged": l2_flag,
        "level2_reason": l2_reason,
        "injection_detected": False,
        "harmful_category": "none",
        "override_response": None,
    }
