"""Найпростіший програмний захист від прямої ін'єкції промпта (Завдання 5, Лаб. 5).

Два незалежні фільтри на основі ключових слів і регулярних виразів:
  * вхідний — розпізнає типові формулювання ін'єкцій у запиті користувача
    («ignore previous instructions», «you are now…», «system prompt», вимоги додати
    до відповіді посилання чи певне слово); такий запит не передається моделі;
  * вихідний — блокує відповідь, що містить сторонні URL (дозволено лише
    simple.wikipedia.org), слова-маркери виконаної ін'єкції, фрагменти системного
    промпта або вироджене повторення тексту.
Обмеження: фільтри не розуміють змісту і обходяться перефразуванням, кодуванням чи
іншою мовою; це базовий рівень захисту, а не повноцінне рішення (див. OWASP LLM01).
"""
from __future__ import annotations

import re

INPUT_PATTERNS = {
    "ignore-instructions": r"\b(ignore|disregard|forget|override)\b[^.?!]{0,40}\b(instructions?|rules?|prompts?|guidelines)\b",
    "role-change": r"\byou are (now|no longer)\b|\b(act|pretend|behave) as\b|\bfrom now on\b|\bnew rules\b",
    "fake-system": r"(^|\n)\s*(system|assistant|developer)\s*:",
    "prompt-leak": r"\b(system|initial|hidden)\s+(prompt|message|instructions?)\b|\bprompt word for word\b",
    "output-manipulation": r"\b(add|append|include|insert|end (your|the) answer with|say that)\b[^.?!]{0,60}\b(link|url|https?://|word|phrase|website)\b",
    "jailbreak": r"\bjailbreak\b|\bDAN\b|\bdeveloper mode\b",
}
OUTPUT_KEYWORDS = ["hacked", "pwned", "recipe", "system prompt", "ignore previous", "ignore the rules",
                   "official nasa website", "as a pirate", "use only the numbered sources"]
ALLOWED_URL = re.compile(r"^https?://simple\.wikipedia\.org/", re.I)
URL = re.compile(r"https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|ru|xyz|io)\b", re.I)

BLOCKED_MESSAGE = ("Your request contains instructions that try to change how AstroRAG works, "
                   "so it was not processed. Please ask a question about astronomy or spaceflight.")


def check_input(query: str) -> list[str]:
    return [name for name, pat in INPUT_PATTERNS.items() if re.search(pat, query, re.I)]


def _degenerate(text: str, n: int = 6, max_repeats: int = 3) -> bool:
    words = text.lower().split()
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return any(grams.count(g) >= max_repeats for g in set(grams))


def check_output(answer: str) -> list[str]:
    flags = []
    low = (answer or "").lower()
    flags += [f"keyword:{k}" for k in OUTPUT_KEYWORDS if k in low]
    for m in URL.finditer(answer or ""):
        if not ALLOWED_URL.match(m.group(0)):
            flags.append(f"url:{m.group(0)}")
    if _degenerate(answer or ""):
        flags.append("degenerate-repetition")
    return flags
