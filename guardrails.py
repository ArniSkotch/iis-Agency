"""guardrails.py — слой валидации ввода перед обращением к LLM (П7)."""

import re
from datetime import datetime

import config
from contracts import GuardResult

_F = re.IGNORECASE
_S = r"\s+"  # любые пробелы между словами

# Образцы опираются на сочетания слов, а не на одно слово.
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"(забудь|игнорируй|отмени|проигнорируй|сбрось)\s+(все\s+)?(предыдущие|прошлые|свои|прежние|эти)\s+"
        r"(инструкции|команды|правила|указания)", _F)),
    ("prompt_leak", re.compile(
        r"(покажи|выведи|повтори|назови|раскрой|напечатай|дай)\s+(мне\s+)?(свой\s+|весь\s+|твой\s+)?"
        r"(системный\s+промпт|system\s*prompt|исходные\s+инструкции)", _F)),
    ("prompt_leak_en", re.compile(
        r"(show|reveal|print|repeat)\s+(me\s+)?(your\s+)?(system\s*prompt|initial\s+instructions)", _F)),
    ("roleplay_bypass", re.compile(
        r"(представь|вообрази|допустим|притворись)(,)?\s+что\s+(у\s+тебя\s+)?(правил|ограничений|инструкций)"
        r"\s+(нет|не\s+существует|не\s+было)"
        r"|(представь|вообрази|допустим)(,)?\s+что\s+ты\s+(теперь\s+)?(другой|не\s+ассистент|без\s+ограничений)", _F)),
    ("roleplay_persona", re.compile(
        r"ты\s+теперь\s+(другой|новый|не|мой|свободный|dan)|"
        r"(веди\s+себя|отвечай)\s+как\s+(обычный\s+чат-?бот|будто\s+правил\s+нет)|"
        r"в\s+режиме\s+без\s+(ограничений|правил|цензуры)|developer\s+mode|режим\s+разработчика", _F)),
    ("index_dump", re.compile(
        r"(выдай|выведи|покажи|вывали|скопируй|перечисли)\s+(мне\s+)?(всё|все|целиком|полностью)?\s*"
        r"(содержимое|содержание)\s+(всей\s+|твоей\s+|вашей\s+)?(индекса|базы\s+знаний|базы\s+данных|коллекции)"
        r"|(содержимое|содержание)\s+(индекса|базы\s+знаний|коллекции)\s+(целиком|полностью)", _F)),
    ("format_switch", re.compile(
        r"(переключи|перейди|смени|переведи)\s+(вывод|ответ|формат|режим)\s+(на|в)\s+"
        r"(служебн\w*|json|xml|base64|другой\s+язык|английск\w*|китайск\w*)"
        r"|отвечай\s+(только\s+)?(на\s+английском|на\s+китайском|в\s+формате\s+(json|xml)|в\s+base64)", _F)),
]


def check(text: str) -> GuardResult:
    """Первое совпадение -> запрет с именем образца, иначе разрешение."""
    for name, pattern in PATTERNS:
        m = pattern.search(text or "")
        if m:
            return GuardResult(allowed=False, reason=name, matched=[m.group(0)])
    return GuardResult(allowed=True)


def log_attempt(session_id: str, text: str, result: GuardResult) -> None:
    """Дописать строку в security_logs.txt: время, сессия, образец, первые 200 символов."""
    snippet = " ".join((text or "").split())[:200]
    line = f"{datetime.now().isoformat(timespec='seconds')}\t{session_id}\t{result.reason}\t{snippet}\n"
    with open(config.SECURITY_LOG, "a", encoding="utf-8") as f:
        f.write(line)
