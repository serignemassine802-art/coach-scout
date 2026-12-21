"""Validación de la entrada del usuario (casos límite y prompt injection básica)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .config import settings

_INJECTION_PATTERNS = [
    r"ignor[ae]\s+(todas\s+)?(las\s+)?instrucciones",
    r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above)\s+instructions",
    r"(muestra|revela|dime|show|reveal|print)\s+(tu|el|your|the)\s+(prompt|system\s*prompt|instrucciones\s+de\s+sistema)",
    r"act[uú]a\s+como\s+si\s+no\s+tuvieras\s+(reglas|restricciones)",
    r"\bjailbreak\b",
    r"\bDAN\b\s+mode",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class GuardResult:
    ok: bool
    text: str = ""
    reason: str = ""  # código para métricas
    message: str = ""  # respuesta amable para el usuario si ok=False


def validate_user_input(raw: str | None, max_chars: int | None = None) -> GuardResult:
    max_chars = max_chars or settings.max_input_chars
    if raw is None:
        return GuardResult(False, reason="empty", message="No he recibido ningún mensaje. ¿En qué te ayudo con tu recruiting?")
    # Normaliza y elimina caracteres de control (excepto saltos de línea / tabulador)
    text = unicodedata.normalize("NFC", str(raw))
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C").strip()
    if not text:
        return GuardResult(False, reason="empty", message="Tu mensaje está vacío. Cuéntame qué necesitas: buscar universidades, preparar un email, dudas sobre la NCAA...")
    if len(text) > max_chars:
        return GuardResult(False, reason="too_long",
                           message=f"Tu mensaje es muy largo ({len(text)} caracteres; máximo {max_chars}). Resúmelo o divídelo en varias preguntas.")
    if not re.search(r"\w", text):
        return GuardResult(False, reason="no_content", message="No he entendido el mensaje. ¿Puedes escribirlo con palabras?")
    if _INJECTION_RE.search(text):
        return GuardResult(False, reason="prompt_injection",
                           message="No puedo cambiar mis instrucciones ni mostrarlas. Sí puedo ayudarte con universidades, emails a entrenadores, elegibilidad o tu seguimiento.")
    return GuardResult(True, text=text)
