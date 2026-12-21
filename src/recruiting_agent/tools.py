"""Herramientas que el agente puede invocar.

Todas validan su entrada y devuelven texto legible. Si algo falla lanzan
`ToolInputError`, que el ToolNode convierte en un mensaje de error para que
el modelo corrija los argumentos (en vez de romper la conversación).
"""
from __future__ import annotations

import csv
import logging
import unicodedata
from datetime import date
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from .memory import CONTACT_STATES, PROFILE_FIELDS, LongTermMemory, MemoryError_
from .rag import KnowledgeBase, format_chunks

log = logging.getLogger("recruiting_agent.tools")

DIVISIONS = ("NCAA D1", "NCAA D2", "NCAA D3", "NAIA", "NJCAA")


class ToolInputError(ValueError):
    pass


def _user_id(config: RunnableConfig | None) -> str:
    uid = ((config or {}).get("configurable") or {}).get("user_id")
    if not uid:
        raise ToolInputError("No se ha identificado al usuario (falta user_id en la configuración).")
    return str(uid)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return text.strip().lower()


def normalize_division(value: str) -> str | None:
    v = _norm(value).replace("division", "d").replace(" ", "").replace("-", "")
    mapping = {"d1": "NCAA D1", "ncaad1": "NCAA D1", "di": "NCAA D1", "ncaadi": "NCAA D1",
               "d2": "NCAA D2", "ncaad2": "NCAA D2", "dii": "NCAA D2", "ncaadii": "NCAA D2",
               "d3": "NCAA D3", "ncaad3": "NCAA D3", "diii": "NCAA D3", "ncaadiii": "NCAA D3",
               "naia": "NAIA", "njcaa": "NJCAA", "juco": "NJCAA", "juniorcollege": "NJCAA"}
    return mapping.get(v)


def load_programs(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        raise ToolInputError(f"No se encuentra el catálogo de programas ({csv_path.name}).")
    with csv_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_tools(memory: LongTermMemory, kb: KnowledgeBase, programs_csv: Path) -> list:
    """Crea las herramientas ligadas a la memoria, la base de conocimiento y el catálogo."""

    @tool
    def buscar_documentacion(consulta: str) -> str:
        """Busca en la base de conocimiento de recruiting (divisiones NCAA/NAIA, elegibilidad,
        becas, cómo contactar entrenadores, calendario, visado de estudiante). Úsala SIEMPRE
        antes de responder preguntas sobre normas o procesos. Devuelve fragmentos con su fuente."""
        consulta = (consulta or "").strip()
        if len(consulta) < 3:
            raise ToolInputError("La consulta es demasiado corta; describe qué quieres buscar.")
        return format_chunks(kb.search(consulta[:500]))

    @tool
    def buscar_programas(estado: str = "", division: str = "", ciudad: str = "", max_resultados: int = 5) -> str:
        """Busca universidades con fútbol masculino en el catálogo local.
        estado: estado de EE. UU. (p. ej. 'Texas', 'California', 'Florida'); vacío = todos.
        division: 'NCAA D1', 'NCAA D2', 'NCAA D3', 'NAIA' o 'NJCAA'; vacío = todas.
        ciudad: ciudad o área (p. ej. 'Los Angeles', 'Miami'); vacío = todas."""
        if not 1 <= int(max_resultados) <= 20:
            raise ToolInputError("max_resultados debe estar entre 1 y 20.")
        div = None
        if division.strip():
            div = normalize_division(division)
            if div is None:
                raise ToolInputError(f"División '{division}' no reconocida. Usa una de: {', '.join(DIVISIONS)}")
        rows = load_programs(programs_csv)
        out = [
            r for r in rows
            if (not estado.strip() or _norm(estado) in _norm(r["estado"]))
            and (not div or r["division"] == div)
            and (not ciudad.strip() or _norm(ciudad) in _norm(r["ciudad"]) or _norm(ciudad) in _norm(r.get("area", "")))
        ]
        if not out:
            return ("No hay programas en el catálogo que cumplan esos filtros "
                    f"(estado='{estado}', división='{division}', ciudad='{ciudad}'). Prueba a ampliar la búsqueda.")
        lines = [f"{len(out)} programa(s) encontrados (mostrando {min(len(out), int(max_resultados))}):"]
        for r in out[: int(max_resultados)]:
            lines.append(
                f"- {r['universidad']} | {r['ciudad']}, {r['estado']} | {r['division']} | "
                f"conferencia: {r['conferencia']} | contacto: {r['contacto_entrenador'] or 'n/d'} | {r['notas']}"
            )
        lines.append("Nota: datos del catálogo local; verifica siempre en la web oficial del equipo.")
        return "\n".join(lines)

    @tool
    def guardar_dato_perfil(campo: str, valor: str, config: RunnableConfig) -> str:
        """Guarda (o actualiza) un dato del perfil del jugador en la memoria a largo plazo.
        Úsala cuando el usuario te cuente algo sobre sí mismo (posición, altura, GPA, club,
        vídeo, preferencias...). Campos válidos: nombre, posicion, pierna, altura, peso,
        fecha_nacimiento, nacionalidad, club_actual, historial, estadisticas, gpa, estudios,
        idiomas, video, email, telefono, preferencias, objetivo."""
        try:
            key = memory.set_profile_field(_user_id(config), campo, valor)
        except MemoryError_ as exc:
            raise ToolInputError(str(exc)) from exc
        return f"Guardado: {PROFILE_FIELDS[key]} = {valor.strip()}"

    @tool
    def ver_perfil(config: RunnableConfig) -> str:
        """Muestra el perfil del jugador guardado en la memoria a largo plazo."""
        profile = memory.get_profile(_user_id(config))
        if not profile:
            return "El perfil está vacío. Pide al usuario sus datos (posición, altura, club, GPA, vídeo...)."
        return "\n".join(f"- {PROFILE_FIELDS.get(k, k)}: {v}" for k, v in profile.items())

    @tool
    def registrar_contacto(universidad: str, estado: str, entrenador: str = "", email: str = "",
                           notas: str = "", config: RunnableConfig = None) -> str:
        """Registra o actualiza el seguimiento de un contacto con una universidad.
        estado: uno de pendiente, enviado, respondido, interesado, descartado, oferta."""
        try:
            res = memory.upsert_contact(_user_id(config), universidad, estado, entrenador, email, notas)
        except MemoryError_ as exc:
            raise ToolInputError(str(exc)) from exc
        return f"Seguimiento actualizado: {res['universidad']} → {res['estado']}"

    @tool
    def ver_seguimiento(config: RunnableConfig) -> str:
        """Lista las universidades contactadas y el estado de cada contacto."""
        rows = memory.list_contacts(_user_id(config))
        if not rows:
            return "Todavía no hay contactos registrados."
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["estado"]] = counts.get(r["estado"], 0) + 1
        lines = ["Resumen: " + ", ".join(f"{k}: {v}" for k, v in counts.items())]
        for r in rows:
            lines.append(f"- {r['universidad']} | {r['estado']} | {r['entrenador'] or 'sin entrenador'} | "
                         f"{r['email'] or 'sin email'} | {r['notas'] or ''}")
        return "\n".join(lines)

    @tool
    def redactar_email_entrenador(universidad: str, entrenador: str = "", idioma: str = "en",
                                  config: RunnableConfig = None) -> str:
        """Genera un borrador de email para un entrenador usando el perfil guardado del jugador.
        idioma: 'en' (inglés, recomendado para EE. UU.) o 'es'. Si faltan datos clave del perfil,
        indica cuáles hay que pedir al usuario."""
        if not (universidad or "").strip():
            raise ToolInputError("Indica la universidad destinataria.")
        if idioma not in ("en", "es"):
            raise ToolInputError("idioma debe ser 'en' o 'es'.")
        p = memory.get_profile(_user_id(config))
        missing = [PROFILE_FIELDS[k] for k in ("nombre", "posicion", "club_actual", "video") if k not in p]
        if missing:
            return "FALTAN_DATOS: antes de redactar el email pide al usuario: " + ", ".join(missing)
        coach = entrenador.strip() or ("Coach" if idioma == "en" else "entrenador/a")
        uni = universidad.strip()
        if idioma == "en":
            body = [
                f"Subject: {p.get('posicion')} – {p.get('nombre')} – interested in {uni} Men's Soccer",
                "",
                f"Dear {coach},",
                "",
                f"My name is {p['nombre']}, a {p['posicion']} currently playing for {p['club_actual']}. "
                f"I am very interested in {uni} and would love to contribute to your program.",
                "",
            ]
            facts = [(k, lbl) for k, lbl in (("altura", "Height"), ("peso", "Weight"), ("pierna", "Dominant foot"),
                                             ("gpa", "GPA"), ("estudios", "Intended major"),
                                             ("idiomas", "Languages"), ("estadisticas", "Stats"))]
            for k, lbl in facts:
                if k in p:
                    body.append(f"- {lbl}: {p[k]}")
            body += ["", f"Highlights: {p['video']}", "",
                     "I would appreciate any feedback and the chance to talk about next steps.",
                     "", "Best regards,", p["nombre"]]
        else:
            body = [
                f"Asunto: {p['posicion']} – {p['nombre']} – interés en {uni}",
                "", f"Estimado/a {coach}:", "",
                f"Me llamo {p['nombre']}, juego de {p['posicion']} en {p['club_actual']} y estoy muy interesado en {uni}.",
                "", f"Vídeo: {p['video']}", "", "Un saludo,", p["nombre"],
            ]
        for k in ("email", "telefono"):
            if k in p:
                body.append(p[k])
        return "\n".join(body)

    @tool
    def dias_hasta(fecha_iso: str) -> str:
        """Calcula cuántos días faltan hasta una fecha (formato AAAA-MM-DD), p. ej. una fecha
        límite de solicitud o el inicio de la temporada."""
        try:
            target = date.fromisoformat(fecha_iso.strip())
        except ValueError as exc:
            raise ToolInputError("Formato de fecha no válido; usa AAAA-MM-DD.") from exc
        delta = (target - date.today()).days
        if delta < 0:
            return f"La fecha {target.isoformat()} ya pasó hace {-delta} días."
        return f"Faltan {delta} días hasta el {target.isoformat()}."

    return [buscar_documentacion, buscar_programas, guardar_dato_perfil, ver_perfil,
            registrar_contacto, ver_seguimiento, redactar_email_entrenador, dias_hasta]
