"""Memoria del agente.

- Corto plazo: historial de cada conversación, guardado por LangGraph en un
  checkpointer SQLite (clave = thread_id). Ver `get_checkpointer`.
- Largo plazo: perfil del jugador y seguimiento de contactos con entrenadores,
  guardado por usuario (clave = user_id) en `LongTermMemory`. Sobrevive entre
  conversaciones y se inyecta en el prompt de sistema en cada turno.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

# Campos de perfil permitidos (evita que el modelo invente claves arbitrarias)
PROFILE_FIELDS: dict[str, str] = {
    "nombre": "Nombre completo",
    "posicion": "Posición en el campo",
    "pierna": "Pierna dominante",
    "altura": "Altura",
    "peso": "Peso",
    "fecha_nacimiento": "Fecha de nacimiento",
    "nacionalidad": "Nacionalidad / ciudad de origen",
    "club_actual": "Club o universidad actual",
    "historial": "Historial deportivo",
    "estadisticas": "Estadísticas destacadas",
    "gpa": "Nota media (GPA)",
    "estudios": "Estudios / carrera deseada",
    "idiomas": "Idiomas",
    "video": "Enlace a vídeo de highlights",
    "email": "Email de contacto",
    "telefono": "Teléfono",
    "preferencias": "Preferencias (estados, división, clima, beca...)",
    "objetivo": "Objetivo de recruiting",
}

CONTACT_STATES = ("pendiente", "enviado", "respondido", "interesado", "descartado", "oferta")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class MemoryError_(ValueError):
    """Error de validación de memoria (se devuelve al modelo como mensaje)."""


def normalize_field(campo: str) -> str:
    key = (campo or "").strip().lower()
    key = (
        key.replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u")
        .replace(" ", "_").replace("-", "_")
    )
    aliases = {"position": "posicion", "height": "altura", "weight": "peso", "nota_media": "gpa",
               "highlights": "video", "club": "club_actual", "carrera": "estudios", "pie": "pierna"}
    return aliases.get(key, key)


class LongTermMemory:
    def __init__(self, db_path: Path | str):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._shared = sqlite3.connect(":memory:", check_same_thread=False) if self.db_path == ":memory:" else None
        self._init()

    @contextmanager
    def _conn(self):
        with self._lock:
            conn = self._shared or sqlite3.connect(self.db_path)
            try:
                yield conn
                conn.commit()
            finally:
                if self._shared is None:
                    conn.close()

    def _init(self) -> None:
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS profile (
                    user_id TEXT NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL,
                    updated_at TEXT NOT NULL, PRIMARY KEY (user_id, field))"""
            )
            c.execute(
                """CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
                    university TEXT NOT NULL, coach TEXT, email TEXT, status TEXT NOT NULL,
                    notes TEXT, updated_at TEXT NOT NULL,
                    UNIQUE (user_id, university))"""
            )

    # ---------- Perfil ----------
    def set_profile_field(self, user_id: str, campo: str, valor: str) -> str:
        key = normalize_field(campo)
        if key not in PROFILE_FIELDS:
            raise MemoryError_(
                f"Campo '{campo}' no válido. Campos permitidos: {', '.join(PROFILE_FIELDS)}"
            )
        value = (valor or "").strip()
        if not value:
            raise MemoryError_("El valor no puede estar vacío.")
        if len(value) > 500:
            raise MemoryError_("El valor es demasiado largo (máx. 500 caracteres).")
        if key == "email" and not _EMAIL_RE.match(value):
            raise MemoryError_(f"'{value}' no parece un email válido.")
        with self._conn() as c:
            c.execute(
                "INSERT INTO profile VALUES (?,?,?,?) ON CONFLICT(user_id, field) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (user_id, key, value, _now()),
            )
        return key

    def get_profile(self, user_id: str) -> dict[str, str]:
        with self._conn() as c:
            rows = c.execute("SELECT field, value FROM profile WHERE user_id=? ORDER BY field", (user_id,)).fetchall()
        return dict(rows)

    def delete_profile(self, user_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM profile WHERE user_id=?", (user_id,))
            c.execute("DELETE FROM contacts WHERE user_id=?", (user_id,))

    # ---------- Seguimiento de contactos ----------
    def upsert_contact(self, user_id: str, university: str, status: str, coach: str = "",
                       email: str = "", notes: str = "") -> dict:
        university = (university or "").strip()
        if not university:
            raise MemoryError_("Falta el nombre de la universidad.")
        status = (status or "").strip().lower()
        if status not in CONTACT_STATES:
            raise MemoryError_(f"Estado '{status}' no válido. Usa uno de: {', '.join(CONTACT_STATES)}")
        email = (email or "").strip()
        if email and not _EMAIL_RE.match(email):
            raise MemoryError_(f"'{email}' no parece un email válido.")
        with self._conn() as c:
            c.execute(
                """INSERT INTO contacts (user_id, university, coach, email, status, notes, updated_at)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(user_id, university) DO UPDATE SET
                     coach=COALESCE(NULLIF(excluded.coach,''), contacts.coach),
                     email=COALESCE(NULLIF(excluded.email,''), contacts.email),
                     status=excluded.status,
                     notes=COALESCE(NULLIF(excluded.notes,''), contacts.notes),
                     updated_at=excluded.updated_at""",
                (user_id, university, coach.strip(), email, status, notes.strip(), _now()),
            )
        return {"universidad": university, "estado": status}

    def list_contacts(self, user_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT university, coach, email, status, notes, updated_at FROM contacts WHERE user_id=? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        keys = ("universidad", "entrenador", "email", "estado", "notas", "actualizado")
        return [dict(zip(keys, r)) for r in rows]


def profile_as_text(profile: dict[str, str]) -> str:
    if not profile:
        return "(todavía no hay datos guardados del jugador)"
    return "\n".join(f"- {PROFILE_FIELDS.get(k, k)}: {v}" for k, v in profile.items())


def get_checkpointer(db_path: Path | str):
    """Checkpointer SQLite de LangGraph para la memoria de corto plazo."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
