"""Chat por terminal para probar el agente sin interfaz web.

Uso:  python scripts/cli.py --user serigne
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recruiting_agent.agent import RecruitingAgent  # noqa: E402
from recruiting_agent.llm import check_llm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="demo")
    parser.add_argument("--thread", default=uuid.uuid4().hex[:8])
    args = parser.parse_args()

    ok, detail = check_llm()
    if not ok:
        print(f"Aviso: {detail}")
    agent = RecruitingAgent()
    agent.warmup()
    print("Coach Scout listo. Escribe 'salir' para terminar.\n")
    while True:
        try:
            text = input("Tú: ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in {"salir", "exit", "quit"}:
            break
        r = agent.chat(text, user_id=args.user, thread_id=args.thread)
        print(f"\nCoach Scout: {r.text}\n   [traza {r.trace_id} · {r.latency_s:.1f}s · herramientas: {', '.join(r.tools_used) or '-'}]\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
