"""Minimal, zero-dependency web UI & JSON API server for PatchForge."""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from task_factory.cli import run_factory
from task_factory.reporter import summarize_results
from task_factory.schemas import GeneratedTask, ModelEvalResult

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class DashboardState:
    """Thread-safe container for artifact loading and background factory runs."""

    def __init__(self, artifacts_dir: Path | str = "artifacts", workspace_root: Path | str = "workspaces") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.workspace_root = Path(workspace_root)
        self._lock = threading.Lock()
        self.status: str = "idle"
        self.message: str = "ready"

    def load_artifacts(self) -> dict[str, Any]:
        tasks_file = self.artifacts_dir / "tasks.json"
        results_file = self.artifacts_dir / "results.json"

        tasks: list[GeneratedTask] = []
        results: list[ModelEvalResult] = []

        if tasks_file.is_file():
            raw_tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
            tasks = [GeneratedTask.model_validate(item) for item in raw_tasks]
        if results_file.is_file():
            raw_results = json.loads(results_file.read_text(encoding="utf-8"))
            results = [ModelEvalResult.model_validate(item) for item in raw_results]

        return {
            "tasks": [t.model_dump(mode="json") for t in tasks],
            "results": [r.model_dump(mode="json") for r in results],
            "summary": summarize_results(tasks, results),
        }

    def start_run(self, payload: dict[str, Any]) -> bool:
        with self._lock:
            if self.status == "running":
                return False
            self.status = "running"
            repo_url = str(payload.get("repo_url", "")).strip()
            self.message = repo_url or "factory"

        def _worker() -> None:
            try:
                run_factory(
                    repo_url=repo_url,
                    max_tasks=int(payload.get("max_tasks", 4)),
                    workspace_root=self.workspace_root,
                    output_dir=self.artifacts_dir,
                    isolated_venv=bool(payload.get("isolated_venv", True)),
                    use_groq=bool(payload.get("use_groq", False)),
                    groq_models=payload.get("models") or None,
                )
                with self._lock:
                    self.status = "idle"
                    self.message = "completed"
            except Exception as exc:  # pragma: no cover - surfaced in UI status pill
                with self._lock:
                    self.status = "error"
                    self.message = str(exc)[:180]

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def get_status(self) -> dict[str, str]:
        with self._lock:
            return {"status": self.status, "message": self.message}


def make_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    class PatchForgeHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path == "/index.html":
                html = _STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/artifacts":
                self._send_json(HTTPStatus.OK, state.load_artifacts())
            elif self.path == "/api/status":
                self._send_json(HTTPStatus.OK, state.get_status())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/run":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                started = state.start_run(payload)
                code = HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT
                self._send_json(code, state.get_status())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal output clean

    return PatchForgeHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    artifacts_dir: Path | str = "artifacts",
    workspace_root: Path | str = "workspaces",
) -> ThreadingHTTPServer:
    state = DashboardState(artifacts_dir=artifacts_dir, workspace_root=workspace_root)
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="patchforge-web", description="PatchForge Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--workspace", default="workspaces")
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        artifacts_dir=args.artifacts,
        workspace_root=args.workspace,
    )
    print(f"PatchForge UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
