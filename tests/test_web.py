"""Unit tests for the PatchForge Web UI & JSON API server."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from task_factory.web import create_server


def test_web_server_serves_index_and_artifacts(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "tasks.json").write_text("[]", encoding="utf-8")
    (artifacts_dir / "results.json").write_text("[]", encoding="utf-8")

    server = create_server(
        host="127.0.0.1",
        port=0,
        artifacts_dir=artifacts_dir,
        workspace_root=tmp_path / "workspaces",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "PatchForge" in html

        with opener.open(f"http://127.0.0.1:{port}/api/artifacts", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["tasks"] == []
            assert data["summary"]["tasks_total"] == 0

        with opener.open(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
            assert st["status"] == "idle"
    finally:
        server.shutdown()
        server.server_close()
