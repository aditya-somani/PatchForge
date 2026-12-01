"""Groq LLM client with circular round-robin API key rotation and rate-limit failover.

Reads comma-separated keys from ``GROQ_API_KEYS`` (or ``GROQ_API_KEY``) in the
environment or a local ``.env`` file, distributes requests round-robin across
keys, and automatically fails over to the next key on HTTP 429 / quota errors.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from task_factory.schemas import GeneratedTask
from task_factory.spec_synth import TaskContext

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_RETRYABLE_STATUS_CODES = {401, 403, 429, 500, 502, 503, 504}


class GroqPoolError(RuntimeError):
    """Base error for Groq key pool configuration or request failures."""


class GroqPoolExhaustedError(GroqPoolError):
    """Raised when every API key in the circular pool fails or hits rate limits."""


def load_dotenv_into_env(dotenv_path: Path | str = ".env") -> None:
    """Populate ``os.environ`` from a ``.env`` file without overriding existing vars."""
    path = Path(dotenv_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def parse_api_keys(raw_keys: str | None) -> list[str]:
    """Parse a comma-separated string of API keys into a clean non-empty list."""
    if not raw_keys:
        return []
    return [k.strip() for k in raw_keys.split(",") if k.strip()]


class GroqKeyPool:
    """Circular round-robin pool of Groq API keys with automatic failover."""

    def __init__(
        self,
        api_keys: list[str] | None = None,
        dotenv_path: Path | str = ".env",
        transport: Callable[[str, dict[str, Any], str, int], dict[str, Any]] | None = None,
    ) -> None:
        if api_keys is None:
            load_dotenv_into_env(dotenv_path)
            keys = parse_api_keys(os.environ.get("GROQ_API_KEYS"))
            if not keys:
                keys = parse_api_keys(os.environ.get("GROQ_API_KEY"))
        else:
            keys = [k.strip() for k in api_keys if k.strip()]

        if not keys:
            raise GroqPoolError(
                "No Groq API keys found. Set GROQ_API_KEYS='key1,key2,...' in env or .env."
            )

        self._keys: list[str] = keys
        self._index: int = 0
        self._transport = transport or self._http_post

    @property
    def size(self) -> int:
        return len(self._keys)

    def next_key(self) -> str:
        """Return the next API key in circular round-robin order."""
        key = self._keys[self._index]
        self._index = (self._index + 1) % len(self._keys)
        return key

    @staticmethod
    def _http_post(url: str, payload: dict[str, Any], api_key: str, timeout: int) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "PatchForge/0.1",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_GROQ_MODEL,
        temperature: float = 0.2,
        timeout_seconds: int = 60,
    ) -> str:
        """Send a chat completion request, rotating keys on rate-limit/transient errors."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        errors: list[str] = []

        for _ in range(len(self._keys)):
            key = self.next_key()
            masked = f"...{key[-4:]}" if len(key) >= 4 else "***"
            try:
                data = self._transport(GROQ_CHAT_URL, payload, key, timeout_seconds)
                return str(data["choices"][0]["message"]["content"]).strip()
            except urllib.error.HTTPError as exc:
                errors.append(f"key({masked}): HTTP {exc.code}")
                if exc.code in _RETRYABLE_STATUS_CODES:
                    continue
                raise GroqPoolError(f"Non-retryable Groq API error ({exc.code}) on {masked}") from exc
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as exc:
                errors.append(f"key({masked}): {type(exc).__name__}: {exc}")
                continue

        raise GroqPoolExhaustedError(
            f"All {len(self._keys)} Groq API key(s) failed: {'; '.join(errors)}"
        )


def make_groq_spec_generator(
    pool: GroqKeyPool,
    model: str = DEFAULT_GROQ_MODEL,
) -> Callable[[TaskContext], tuple[str, str]]:
    """Create a Phase 4 ``SpecGeneratorFn`` backed by the Groq round-robin pool."""

    def _generate(ctx: TaskContext) -> tuple[str, str]:
        t = ctx.target
        prompt = (
            "Write a clear, unambiguous GitHub feature-request issue ticket for implementing "
            f"`{t.symbol_name}` in `{t.file_path}`.\n"
            f"Signature: `{t.signature}`\n"
            f"Parameters: {', '.join(ctx.parameters) or 'none'}\n"
            f"Expected exceptions: {', '.join(ctx.expected_exceptions) or 'none'}\n"
            f"Existing docstring: {ctx.docstring or 'N/A'}\n"
            "Failing test expectations:\n"
            + "\n".join(ctx.failing_test_snippets[:3])
            + "\n\nRules:\n"
            "1. Mention the exact file path, symbol name, all parameter names, and expected exceptions.\n"
            "2. Do NOT write the solution code.\n"
            "3. Return JSON with keys `issue_title` and `issue_description`."
        )
        raw = pool.chat_completion(
            messages=[
                {"role": "system", "content": "You are a senior software engineer writing benchmark specs."},
                {"role": "user", "content": prompt},
            ],
            model=model,
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            return str(parsed["issue_title"]), str(parsed["issue_description"])
        return f"Implement `{t.symbol_name}` in `{t.file_path}`", raw

    return _generate


def _splice_function_into_file(
    stubbed_source: str,
    symbol_name: str,
    replacement_fn_source: str,
) -> str:
    """Replace the stubbed function/method in ``stubbed_source`` with ``replacement_fn_source``."""
    import ast
    import textwrap

    tree = ast.parse(stubbed_source)
    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    if "." in symbol_name:
        cls_name, method_name = symbol_name.split(".", 1)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == method_name:
                        target_node = child
                        break
    else:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol_name:
                target_node = node
                break

    if target_node is None or target_node.end_lineno is None:
        return replacement_fn_source

    lines = stubbed_source.splitlines(keepends=True)
    start_idx = target_node.lineno - 1
    end_idx = target_node.end_lineno
    indent = " " * target_node.col_offset

    dedented = textwrap.dedent(replacement_fn_source).strip("\r\n")
    indented_lines = [
        (f"{indent}{ln}\n" if ln.strip() else "\n") for ln in dedented.splitlines()
    ]
    return "".join([*lines[:start_idx], *indented_lines, *lines[end_idx:]])


def make_groq_patch_solver(
    pool: GroqKeyPool,
    model: str = DEFAULT_GROQ_MODEL,
) -> Callable[[GeneratedTask, str], str]:
    """Create a Phase 5 model solver returning the updated Python file contents."""

    def _solve(task: GeneratedTask, stubbed_file_source: str) -> str:
        src_lines = stubbed_file_source.splitlines()
        if len(src_lines) <= 150:
            prompt = (
                f"Issue: {task.issue_title}\n\n{task.issue_description}\n\n"
                f"Current stubbed contents of `{task.target.file_path}`:\n"
                f"```python\n{stubbed_file_source}\n```\n\n"
                f"Return ONLY the complete updated Python file contents for `{task.target.file_path}` "
                "inside a ```python ... ``` block."
            )
            raw = pool.chat_completion(
                messages=[
                    {"role": "system", "content": "You are an expert Python engineer."},
                    {"role": "user", "content": prompt},
                ],
                model=model,
                temperature=0.0,
            )
            code_match = re.search(r"```python\s*(.*?)```", raw, re.DOTALL)
            return (code_match.group(1) if code_match else raw).strip() + "\n"

        # Focused window for large files (avoids 413 Payload Too Large on free-tier APIs)
        lo = max(0, task.target.start_line - 45)
        hi = min(len(src_lines), task.target.start_line + 35)
        window = "\n".join(src_lines[lo:hi])
        short_name = task.target.symbol_name.split(".")[-1]
        prompt = (
            f"Issue: {task.issue_title}\n\n{task.issue_description}\n\n"
            f"Relevant snippet around `{task.target.symbol_name}` in `{task.target.file_path}`:\n"
            f"```python\n{window}\n```\n\n"
            f"Return ONLY the complete Python implementation of `{short_name}` "
            "(including its `def ...:` signature) inside a ```python ... ``` block."
        )
        raw = pool.chat_completion(
            messages=[
                {"role": "system", "content": "You are an expert Python engineer."},
                {"role": "user", "content": prompt},
            ],
            model=model,
            temperature=0.0,
        )
        code_match = re.search(r"```python\s*(.*?)```", raw, re.DOTALL)
        fn_code = (code_match.group(1) if code_match else raw).strip() + "\n"
        return _splice_function_into_file(stubbed_file_source, task.target.symbol_name, fn_code)

    return _solve
