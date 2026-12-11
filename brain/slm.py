"""The tutor's small language model, run locally through llama.cpp.

Starts one llama-server on a random loopback port, keeps it warm, and stops it
with the app. Nothing here reaches the network. When the model or runtime is
missing, available() is False and callers use the extractive floor instead.
"""

from __future__ import annotations

import atexit
import glob
import json
import math
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request


class SLMError(Exception):
    pass


class LocalSLM:
    def __init__(self, data_dir: str = "data"):
        here = [os.path.join(data_dir, "models", "slm"),
                os.path.join(os.path.dirname(sys.executable), "models", "slm"),
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "models", "slm")]
        self.root = os.path.abspath(next((p for p in here if os.path.isdir(p)), here[0]))
        self._proc = None
        self._up = False          # running is not enough: loading takes seconds
        self._port = 0
        self._key = secrets.token_hex(16)
        self._lock = threading.Lock()
        atexit.register(self.stop)

    def _find(self, pattern: str) -> str | None:
        hits = sorted(glob.glob(os.path.join(self.root, "**", pattern),
                                recursive=True))
        return hits[0] if hits else None

    def available(self) -> bool:
        return bool(self._find("*.gguf") and self._find("llama-server.exe"))

    @property
    def name(self) -> str:
        path = self._find("*.gguf")
        return os.path.basename(path) if path else ""

    def ready(self) -> bool:
        return self._up and self._proc is not None and self._proc.poll() is None

    def start(self, timeout: float = 120.0) -> None:
        with self._lock:
            if self.ready():
                return
            if not self.available():
                raise SLMError("tutor model is not installed")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                self._port = s.getsockname()[1]
            self._up = False
            exe = self._find("llama-server.exe")
            threads = max(2, min(6, (os.cpu_count() or 4) - 1))
            self._proc = subprocess.Popen(
                [exe, "-m", self._find("*.gguf"), "-c", "6144", "-np", "2",
                 "-t", str(threads), "--host", "127.0.0.1",
                 "--port", str(self._port), "--api-key", self._key,
                 "--no-webui"],
                cwd=os.path.dirname(exe), stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            end = time.time() + timeout
            while time.time() < end:
                if self._proc.poll() is not None:
                    raise SLMError("the tutor model stopped while loading")
                try:
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{self._port}/health", timeout=2):
                        self._up = True
                        return
                except OSError:
                    time.sleep(0.3)
            self.stop()
            raise SLMError("the tutor model took too long to load")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc, self._up = None, False

    def stream(self, system: str, user: str, max_tokens: int = 220):
        """Yield text pieces as they are generated."""
        self.start()
        body = json.dumps({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.2, "top_p": 0.9, "max_tokens": max_tokens,
            "repeat_penalty": 1.08, "stream": True, "cache_prompt": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    choices = json.loads(data).get("choices") or [{}]
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        yield piece
        except OSError as e:
            raise SLMError(f"the tutor model did not answer: {e}") from e

    def odds(self, system: str, user: str, words: list) -> dict:
        """How the model splits its one-word answer between `words` (sums to 1)."""
        self.start()
        body = json.dumps({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0, "max_tokens": 1, "logprobs": True,
            "top_logprobs": 12, "cache_prompt": True}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                out = json.loads(resp.read())
            top = out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
            raise SLMError(f"the checker did not answer: {e}") from e
        mass = {w: 0.0 for w in words}
        for t in top:
            for w in words:
                if t["token"].strip().lower() == w.lower():
                    mass[w] += math.exp(t["logprob"])
        total = sum(mass.values())
        return {w: m / total if total else 0.0 for w, m in mass.items()}

    def p_yes(self, system: str, user: str) -> float:
        """Probability that the model's one-word answer is yes rather than no."""
        return self.odds(system, user, ["yes", "no"])["yes"]

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 300, temperature: float = 0.3) -> dict:
        """One non-streaming reply constrained to a JSON schema; returns the parsed object."""
        self.start()
        body = json.dumps({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": temperature, "top_p": 0.9, "max_tokens": max_tokens,
            "cache_prompt": True, "stream": False,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "reply", "strict": True,
                                                "schema": schema}}}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                out = json.loads(resp.read())
            return json.loads(out["choices"][0]["message"]["content"])
        except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
            raise SLMError(f"the tutor model did not return valid JSON: {e}") from e
