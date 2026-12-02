from __future__ import annotations

"""Review up to three ranked photos with a local Qwen3-VL server."""

import base64
import json
import os
import random
import secrets
import socket
import subprocess
from collections.abc import Callable, Iterable
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image

from config.settings import PROJECT_ROOT
from src.aesthetics import read_scoring_image


REVIEW_LIMIT = 3
REVIEW_IMAGE_EDGE = 512
REVIEW_SEED = 3407
REVIEW_PROMPT = (
    "下面是同一场景的几张候选照片。选择你更愿意保留的一张。优先考虑主体完整、构图和留白、"
    "表情或动作，以及清楚可见的画面细节。用简短中文指出与另一张相比的一项可核对的画面差别，"
    "理由中用“入选照片”和“另一张”称呼照片。"
    "只返回 JSON 对象，字段 selected_label 为入选照片字母，reason 为一句理由。"
)
QWEN_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct-GGUF"
QWEN_REVISION = "52d6c8ffea26cc873ac5ad116f8631268d7eb503"
QWEN_LANGUAGE_FILE = "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
QWEN_VISION_FILE = "mmproj-Qwen3VL-2B-Instruct-F16.gguf"
QWEN_ALIAS = "smartphoto-qwen"
LLAMA_BUILD = "b12774"


def _image_uri(path: Path) -> str:
    image = read_scoring_image(path)
    image.thumbnail((REVIEW_IMAGE_EDGE, REVIEW_IMAGE_EDGE), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def _review_payload(shuffled: list[Path]) -> tuple[dict, dict[str, str]]:
    content = [{"type": "text", "text": REVIEW_PROMPT}]
    aliases = {}
    for label, path in zip("ABC", shuffled):
        aliases[label] = path.stem
        content.append({"type": "text", "text": f"照片 {label}"})
        content.append({"type": "image_url", "image_url": {"url": _image_uri(path)}})
    schema = {
        "type": "object",
        "properties": {
            "selected_label": {"type": "string", "enum": list(aliases)},
            "reason": {"type": "string"},
        },
        "required": ["selected_label", "reason"],
        "additionalProperties": False,
    }
    payload = {
        "model": QWEN_ALIAS,
        "messages": [
            {"role": "system", "content": "你是摄影选片助手。只依据提供的照片判断。"},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "seed": REVIEW_SEED,
        "max_tokens": 128,
        "stream": False,
        "response_format": {"type": "json_schema", "schema": schema},
    }
    return payload, aliases


def _result(status: str, image_id: str | None, reason: str = "", error: str | None = None) -> dict:
    return {
        "selected_image_id": image_id,
        "reason": reason,
        "status": status,
        "confidence": None,
        "error": error,
    }


class LocalQwenReview:
    """One optional llama.cpp subprocess, shared across a sequence of review calls."""

    def __init__(
        self, *, log_path: Path | None = None, timeout: float = 45, startup_timeout: float = 75,
    ) -> None:
        executable = "llama-server.exe" if os.name == "nt" else "llama-server"
        default_server = PROJECT_ROOT / ".run" / "llama" / executable
        self.server = Path(os.environ.get("SMARTPHOTO_LLAMA_SERVER", str(default_server))).resolve()
        default_weights = PROJECT_ROOT / "models" / "vlm"
        self.weights = Path(os.environ.get("SMARTPHOTO_VLM_MODEL_DIR", str(default_weights))).resolve()
        self.log_path = log_path
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.process = None
        self.requests_sent = 0
        self._opener = build_opener(ProxyHandler({}))
        self._url = ""
        self._startup_error = None
        self._api_key = secrets.token_urlsafe(24)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def _start(self) -> None:
        if self._startup_error is not None:
            raise RuntimeError(self._startup_error)
        if self.process is not None and self.process.poll() is None:
            return
        try:
            self._launch()
        except (OSError, RuntimeError) as exc:
            self.close()
            self._startup_error = str(exc)
            raise

    def _launch(self) -> None:
        for path in (self.server, self.weights / QWEN_LANGUAGE_FILE, self.weights / QWEN_VISION_FILE):
            if not path.is_file():
                raise FileNotFoundError(f"Local Qwen runtime file missing: {path.name}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self._url = f"http://127.0.0.1:{port}"
        command = [
            str(self.server), "--host", "127.0.0.1", "--port", str(port),
            "--model", QWEN_LANGUAGE_FILE, "--mmproj", QWEN_VISION_FILE,
            "--alias", QWEN_ALIAS, "--ctx-size", "4096", "--parallel", "1",
            "--threads", "8", "--n-gpu-layers", "0", "--no-ui",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        environment = dict(os.environ, LLAMA_API_KEY=self._api_key)
        output = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            output = self.log_path.open("wb")
        try:
            self.process = subprocess.Popen(
                command, cwd=self.weights, stdout=output if output is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT, creationflags=flags, env=environment,
            )
        finally:
            if output is not None:
                output.close()
        deadline = monotonic() + self.startup_timeout
        while monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"Local Qwen process exited during startup ({self.process.returncode})")
            try:
                with self._opener.open(self._url + "/health", timeout=1) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError):
                sleep(0.25)
        raise TimeoutError(f"Local Qwen startup timed out after {self.startup_timeout:g}s")

    def complete(self, payload: dict) -> str:
        self._start()
        request = Request(
            self._url + "/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
            method="POST",
        )
        self.requests_sent += 1
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                response_data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Local Qwen HTTP status {exc.code}") from exc
        try:
            return response_data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Qwen returned no review text") from exc


def review_candidates(
    image_paths: Iterable[str | Path], *, complete: Callable[[dict], str] | None = None,
    order_seed: int = REVIEW_SEED,
) -> dict:
    """Return a full A image ID, or the first-ranked ID on a review failure."""
    candidates = {}
    for value in image_paths:
        path = Path(value)
        candidates.setdefault(path.stem, path)
        if len(candidates) == REVIEW_LIMIT:
            break
    paths = list(candidates.values())
    if not paths or not paths[0].is_file():
        return _result("error", None, error="No accessible baseline candidate")
    first = paths[0].stem
    if len(paths) == 1:
        return _result("skipped", first, "只有一张有效候选。")
    random.Random(order_seed).shuffle(paths)
    try:
        payload, aliases = _review_payload(paths)
        if complete is None:
            with LocalQwenReview() as reviewer:
                reply = reviewer.complete(payload)
        else:
            reply = complete(payload)
        selection = json.loads(reply)
        if not isinstance(selection, dict):
            raise ValueError("Expected a review JSON object")
        label = selection.get("selected_label")
        reason = selection.get("reason")
        if not isinstance(label, str) or label not in aliases:
            raise ValueError("Review selected an unknown candidate label")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Review returned an empty reason")
        return _result("success", aliases[label], reason.strip())
    except (OSError, RuntimeError, TypeError, ValueError, Image.DecompressionBombError) as exc:
        return _result("fallback", first, "复核未完成，保留基础排序第一名。", str(exc))
