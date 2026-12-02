"""Prepare the source handoff using Python 3.10 x64 on Windows or arm64 on macOS."""

import argparse
import hashlib
import http.client
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
NIMA = "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/"
QWEN = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/"
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b12774/"
WEIGHTS = (
    (NIMA, "models/aesthetics/NIMA_InceptionV2_ava-b0c77c00.pth", 218027161,
     "b0c77c00c789565be8e6af96c1641bbad716c1592bff1cdc749c6006b95bd34e"),
    (QWEN, "models/vlm/Qwen3VL-2B-Instruct-Q4_K_M.gguf", 1107409952,
     "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"),
    (QWEN, "models/vlm/mmproj-Qwen3VL-2B-Instruct-F16.gguf", 819394848,
     "c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5"),
)
RUNTIMES = {
    ("Windows", "amd64"): ("llama-b12774-bin-win-cpu-x64.zip", 25288075,
                           "44b70b20f3374eec3d16a002beceefef33cc3565678caeb3eea5f6cacba61836"),
    ("Darwin", "arm64"): ("llama-b12774-bin-macos-arm64.tar.gz", 16889601,
                         "70311c4751ed3221e63f47769327dd088d7400f76dcfb81c66ec843db165814d"),
}


def _matches(path: Path, size: int, sha256: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest() == sha256


def _download(url: str, destination: Path, size: int, sha256: str) -> None:
    if _matches(destination, size, sha256):
        print(f"已校验 {destination.name}", flush=True)
        return
    if destination.exists():
        raise ValueError(f"{destination} 校验不符。请移走该文件后重试。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, 5):
        if _matches(partial, size, sha256):
            partial.replace(destination)
            print(f"已下载并校验 {destination.name}", flush=True)
            return
        start = partial.stat().st_size if partial.is_file() and partial.stat().st_size < size else 0
        headers = {"User-Agent": "SmartPhotoSelection-C-handoff"}
        if start:
            headers["Range"] = f"bytes={start}-"
        # A fresh query avoids reusing an expired redirect to a large file.
        target_url = url + f"?download=true&attempt={time.time_ns()}"
        print(f"{destination.name}，第 {attempt} 次连接，已保存 {start // 1000000} MB", flush=True)
        try:
            with urlopen(Request(target_url, headers=headers), timeout=45) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status == 206 and not content_range.startswith(f"bytes {start}-"):
                    raise OSError(f"下载返回了意外的字节范围 {content_range}")
                append = start > 0 and response.status == 206
                with partial.open("ab" if append else "wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
        except (OSError, URLError, http.client.HTTPException) as exc:
            print(f"连接中断，保留已下载内容。{exc}", flush=True)
    if _matches(partial, size, sha256):
        partial.replace(destination)
        print(f"已下载并校验 {destination.name}", flush=True)
        return
    raise OSError(f"{destination.name} 未通过大小或 SHA-256 校验。可再次运行续传。")


def _prepare_venv(system: str) -> None:
    directory = ROOT / ".venv"
    interpreter = directory / ("Scripts/python.exe" if system == "Windows" else "bin/python")
    if not interpreter.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True, cwd=ROOT)
    pip = [str(interpreter), "-m", "pip"]
    if system == "Windows":
        subprocess.run([
            *pip, "install", "torch==2.9.1", "torchvision==0.24.1",
            "--index-url", "https://download.pytorch.org/whl/cpu",
        ], check=True, cwd=ROOT)
    subprocess.run([*pip, "install", "-r", "requirements.txt"], check=True, cwd=ROOT)
    subprocess.run([*pip, "check"], check=True, cwd=ROOT)


def _prepare_llama(system: str, runtime: tuple[str, int, str]) -> None:
    filename, size, sha256 = runtime
    program = "llama-server.exe" if system == "Windows" else "llama-server"
    runtime_dir = ROOT / ".run" / "llama"
    if (runtime_dir / program).is_file():
        return
    archive = ROOT / ".run" / "downloads" / filename
    _download(LLAMA + filename, archive, size, sha256)
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix="llama-") as stage:
        # This archive is an official release pinned to the checksum above.
        shutil.unpack_archive(archive, stage)
        found = next(Path(stage).rglob(program), None)
        if found is None:
            raise ValueError(f"{filename} 内缺少 {program}")
        if runtime_dir.exists() and any(runtime_dir.iterdir()):
            raise ValueError(f"{runtime_dir} 已包含文件，请将旧运行包移到其他目录再执行安装。")
        original_parent = found.parent.relative_to(stage)
        shutil.copytree(stage, runtime_dir, symlinks=system == "Darwin", dirs_exist_ok=True)
        if original_parent != Path("."):
            (runtime_dir / program).symlink_to(original_parent / program)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-review", action="store_true", help="Install NIMA only.")
    parser.add_argument("--assets-only", action="store_true", help="Prepare assets in an existing compatible setup.")
    args = parser.parse_args()
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows" and machine == "x86_64":
        machine = "amd64"
    if sys.version_info[:2] != (3, 10) or (system, machine) not in RUNTIMES:
        parser.error("请使用 Windows x64 或 Apple Silicon 原生 arm64 的 Python 3.10。")
    if not args.assets_only:
        _prepare_venv(system)
    for base, relative_path, size, sha256 in (WEIGHTS[:1] if args.without_review else WEIGHTS):
        destination = ROOT / relative_path
        _download(base + destination.name, destination, size, sha256)
    if not args.without_review:
        _prepare_llama(system, RUNTIMES[system, machine])
    print("准备完成。请按包内《先读我》运行自检。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
