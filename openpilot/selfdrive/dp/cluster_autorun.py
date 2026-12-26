#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from openpilot.selfdrive.dp.cluster.cluster_config import CLUSTER_DISPLAY_MODE_PARAM, CLUSTER_DISPLAY_PRODUCT_IDS

CLUSTER_DIR = Path(__file__).resolve().parent / "cluster"
# Like CarrotPilot, render on the Adreno GPU through comma-deps-raylib's DRM "comma"
# backend. In USB output mode the HUD only draws into render textures and never calls
# end_drawing()/SwapScreenBuffer, and the backend defers its modeset to the first swap,
# so it never takes the panel away from the openpilot UI. There is no CPU fallback:
# Mesa llvmpipe only reaches ~1-2 FPS on device, which is unusable.
RAYLIB_BACKEND = "comma"
DEFAULT_LOG_PATH = "/tmp/cluster.log"
LOG_MAX_BYTES = 5 * 1024 * 1024
RESTART_DELAY_S = 5.0
DEFAULT_FPS = "20"
STARTUP_TIMEOUT_S = 90.0
HEARTBEAT_TIMEOUT_S = 30.0
DPEGPU_RAYLIB_SHA256 = "7c6b2d4a016fdfb232559d2b505032e32f94dbe3813a48080b6d81c5b42ffa13"
RAYLIB_WHEEL = CLUSTER_DIR / ".vendor" / "raylib_wheel" / "raylib-6.0.0.0-py3-none-any.whl"
RAYLIB_CACHE = Path("/data/cluster_raylib/6.0.0.0")
USB_SYSFS_ROOT = Path("/sys/bus/usb/devices")


def grant_turzx_usb_permissions(product_id: int) -> bool:
    found = False
    for device in USB_SYSFS_ROOT.glob("*"):
        try:
            vendor = device.joinpath("idVendor").read_text(encoding="ascii").strip()
            product = device.joinpath("idProduct").read_text(encoding="ascii").strip()
            if vendor.lower() != "1cbe" or int(product, 16) != product_id:
                continue
            found = True
            bus = int(device.joinpath("busnum").read_text(encoding="ascii").strip())
            address = int(device.joinpath("devnum").read_text(encoding="ascii").strip())
            node = f"/dev/bus/usb/{bus:03d}/{address:03d}"
            subprocess.run(["sudo", "chmod", "666", node], check=True, timeout=5)
        except (OSError, ValueError, subprocess.SubprocessError):
            if found:
                return False
    return True


def prepare_dpegpu_raylib() -> Path | None:
    if not Path("/AGNOS").exists() or not RAYLIB_WHEEL.is_file():
        return None
    wheel_hash = hashlib.sha256(RAYLIB_WHEEL.read_bytes()).hexdigest()
    if wheel_hash != DPEGPU_RAYLIB_SHA256:
        raise RuntimeError(f"dpegpu raylib wheel hash mismatch: {wheel_hash}")

    marker = RAYLIB_CACHE / ".complete"
    if marker.is_file() and marker.read_text(encoding="ascii") == wheel_hash:
        return RAYLIB_CACHE

    RAYLIB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".raylib-", dir=RAYLIB_CACHE.parent))
    try:
        with zipfile.ZipFile(RAYLIB_WHEEL) as wheel:
            for member in wheel.infolist():
                destination = (temp_dir / member.filename).resolve()
                if temp_dir.resolve() not in destination.parents:
                    raise RuntimeError(f"invalid raylib wheel member: {member.filename}")
            wheel.extractall(temp_dir)
        (temp_dir / ".complete").write_text(wheel_hash, encoding="ascii")
        shutil.rmtree(RAYLIB_CACHE, ignore_errors=True)
        temp_dir.replace(RAYLIB_CACHE)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return RAYLIB_CACHE


def cluster_env() -> dict[str, str]:
    env = os.environ.copy()
    env["RAYLIB_BACKEND"] = RAYLIB_BACKEND
    raylib_path = prepare_dpegpu_raylib()
    if raylib_path is not None:
        env["PYTHONPATH"] = os.pathsep.join(
            path for path in (str(raylib_path), env.get("PYTHONPATH", "")) if path
        )
    return env


def cluster_fps() -> str:
    # Keep the autorun HUD at the same 20 FPS as the renderer/encoder defaults.
    return os.environ.get("CLUSTER_FPS", "").strip() or DEFAULT_FPS


def cluster_cmd(product_id: int) -> list[str]:
    if product_id not in CLUSTER_DISPLAY_PRODUCT_IDS.values():
        raise ValueError(f"Unsupported cluster USB product ID: {product_id:#06x}")
    return [
        sys.executable,
        str(CLUSTER_DIR / "main.py"),
        "--input",
        "live",
        "--output",
        "usb",
        "--usb-product-id",
        hex(product_id),
        "--fps",
        cluster_fps(),
        "--theme",
        "auto",
    ]


def _open_log():
    log_path = os.environ.get("CLUSTER_LOG_PATH", "").strip() or DEFAULT_LOG_PATH
    path = Path(log_path)
    try:
        if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
            path.replace(path.with_name(path.name + ".1"))
        return path.open("a", buffering=1)
    except OSError as exc:
        print(f"Unable to open cluster log {path}: {exc}", file=sys.stderr, flush=True)
        return None


def _log(log_file, message: str) -> None:
    line = f"[cluster_autorun {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, file=log_file or sys.stderr, flush=True)


def stop_child(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)


def heartbeat_expired(path: Path, started: float, now: float) -> bool:
    try:
        last_progress = float(path.read_text(encoding="ascii"))
    except FileNotFoundError:
        return now - started >= STARTUP_TIMEOUT_S
    except ValueError:
        return now - started >= STARTUP_TIMEOUT_S
    return now - max(started, last_progress) >= HEARTBEAT_TIMEOUT_S


def main() -> None:
    from openpilot.common.params import Params

    params = Params()

    def selected_product_id() -> int | None:
        return CLUSTER_DISPLAY_PRODUCT_IDS.get(
            int(params.get(CLUSTER_DISPLAY_MODE_PARAM, return_default=True) or 0)
        )

    # sunnypilot's manager never restarts a PythonProcess that exited, so supervise
    # the cluster here: restart on crash (e.g. screen not enumerated yet at boot).
    log_file = _open_log()
    env = cluster_env()
    child: subprocess.Popen | None = None
    stopping = False

    def _stop(signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    _log(log_file, f"starting cluster HUD with live openpilot data (raylib backend={env.get('RAYLIB_BACKEND')})")
    try:
        with tempfile.TemporaryDirectory(prefix="cluster-supervisor-") as temp_dir:
            heartbeat = Path(temp_dir) / "heartbeat"
            env["CLUSTER_HEARTBEAT_PATH"] = str(heartbeat)
            while not stopping:
                product_id = selected_product_id()
                if product_id is None:
                    time.sleep(0.5)
                    continue
                heartbeat.unlink(missing_ok=True)
                _log(log_file, f"starting selected USB display pid={product_id:#06x}")
                if not grant_turzx_usb_permissions(product_id):
                    _log(log_file, "unable to grant TURZX USB permissions; child will retry")
                child = subprocess.Popen(cluster_cmd(product_id), env=env, stdout=log_file, stderr=subprocess.STDOUT)
                started = time.monotonic()
                while not stopping and child.poll() is None:
                    if selected_product_id() != product_id:
                        _log(log_file, "display mode changed; stopping current HUD")
                        break
                    if heartbeat_expired(heartbeat, started, time.monotonic()):
                        _log(log_file, "HUD progress timed out; terminating and restarting")
                        break
                    if log_file is not None and os.fstat(log_file.fileno()).st_size > LOG_MAX_BYTES:
                        log_file.seek(0)
                        log_file.truncate()
                        _log(log_file, "log size limit reached; older output discarded")
                    time.sleep(0.5)
                stop_child(child)
                if stopping:
                    break
                _log(log_file, f"cluster exited with code {child.returncode}, restarting in {RESTART_DELAY_S:.0f}s")
                deadline = time.monotonic() + RESTART_DELAY_S
                while not stopping and selected_product_id() == product_id and time.monotonic() < deadline:
                    time.sleep(0.2)
    finally:
        if child is not None:
            stop_child(child)
        _log(log_file, "stopped")
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    main()
