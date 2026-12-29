import ast
import os
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[3]


def load_cache_selector():
  path = ROOT / "dragonpilot/egpu/bundles.py"
  tree = ast.parse(path.read_text(encoding="utf-8"))
  names = {"cached_bundles", "select_cached_bundle", "bundle_for_sha256", "active_ready", "catalog_bundles", "pointer_for"}
  definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
  namespace = {
    "Path": Path,
    "Params": lambda: SimpleNamespace(get=lambda key: None),
    "CACHE_TAG": "tg9cd40014v1",
    "P_ACTIVE_BUNDLE": "bundle",
    "JETLINK_CATALOG_PARAM": "catalog",
    "P_POINTERS": "pointers",
    "JETLINK_POINTERS_PARAM": "jetlink_pointers",
    "DEFAULT_BUNDLE": {"ref": "0"*40},
    "KNOWN_POINTERS": {},
    "model_root": lambda: "/unused",
    "warps_present": lambda root=None: all(
      Path(root, name).is_file() for name in (
        "warp_1928x1208_512x256_tg9cd40014v1.pkl",
        "warp_1344x760_512x256_tg9cd40014v1.pkl",
      )
    ),
    "warp_pkl_name": lambda w, h: f"warp_{w}x{h}_512x256_tg9cd40014v1.pkl",
    "model_pkl_name": lambda sha: f"model_{sha}_tg9cd40014v1.pkl",
    "model_compiled": lambda sha, root=None: Path(root or "/unused", f"model_{sha}_tg9cd40014v1.pkl").is_file(),
  }
  future = ast.parse("from __future__ import annotations").body
  exec(compile(ast.Module(body=[*future, *definitions], type_ignores=[]), str(path), "exec"), namespace)
  namespace["catalog_bundles"] = lambda params=None: []
  namespace["pointer_for"] = lambda params, ref: None
  return namespace


def _touch(path: Path, size: int, mtime: int) -> None:
  path.write_bytes(b"x" * size)
  os.utime(path, (mtime, mtime))


def test_selects_newest_complete_cached_model(tmp_path):
  for w, h in ((1928, 1208), (1344, 760)):
    _touch(tmp_path / f"warp_{w}x{h}_512x256_tg9cd40014v1.pkl", 1, 1)
  old = "404a18cfd86d2963"
  latest = "d7767e9228fd795b"
  _touch(tmp_path / f"model_{old}_tg9cd40014v1.pkl", 1, 10)
  _touch(tmp_path / f"model_{latest}_tg9cd40014v1.pkl", 1, 20)
  bundle = load_cache_selector()["select_cached_bundle"](root=tmp_path)
  assert bundle["sha256"] == latest
  assert bundle["source"] == "cache"


def test_incomplete_cache_is_not_selected(tmp_path):
  _touch(tmp_path / "model_d7767e9228fd795b_tg9cd40014v1.pkl", 1, 20)
  assert load_cache_selector()["select_cached_bundle"](root=tmp_path) is None


def test_lists_and_selects_specific_cached_model(tmp_path):
  for w, h in ((1928, 1208), (1344, 760)):
    _touch(tmp_path / f"warp_{w}x{h}_512x256_tg9cd40014v1.pkl", 1, 1)
  first = "404a18cfd86d2963"
  second = "d7767e9228fd795b"
  _touch(tmp_path / f"model_{first}_tg9cd40014v1.pkl", 1, 10)
  _touch(tmp_path / f"model_{second}_tg9cd40014v1.pkl", 1, 20)
  ns = load_cache_selector()
  assert [bundle["sha256"] for bundle in ns["cached_bundles"](root=tmp_path)] == [second, first]
  assert ns["bundle_for_sha256"](first, root=tmp_path)["sha256"] == first
  assert ns["bundle_for_sha256"]("missing", root=tmp_path) is None


def test_catalog_refresh_does_not_resolve_every_model_pointer():
  tree = ast.parse((ROOT / "dragonpilot/egpu/manager.py").read_text(encoding="utf-8"))
  method = next(node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "fetch_catalog")
  calls = [ast.unparse(node.func) for node in ast.walk(method) if isinstance(node, ast.Call)]
  assert "fetch_pointer" not in calls


def test_manager_uses_device_state_instead_of_removed_is_onroad_param():
  source = (ROOT / "dragonpilot/egpu/manager.py").read_text(encoding="utf-8")
  assert 'messaging.SubMaster(["modelV2", "deviceState"])' in source
  assert 'self.sm["deviceState"].started' in source
  assert 'get_bool("IsOnroad")' not in source


def test_modeld_loads_the_selected_compiled_egpu_bundle():
  source = (ROOT / "openpilot/selfdrive/modeld/helpers.py").read_text(encoding="utf-8")
  assert 'get_active_bundle(Params())' in source
  assert 'active_ready(bundle)' in source
  assert 'model_pkl_name(bundle["sha256"])' in source
  assert "big_driving_tinygrad.pkl" not in source


def test_crazy_catalog_includes_acm_nvidia_plain_model():
  constants = (ROOT / "dragonpilot/egpu/constants.py").read_text(encoding="utf-8")
  manager = (ROOT / "dragonpilot/egpu/manager.py").read_text(encoding="utf-8")
  compiler = (ROOT / "dragonpilot/egpu/compile.py").read_text(encoding="utf-8")
  assert 'LAT2V2_URL' in constants
  assert 'lat2v-2 (NVIDIA) = ETCW Driving' in constants
  assert 'get("plain_url")' in manager
  assert 'convert_plain_model_cmd' in compiler
  assert 'plain_model.is_plain(args.onnx)' in compiler
  assert 'from tinygrad.engine.realize import lower_and_compile' in compiler
  assert "from examples.openpilot.helpers import benchmark" not in compiler
  assert 'kwargs["output_buffers"]' in compiler
  assert 'load_pickle(f, out_of_band=True)' in compiler
  plain = (ROOT / "dragonpilot/egpu/plain_model.py").read_text(encoding="utf-8")
  assert '"f32": "float32"' in plain and '"u8": "uint8"' in plain
  assert 'entry["nbytes"] // dtype.itemsize, dtype' in plain
  assert "vars=(), globals=tuple(call[\"globals\"])" in plain
  assert "UOp.from_buffer(buffer)" in plain
  assert "CapturedJit(None, linear, names, input_info)" in plain
  assert '("device", "renderer", "arch", "interface", "indices")' in plain


def test_compile_disconnect_waits_and_retries():
  manager = (ROOT / "dragonpilot/egpu/manager.py").read_text(encoding="utf-8")
  usb = (ROOT / "dragonpilot/egpu/usb.py").read_text(encoding="utf-8")
  assert "class EgpuDisconnected" in manager
  assert "state=ST_WAITING_EGPU" in manager
  assert "USB_RETRY_DELAY_S" in manager
  assert "if not egpu_present():" in manager
  assert "if state == LTSSM_L0:" in usb


def test_crazy_follows_herizon_sunnypilot_only_catalog():
  manager = (ROOT / "dragonpilot/egpu/manager.py").read_text(encoding="utf-8")
  constants = (ROOT / "dragonpilot/egpu/constants.py").read_text(encoding="utf-8")
  assert "SUNNYPILOT_CATALOG_URL" in manager
  assert '"plain_url": url' in manager
  assert "catalog_bundles[existing[ref]]" in manager
  assert 'driving_models_chestnut_v28.json' in constants


def test_waiting_for_egpu_does_not_lock_compile_ui():
  handlers = (ROOT / "dragonpilot/dashy/dashy_server/handlers.py").read_text(encoding="utf-8")
  assert 'progress.get("state") != ST_WAITING_EGPU' in handlers
  assert "data.busy;" not in handlers
