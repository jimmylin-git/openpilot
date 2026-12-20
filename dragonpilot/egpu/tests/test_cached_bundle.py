import ast
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def load_cache_selector():
  path = ROOT / "dragonpilot/egpu/bundles.py"
  tree = ast.parse(path.read_text(encoding="utf-8"))
  names = {"cached_bundles", "select_cached_bundle", "bundle_for_sha256", "active_ready"}
  definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
  namespace = {
    "Path": Path,
    "CACHE_TAG": "tg9cd40014v1",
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
  exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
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
  bundle = load_cache_selector()["select_cached_bundle"](tmp_path)
  assert bundle["sha256"] == latest
  assert bundle["source"] == "cache"


def test_incomplete_cache_is_not_selected(tmp_path):
  _touch(tmp_path / "model_d7767e9228fd795b_tg9cd40014v1.pkl", 1, 20)
  assert load_cache_selector()["select_cached_bundle"](tmp_path) is None


def test_lists_and_selects_specific_cached_model(tmp_path):
  for w, h in ((1928, 1208), (1344, 760)):
    _touch(tmp_path / f"warp_{w}x{h}_512x256_tg9cd40014v1.pkl", 1, 1)
  first = "404a18cfd86d2963"
  second = "d7767e9228fd795b"
  _touch(tmp_path / f"model_{first}_tg9cd40014v1.pkl", 1, 10)
  _touch(tmp_path / f"model_{second}_tg9cd40014v1.pkl", 1, 20)
  ns = load_cache_selector()
  assert [bundle["sha256"] for bundle in ns["cached_bundles"](tmp_path)] == [second, first]
  assert ns["bundle_for_sha256"](first, tmp_path)["sha256"] == first
  assert ns["bundle_for_sha256"]("missing", tmp_path) is None
