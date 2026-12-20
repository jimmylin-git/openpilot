"""Cached eGPU model selection and one-way stock fallback routing."""
import os
from pathlib import Path

from openpilot.common.params import Params
from dragonpilot.egpu.constants import (P_ENABLED, P_PRESENT, P_ACTIVE_BUNDLE, P_FAILED,
                                        CAMERA_CONFIGS, CACHE_TAG, model_root, model_pkl_name, warp_pkl_name)


def warps_present(root: str | None = None) -> bool:
  root = root or model_root()
  return all(os.path.isfile(os.path.join(root, warp_pkl_name(w, h))) for w, h in CAMERA_CONFIGS)


def model_compiled(sha256: str | None, root: str | None = None) -> bool:
  if not sha256:
    return False
  return os.path.isfile(os.path.join(root or model_root(), model_pkl_name(sha256)))


def get_active_bundle(params: Params) -> dict | None:
  raw = params.get(P_ACTIVE_BUNDLE)
  if not isinstance(raw, dict) or not raw.get("ref") or not raw.get("sha256"):
    return None
  return raw


def cached_bundles(root: str | Path | None = None) -> list[dict]:
  root = Path(root) if root is not None else Path(model_root())
  models = sorted(root.glob(f"model_*_{CACHE_TAG}.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
  if not warps_present(str(root)):
    return []
  bundles = []
  for model in models:
    sha256 = model.name.removeprefix("model_").split("_", 1)[0]
    bundle = {
      "ref": sha256.ljust(40, "0"),
      "sha256": sha256,
      "short_name": sha256[:8],
      "display_name": f"cached {sha256[:8]}",
      "generation": 11,
      "overrides": {},
      "source": "cache",
    }
    if active_ready(bundle, root=str(root)):
      bundles.append(bundle)
  return bundles


def select_cached_bundle(root: str | Path | None = None) -> dict | None:
  bundles = cached_bundles(root)
  return bundles[0] if bundles else None


def bundle_for_sha256(sha256: str, root: str | Path | None = None) -> dict | None:
  return next((bundle for bundle in cached_bundles(root) if bundle["sha256"] == sha256), None)


def cached_ready_bundle(params: Params) -> dict | None:
  current = get_active_bundle(params)
  if active_ready(current):
    return current
  bundle = select_cached_bundle()
  if bundle is not None:
    params.put(P_ACTIVE_BUNDLE, bundle, block=True)
  return bundle


def active_ready(bundle: dict | None, root: str | Path | None = None) -> bool:
  root = str(root) if root is not None else None
  return bool(bundle) and model_compiled(bundle.get("sha256"), root) and warps_present(root)


def egpu_should_drive(params: Params) -> bool:
  """Whether the next drive should run modeld_egpu instead of the stock modeld."""
  if not params.get_bool(P_ENABLED) or params.get_bool(P_FAILED):
    return False
  if not params.get_bool(P_PRESENT):
    from dragonpilot.egpu.usb import egpu_present
    present = egpu_present()
    params.put_bool(P_PRESENT, present)
    if not present:
      return False
  return cached_ready_bundle(params) is not None


class EgpuRoute:
  """
  Latched routing for process_config. The decision is taken once per drive (first onroad tick) so a
  flaky USB link cannot bounce modeld <-> modeld_egpu mid-drive; the only mid-drive switch is
  big -> stock after modeld_egpu sets dp_egpu_failed. Equivalent to sunnypilot's one-way
  "big model unavailable until the next drive" fallback.
  """
  def __init__(self):
    self._latched: bool | None = None

  def update(self, started: bool, params: Params) -> bool:
    if not started:
      self._latched = None
      return False
    if self._latched is None:
      self._latched = egpu_should_drive(params)
    elif self._latched and params.get_bool(P_FAILED):
      self._latched = False
    return self._latched


EGPU_ROUTE = EgpuRoute()
