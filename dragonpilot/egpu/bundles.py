"""eGPU catalog, ONNX pointer, compiled cache and one-way fallback routing."""
import os
import time
from pathlib import Path

from openpilot.common.params import Params
from dragonpilot.egpu.constants import (
  P_ENABLED, P_PRESENT, P_ACTIVE_BUNDLE, P_POINTERS, P_FAILED, CAMERA_CONFIGS, CACHE_TAG,
  DEFAULT_BUNDLE, DEFAULT_REF, LAT2V2_BUNDLE, JETLINK_CATALOG_PARAM, JETLINK_POINTERS_PARAM, KNOWN_POINTERS,
  model_root, model_pkl_name, warp_pkl_name, onnx_path,
)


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


def parse_bundle(bundle: dict, source: str = "") -> dict | None:
  ref = bundle.get("ref")
  if not isinstance(ref, str) or len(ref) != 40 or bundle.get("is_big") is False:
    return None
  overrides = {str(k): str(v) for k, v in (bundle.get("overrides") or {}).items()}
  return {
    "ref": ref,
    "short_name": str(bundle.get("short_name") or ref[:8]),
    "display_name": str(bundle.get("display_name") or ref[:10]),
    "index": int(bundle.get("index", 0)),
    "generation": int(bundle.get("generation", 11)),
    "overrides": overrides,
    "plain_url": str(bundle.get("plain_url") or ""),
    "source": source,
  }


def catalog_bundles(params: Params) -> list[dict]:
  try:
    catalog = params.get(JETLINK_CATALOG_PARAM)
  except Exception:
    catalog = None
  raw = [LAT2V2_BUNDLE]
  if isinstance(catalog, dict):
    raw += catalog.get("bundles", [])
  else:
    raw += [DEFAULT_BUNDLE]
  bundles = []
  for item in raw or [DEFAULT_BUNDLE]:
    if isinstance(item, dict) and (bundle := parse_bundle(item, "catalog")) is not None:
      bundles.append(bundle)
  return sorted(bundles, key=lambda b: (b["index"], b["display_name"]), reverse=True)


def pointer_for(params: Params, ref: str) -> dict | None:
  catalog = params.get(JETLINK_CATALOG_PARAM)
  if isinstance(catalog, dict):
    pin = (catalog.get("pointers") or {}).get(ref)
    if isinstance(pin, dict) and pin.get("oid") and pin.get("size"):
      return {"oid": str(pin["oid"]), "size": int(pin["size"])}
  for key in (P_POINTERS, JETLINK_POINTERS_PARAM):
    try:
      cache = params.get(key)
    except Exception:
      cache = None
    if isinstance(cache, dict) and isinstance(pointer := cache.get(ref), dict) and pointer.get("oid") and pointer.get("size"):
      return {"oid": str(pointer["oid"]), "size": int(pointer["size"])}
  return dict(KNOWN_POINTERS[ref]) if ref in KNOWN_POINTERS else None


def onnx_present(pointer: dict | None) -> bool:
  if not pointer:
    return False
  try:
    return onnx_path(pointer["oid"]).stat().st_size == int(pointer["size"])
  except (OSError, TypeError, ValueError):
    return False


def find_bundle(bundles: list[dict], ref: str) -> dict | None:
  found = next((bundle for bundle in bundles if bundle["ref"] == ref), None)
  return found or (parse_bundle(DEFAULT_BUNDLE, "default") if ref == DEFAULT_REF else None)


def cached_bundles(params: Params | None = None, root: str | Path | None = None) -> list[dict]:
  params = params or Params()
  root = Path(root) if root is not None else Path(model_root())
  models = sorted(root.glob(f"model_*_{CACHE_TAG}.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
  bundles: list[dict] = []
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
    if not active_ready(bundle, root=str(root)):
      continue
    pointer_sha = bundle["sha256"]
    matched = next(
      (catalog for catalog in catalog_bundles(params)
       if (pointer := pointer_for(params, catalog["ref"])) and pointer["oid"].startswith(pointer_sha)),
      None,
    )
    bundles.append({**matched, "sha256": pointer_sha, "source": "cache"} if matched else bundle)
  return bundles


def select_cached_bundle(params: Params | None = None, root: str | Path | None = None) -> dict | None:
  bundles = cached_bundles(params, root)
  return bundles[0] if bundles else None


def bundle_for_sha256(sha256: str, params: Params | None = None, root: str | Path | None = None) -> dict | None:
  return next((bundle for bundle in cached_bundles(params, root) if bundle["sha256"] == sha256), None)


def available_bundles(params: Params) -> list[dict]:
  rows = {bundle["ref"]: {**bundle, "downloaded": False, "compiled": False}
          for bundle in catalog_bundles(params)}
  for cached in cached_bundles(params):
    existing = rows.get(cached["ref"], {})
    rows[cached["ref"]] = {**existing, **cached, "downloaded": True, "compiled": True}
  for bundle in rows.values():
    pointer = pointer_for(params, bundle["ref"])
    if pointer:
      bundle["sha256"] = pointer["oid"]
      bundle["downloaded"] = onnx_present(pointer)
      bundle["compiled"] = model_compiled(pointer["oid"])
  return sorted(rows.values(), key=lambda b: (b.get("index", 0), b.get("display_name", "")), reverse=True)


def cached_ready_bundle(params: Params) -> dict | None:
  current = get_active_bundle(params)
  if active_ready(current):
    return current
  bundle = select_cached_bundle(params)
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
  from dragonpilot.egpu.usb import egpu_present
  present = egpu_present()
  if params.get_bool(P_PRESENT) != present:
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
    self._attempts = 0
    self._failed_at: float | None = None

  @staticmethod
  def retry_delay() -> float:
    return 15.0

  def update(self, started: bool, params: Params) -> bool:
    if not started:
      self._latched = None
      self._attempts = 0
      self._failed_at = None
      return False
    if self._latched is None:
      if self._failed_at is not None:
        if time.monotonic() - self._failed_at < self.retry_delay():
          return False
        params.put_bool(P_FAILED, False, block=True)
        self._failed_at = None
      self._latched = egpu_should_drive(params)
      if self._latched:
        self._attempts += 1
    elif self._latched and params.get_bool(P_FAILED):
      self._latched = False
      if self._attempts < 2:
        self._failed_at = time.monotonic()
        self._latched = None
    return self._latched


EGPU_ROUTE = EgpuRoute()
