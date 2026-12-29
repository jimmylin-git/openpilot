import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[3]


def load_handlers(monkeypatch, bundles, active):
  path = ROOT / "dragonpilot/dashy/dashy_server/handlers.py"
  tree = ast.parse(path.read_text(encoding="utf-8"))
  functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in {"get_egpu_model_list_api", "select_egpu_model_api"}]
  decorators = []
  for function in functions:
    function.decorator_list = decorators
  namespace = {
    "HTTPError": type("HTTPError", (Exception,), {"__init__": lambda self, status, reason: (
      setattr(self, "status", status), setattr(self, "reason", reason), Exception.__init__(self, reason)
    )[-1]}),
    "json_response": lambda value, status=200: (status, value),
    "available_bundles": lambda params: bundles,
    "get_active_bundle": lambda params: active,
    "bundle_for_sha256": lambda sha, params=None: next((b for b in bundles if b.get("sha256") == sha), None),
    "P_DOWNLOAD_REF": "dp_egpu_download_ref",
  }
  exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
  return namespace


def request(params, data=None):
  cache = SimpleNamespace(params=params, invalidate=Mock())
  return SimpleNamespace(app={"cache": cache}, json=lambda: data or {})


def test_lists_cached_models_and_marks_active():
  bundles = [
    {"sha256": "new", "ref": "new", "display_name": "cached new", "short_name": "new",
     "downloaded": True, "compiled": True},
    {"sha256": "old", "ref": "old", "display_name": "cached old", "short_name": "old",
     "downloaded": True, "compiled": True},
    {"ref": "catalog-only", "display_name": "not downloaded", "short_name": "catalog-only",
     "downloaded": False, "compiled": False},
  ]
  handlers = load_handlers(None, bundles, {"sha256": "old"})
  status, body = handlers["get_egpu_model_list_api"](request(Mock()))
  assert status == 200
  assert body["selected_sha256"] == "old"
  assert [model["active"] for model in body["models"]] == [False, True, False]
  assert body["models"][2]["sha256"] == ""
  assert body["models"][2]["ref"] == "catalog-only"


def test_selection_rejects_onroad_and_unknown_model():
  bundles = [{"sha256": "known", "display_name": "cached known", "short_name": "known"}]
  params = Mock()
  params.get_bool.return_value = False
  handlers = load_handlers(None, bundles, None)
  with pytest.raises(Exception) as exc:
    handlers["select_egpu_model_api"](request(params, {"sha256": "known"}))
  assert exc.value.status == 409
  params.get_bool.return_value = True
  with pytest.raises(Exception) as exc:
    handlers["select_egpu_model_api"](request(params, {"sha256": "missing"}))
  assert exc.value.status == 400


def test_selection_persists_valid_model_offroad():
  bundles = [{"sha256": "known", "ref": "ref", "display_name": "cached known", "short_name": "known"}]
  params = Mock()
  params.get_bool.return_value = True
  handlers = load_handlers(None, bundles, None)
  _, body = handlers["select_egpu_model_api"](request(params, {"sha256": "known"}))
  params.put.assert_called_once_with("dp_egpu_bundle", bundles[0], block=True)
  params.put_bool.assert_called_once_with("dp_egpu_failed", False, block=True)
  assert body["selected_sha256"] == "known"


def test_selection_queues_uncached_catalog_model_download():
  bundles = [{"sha256": "known", "ref": "ref"*14, "display_name": "catalog model",
              "short_name": "model", "downloaded": False, "compiled": False}]
  params = Mock()
  params.get_bool.return_value = True
  handlers = load_handlers(None, bundles, None)
  _, body = handlers["select_egpu_model_api"](request(params, {"sha256": "known"}))
  params.put.assert_called_once_with("dp_egpu_download_ref", bundles[0]["ref"], block=True)
  assert body["downloading"] is True


def test_selection_queues_catalog_model_without_sha256_by_ref():
  bundles = [{"ref": "ref"*14, "display_name": "catalog model",
              "short_name": "model", "downloaded": False, "compiled": False}]
  params = Mock()
  params.get_bool.return_value = True
  handlers = load_handlers(None, bundles, None)
  _, body = handlers["select_egpu_model_api"](request(params, {"ref": bundles[0]["ref"]}))
  params.put.assert_called_once_with("dp_egpu_download_ref", bundles[0]["ref"], block=True)
  assert body["selected_sha256"] == ""
  assert body["downloading"] is True


def test_web_ui_exposes_cached_egpu_model_selector():
  script = (ROOT / "dragonpilot/dashy/web/dist/js/app.js").read_text(encoding="utf-8")
  for collided_name in ("Kt", "Zt", "Qt"):
    assert f"function {collided_name}(" not in script
  assert 'c("/api/egpu/models")' in script
  assert 'd("/api/egpu/models/select",{sha256:g,ref:g})' in script
  assert "getEgpuModels:Y" in script and "selectEgpuModel:X" in script
  assert '{sha256:g,ref:g}' in script
  assert 'f.sha256||f.ref' in script
  assert "[Download]" in script and "[Compile]" in script
  assert "Select eGPU Driving Model" in script
  assert "await ZtModels(u,!0)" in script
  assert '${t("egpu","cpu","eGPU")}' in script
  assert 'case"egpu":await this._loadEgpuTab()' in script
  assert 'eGPU BIG MODEL' in script


def test_native_settings_has_dedicated_egpu_panel():
  settings = (ROOT / "openpilot/selfdrive/ui/layouts/settings/settings.py").read_text(encoding="utf-8")
  egpu = (ROOT / "dragonpilot/selfdrive/ui/layouts/settings/egpu.py").read_text(encoding="utf-8")
  assert "PanelType.EGPU" in settings and "EgpuLayout()" in settings
  for action in ("_open_model_dialog", "_open_delete_dialog", "_refresh", "_cancel", "_clear_cache"):
    assert action in egpu
