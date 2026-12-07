import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer


def load_handlers():
  source = Path(__file__).resolve().parents[1] / "serverd.py"
  tree = ast.parse(source.read_text(encoding="utf-8"))
  names = {"api_handler", "get_opview_experimental_mode_api", "reject_opview_control_api"}
  tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
  from functools import wraps
  namespace = {"web": web, "wraps": wraps, "logger": logging.getLogger("dashy")}
  exec(compile(tree, str(source), "exec"), namespace)
  return SimpleNamespace(**namespace)


def test_experimental_status_and_rejected_controls(mocker):
  async def check():
    handlers = load_handlers()
    params = mocker.Mock()
    values = {"ExperimentalMode": True, "ExperimentalModeConfirmed": True}
    params.get_bool.side_effect = values.__getitem__
    cache = SimpleNamespace(params=params, get_car_params=lambda: {"openpilot_longitudinal_control": True})
    app = web.Application()
    app["cache"] = cache
    app.router.add_get("/api/experimental_mode", handlers.get_opview_experimental_mode_api)
    app.router.add_post("/api/experimental_mode", handlers.reject_opview_control_api)
    app.router.add_post("/api/auto_hold", handlers.reject_opview_control_api)
    async with TestClient(TestServer(app)) as client:
      response = await client.get("/api/experimental_mode")
      assert await response.json() == {"experimental_mode": True, "available": True, "long_control": True, "reason": ""}
      values["ExperimentalModeConfirmed"] = False
      response = await client.get("/api/experimental_mode")
      assert (await response.json())["available"] is False
      for path, body in (("/api/experimental_mode", {"enabled": False}), ("/api/auto_hold", {"paused": True})):
        response = await client.post(path, json=body)
        assert response.status == 409
        assert "not supported" in (await response.json())["error"]
      params.put.assert_not_called()
      params.put_bool.assert_not_called()
  asyncio.run(check())
