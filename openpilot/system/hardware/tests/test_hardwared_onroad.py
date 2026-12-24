import ast
from pathlib import Path
from types import SimpleNamespace


def load_harness_gate():
  root = Path(__file__).resolve().parents[4]
  tree = ast.parse((root / "openpilot/system/hardware/hardwared.py").read_text(encoding="utf-8"))
  function = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "panda_harness_allows_onroad")
  enum = SimpleNamespace(
    PandaType=SimpleNamespace(cuatro="cuatro", tres="tres"),
    HarnessStatus=SimpleNamespace(notConnected="notConnected"),
  )
  namespace = {"log": SimpleNamespace(PandaState=enum)}
  exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
               "<hardware onroad gate>", "exec"), namespace)
  return namespace["panda_harness_allows_onroad"]


def test_c4_bench_ignition_requires_connected_harness():
  gate = load_harness_gate()
  state = SimpleNamespace(
    pandaType="cuatro",
    harnessStatus="notConnected",
  )
  assert not gate([state])
  state.harnessStatus = "normal"
  assert gate([state])


def test_legacy_panda_keeps_existing_ignition_behavior():
  gate = load_harness_gate()
  state = SimpleNamespace(
    pandaType="tres",
    harnessStatus="notConnected",
  )
  assert gate([state])


def test_c4_power_off_visibility_follows_offroad_state():
  root = Path(__file__).resolve().parents[4]
  tree = ast.parse((root / "openpilot/selfdrive/ui/mici/layouts/settings/device/device_layout.py")
                   .read_text(encoding="utf-8"))
  calls = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Attribute)
    and node.func.attr == "set_visible"
    and ast.unparse(node.func.value) == "self._power_off_btn"
  ]
  assert len(calls) == 1
  assert ast.unparse(calls[0].args[0]).replace(" ", "") == "lambda:ui_state.is_offroad()"
