import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest


def make_screen(mode, pc=False, ready=True):
    root = Path(__file__).resolve().parents[5]
    tree = ast.parse((root / "openpilot/selfdrive/ui/ui_state.py").read_text(encoding="utf-8"))
    device = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Device")
    methods = [node for node in device.body if isinstance(node, ast.FunctionDef)
               and node.name in ("_update_wakefulness", "_ignition_state_ovrride")]
    state = SimpleNamespace(dp_ui_display_mode=mode, ignition=True, started=True, dp_ui_auto_brake_hold_active=True,
                            dp_ui_display_mode_cruise_available=False, dp_ui_display_mode_cruise_enabled=False,
                            chestnut_loading=False)
    app = SimpleNamespace(mouse_events=[])
    clock = SimpleNamespace(now=100.0)
    namespace = {"ui_state": state, "gui_app": app, "time": SimpleNamespace(monotonic=lambda: clock.now), "PC": pc}
    cls = ast.ClassDef(name="TestDevice", bases=[], keywords=[], body=methods, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "<display wake>", "exec"), namespace)
    screen = namespace["TestDevice"]()
    screen._display_mode_ready = ready
    screen._first_onroad_time = None
    screen._tr_display_mode = None
    screen._tr_touch_active = False
    screen._wake_pending = False
    screen._boot_grace_until = None
    screen._ignition = True
    screen._interaction_time = 160.0
    screen._prev_timed_out = False
    callbacks = []
    screen._interactive_timeout_callbacks = [lambda: callbacks.append("timeout")]
    screen._set_awake = lambda on: setattr(screen, "awake", on)
    screen._reset_interactive_timeout = lambda: setattr(screen, "_interaction_time", clock.now + 5)
    return screen, state, app, clock, callbacks


@pytest.mark.parametrize("mode", [0, 5, 6])
def test_boot_grace_keeps_display_on_before_starting_idle_timer(mode):
    screen, _state, _app, clock, callbacks = make_screen(mode)
    screen._boot_grace_until = clock.now + 30.0
    screen._interaction_time = clock.now - 10.0

    clock.now += 29.99
    screen._update_wakefulness()
    assert screen.awake
    assert callbacks == []

    clock.now += 0.01
    screen._update_wakefulness()
    assert screen._boot_grace_until is None
    assert screen._interaction_time == pytest.approx(clock.now + 5.0)
    assert screen.awake


@pytest.mark.parametrize("mode", [0, 5, 6])
def test_chestnut_loading_keeps_display_on_after_idle_timeout(mode):
    screen, state, _app, clock, callbacks = make_screen(mode)
    state.chestnut_loading = True
    state.ignition = False
    screen._interaction_time = clock.now - 1.0

    screen._update_wakefulness()

    assert screen.awake
    assert callbacks == []

    state.chestnut_loading = False
    screen._update_wakefulness()
    assert not screen.awake
    assert callbacks == ["timeout"]


def test_screen_power_waits_for_fresh_frame():
  root = Path(__file__).resolve().parents[5]
  tree = ast.parse((root / "openpilot/selfdrive/ui/ui_state.py").read_text(encoding="utf-8"))
  device = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Device")
  methods = [node for node in device.body if isinstance(node, ast.FunctionDef)
             and node.name in ("_set_awake", "notify_frame_rendered")]
  calls = []
  app = SimpleNamespace(set_should_render=lambda on: calls.append(("render", on)))
  hardware = SimpleNamespace(set_display_power=lambda on: calls.append(("power", on)))
  namespace = {"gui_app": app, "HARDWARE": hardware, "cloudlog": SimpleNamespace(debug=lambda _msg: None)}
  cls = ast.ClassDef(name="TestDevice", bases=[], keywords=[], body=methods, decorator_list=[])
  exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "<display power>", "exec"), namespace)
  screen = namespace["TestDevice"]()
  screen._awake = False
  screen._wake_pending = False

  screen._set_awake(True)
  assert calls == [("render", True)]
  screen.notify_frame_rendered()
  assert calls == [("render", True), ("power", True)]

  screen._set_awake(False)
  assert calls[-2:] == [("power", False), ("render", False)]


def test_render_yields_after_frame_commit():
  root = Path(__file__).resolve().parents[5]
  application_tree = ast.parse(
    (root / "openpilot/system/ui/lib/application.py").read_text(encoding="utf-8"))
  render = next(
    node for node in ast.walk(application_tree)
    if isinstance(node, ast.FunctionDef) and node.name == "render")
  end_drawing = max(
    node.lineno for node in ast.walk(render)
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "rl.end_drawing")
  yield_true = next(
    node for node in ast.walk(render)
    if isinstance(node, ast.Yield) and "True" in ast.unparse(node.value))
  assert end_drawing < yield_true.lineno

  ui_tree = ast.parse((root / "openpilot/selfdrive/ui/ui.py").read_text(encoding="utf-8"))
  notify = next(
    node for node in ast.walk(ui_tree)
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "device.notify_frame_rendered")
  rendered = next(
    node for node in ast.walk(ui_tree)
    if isinstance(node, ast.If) and ast.unparse(node.test) == "should_render")
  assert notify in ast.walk(rendered)


def test_non_chestnut_usb_cable_does_not_imply_egpu():
  root = Path(__file__).resolve().parents[5]
  tree = ast.parse((root / "openpilot/selfdrive/ui/ui_state.py").read_text(encoding="utf-8"))
  ui = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UIState")
  method = next(node for node in ui.body if isinstance(node, ast.FunctionDef) and node.name == "_update_status")
  namespace = {
    "UIStatus": SimpleNamespace(DISENGAGED="disengaged"),
    "time": SimpleNamespace(monotonic=lambda: 10.0),
  }
  exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
               "<chestnut transition>", "exec"), namespace)
  class FakeSM:
    frame = 4
    updated = defaultdict(bool)

    def __getitem__(self, key):
      assert key == "deviceState"
      return SimpleNamespace(chestnutPresent=False)

  state = SimpleNamespace(
    started=True,
    dp_ui_display_mode=0,
    _started_prev=False,
    _started_frame=0,
    started_time=0.0,
    sm=FakeSM(),
    chestnut_present=True,
    chestnut_compiled=True,
    usb_connected=True,
  )
  state.engaged = False
  state._engaged_prev = False
  state._engaged_transition_callbacks = []
  state._offroad_transition_callbacks = []
  namespace["_update_status"](state)
  assert state.chestnut_present is False


@pytest.mark.parametrize("mode", [5, 6])
@pytest.mark.parametrize("pc", [False, True])
def test_tr_screen_only_wakes_on_touch_and_times_out(mode, pc):
    screen, state, app, clock, callbacks = make_screen(mode, pc)
    screen._update_wakefulness()
    assert not screen.awake  # After startup, ignition and Auto Hold cannot wake it.
    app.mouse_events = [SimpleNamespace(left_down=True)]
    screen._update_wakefulness()
    assert screen.awake
    app.mouse_events = []
    clock.now = 104
    state.ignition = False
    screen._update_wakefulness()
    assert screen.awake
    assert screen._interaction_time == 105  # Ignition-off must not extend touch grace.
    clock.now = 106
    screen._update_wakefulness()
    assert not screen.awake
    assert callbacks == ["timeout"]
    state.ignition = True
    screen._update_wakefulness()
    assert not screen.awake
    app.mouse_events = [SimpleNamespace(left_down=True)]
    screen._update_wakefulness()
    assert screen.awake
    app.mouse_events = []
    state.dp_ui_display_mode = 6 if mode == 5 else 5
    screen._update_wakefulness()
    assert not screen.awake  # Switching TR models requires a new touch.
    state.dp_ui_display_mode = 0
    screen._update_wakefulness()
    assert screen.awake  # Stock ignition behavior restored immediately.


@pytest.mark.parametrize("mode", range(7))
def test_display_mode_waits_for_two_continuous_onroad_seconds_once(mode):
    screen, state, _app, clock, callbacks = make_screen(mode, ready=False)
    state.dp_ui_auto_brake_hold_active = False
    state.started = False
    state.ignition = False
    screen._interaction_time = 0
    screen._update_wakefulness()
    assert screen.awake == (mode not in (5, 6))
    assert not screen._display_mode_ready
    assert callbacks == ([] if mode not in (5, 6) else ["timeout"])

    clock.now = 200
    state.started = state.ignition = True
    screen._update_wakefulness()
    if mode in (5, 6):
      assert not screen.awake
      return
    clock.now = 201.99
    screen._update_wakefulness()
    assert screen.awake
    assert not screen._display_mode_ready

    state.started = state.ignition = False
    screen._update_wakefulness()
    assert screen._first_onroad_time is None
    clock.now = 300
    state.started = state.ignition = True
    screen._update_wakefulness()
    clock.now = 301.99
    screen._update_wakefulness()
    assert not screen._display_mode_ready
    assert screen.awake
    clock.now = 302
    screen._update_wakefulness()
    assert screen._display_mode_ready
    assert screen.awake == (mode in (0, 3, 4))

    state.started = state.ignition = False
    screen._update_wakefulness()
    assert screen._display_mode_ready
    assert screen.awake == (mode not in (5, 6))
    clock.now = 308
    screen._update_wakefulness()
    assert not screen.awake
    state.started = state.ignition = True
    screen._update_wakefulness()
    assert screen._display_mode_ready
    assert screen.awake == (mode in (0, 3, 4))
