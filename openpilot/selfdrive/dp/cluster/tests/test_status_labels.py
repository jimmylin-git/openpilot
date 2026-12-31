from __future__ import annotations

import ast
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


CLUSTER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLUSTER_DIR))

from cluster_config import AMBER, DESIGN_HEIGHT, DESIGN_WIDTH, WHITE
from cluster_live import OpenpilotLiveSource, planned_stop_distance
from cluster_route_replay import RouteLogParser
from cluster_system_monitor import CHESTNUT_ACTIVE, CHESTNUT_FAILED, CHESTNUT_LOADING, SystemStatsSampler


def renderer_methods():
    # Exercise the production HUD methods without requiring a GPU/raylib context.
    tree = ast.parse((CLUSTER_DIR / "cluster_renderer.py").read_text(encoding="utf-8"))
    names = {"_draw_model_label", "_draw_acc_status_icon", "_draw_lfa_status_icon", "_draw_virtual_stop",
             "_draw_follow_gap_lane_icon"}
    methods = [node for cls in tree.body if isinstance(cls, ast.ClassDef) for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assignments = {node.targets[0].id: node for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    namespace = {
        "math": math,
        "time": time,
        "rl": Mock(),
        "DESIGN_WIDTH": DESIGN_WIDTH,
        "DESIGN_HEIGHT": DESIGN_HEIGHT,
        "AMBER": AMBER,
        "WHITE": WHITE,
        "clamp": lambda value, low, high: max(low, min(value, high)),
    }

    def load_constant(name):
        if name in namespace or name not in assignments:
            return
        node = assignments[name]
        for child in ast.walk(node.value):
            if isinstance(child, ast.Name):
                load_constant(child.id)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(CLUSTER_DIR / "cluster_renderer.py"), "exec"), namespace)

    for method in methods:
        for node in ast.walk(method):
            if isinstance(node, ast.Name) and node.id.isupper():
                load_constant(node.id)
    cls = ast.ClassDef(name="Hud", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(CLUSTER_DIR / "cluster_renderer.py"), "exec"), namespace)
    return namespace


class GitStatusReadOnlyTests(unittest.TestCase):
    def test_git_status_never_fetches_into_live_repository(self):
        path = CLUSTER_DIR / "cluster_git_status.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        behind = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_behind_count"
        )
        source = ast.unparse(behind)
        self.assertIn("ls-remote", source)
        self.assertNotIn('"fetch"', source)
        self.assertNotIn("'fetch'", source)


class ModelNameTests(unittest.TestCase):
    def setUp(self):
        self.sampler = SystemStatsSampler()
        self.params = Mock()
        self.sampler._params = self.params

    def test_inactive_states_do_not_claim_small_model(self):
        self.params.get.return_value = None
        for state, label in ((None, "idle"), (CHESTNUT_LOADING, "loading"), (CHESTNUT_FAILED, "model failed")):
            with self.subTest(state=state):
                self.assertEqual(self.sampler._read_model_name(state), label)
        assert self.params.get.call_count == 3

    def test_confirmed_small_output_overrides_failed_icon(self):
        self.sampler._small_model_active = True
        self.assertEqual(self.sampler._read_model_name(CHESTNUT_FAILED), "stock")

    def test_active_uses_v1_model_identity(self):
        self.params.get.return_value = {"short_name": "CTV3M", "display_name": "Cinque Terre V3 Model"}
        self.assertEqual(self.sampler._read_model_name(CHESTNUT_ACTIVE), "CTV3M")

    def test_disconnected_with_stale_active_param(self):
        self.params.get.return_value = None
        self.assertEqual(self.sampler._read_model_name(CHESTNUT_FAILED), "model failed")

    def test_sampler_publishes_name_with_matching_state(self):
        self.sampler._read_linux_memory = Mock(return_value=(None, None, None))
        self.sampler._read_linux_temperature = Mock(return_value=None)
        self.sampler._read_linux_cpu_times = Mock(return_value=None)
        self.sampler._read_chestnut_state = Mock(return_value=CHESTNUT_ACTIVE)
        with patch("cluster_system_monitor.PROC_STAT_PATH", Mock(exists=Mock(return_value=True))):
            stats = self.sampler._sample_linux()
        self.assertEqual(stats.chestnut_state, CHESTNUT_ACTIVE)
        self.assertEqual(stats.model_name, "big")


class VehicleDistanceLabelTests(unittest.TestCase):
    def test_front_vehicle_distance_has_units_and_unavailable_states_remain(self):
        hud = renderer_methods()["Hud"]()
        hud._current_theme = Mock(return_value=SimpleNamespace(muted=(100, 100, 100)))
        hud._acc_status = Mock(return_value="active")
        hud._top_row_tint = Mock(return_value=(255, 255, 255))
        hud._follow_gap_lane_texture = None
        hud._rounded_rect = Mock()
        hud._draw_text = Mock()
        state = SimpleNamespace(cruise_gap=2)
        hud._front_vehicle_distance_m = 12.4
        hud._draw_follow_gap_lane_icon(state, 1.0)
        self.assertEqual(hud._draw_text.call_args.args[0], "12 m")
        hud._front_vehicle_distance_m = None
        hud._draw_follow_gap_lane_icon(state, 1.0)
        self.assertEqual(hud._draw_text.call_args.args[0], "na.")
        hud._acc_status.return_value = "off"
        hud._draw_follow_gap_lane_icon(state, 1.0)
        self.assertEqual(hud._draw_text.call_args.args[0], "--")


class VirtualStopDistanceTests(unittest.TestCase):
    def test_invalid_new_model_does_not_reuse_old_path_for_display(self):
        parser = RouteLogParser()
        parser._update_model_v2(SimpleNamespace(position=SimpleNamespace(x=[0.0, 20.0], y=[0.0, 1.0])), 1.0)
        self.assertTrue(parser.model_path_valid)
        parser._update_model_v2(SimpleNamespace(position=SimpleNamespace(x=[], y=[])), 1.1)
        self.assertFalse(parser.model_path_valid)

    def test_model_path_requires_fresh_valid_onroad_input(self):
        source = Mock(spec=OpenpilotLiveSource)
        source.vehicle_started.return_value = True
        source._service_alive.return_value = True
        source._service_valid.return_value = True
        source._service_time.return_value = 99.8
        source.parser = SimpleNamespace(model_path_valid=True)
        read = lambda: OpenpilotLiveSource._model_path_is_fresh(source)
        with patch("cluster_live.time.monotonic", return_value=100.0):
            self.assertTrue(read())
            source.parser.model_path_valid = False
            self.assertFalse(read())
            source.parser.model_path_valid = True
            source._service_time.return_value = 99.0
            self.assertFalse(read())
            source._service_time.return_value = 99.8
            source._service_valid.return_value = False
            self.assertFalse(read())
            source._service_valid.return_value = True
            source.vehicle_started.return_value = False
            self.assertFalse(read())

    def test_only_fresh_valid_onroad_distance_is_used(self):
        source = Mock(spec=OpenpilotLiveSource)
        source._model_path_is_fresh.return_value = True
        source.parser = SimpleNamespace(
            should_stop=True,
            model_path=(
                SimpleNamespace(forward_m=0.0, speed_mps=8.0),
                SimpleNamespace(forward_m=10.0, speed_mps=3.0),
                SimpleNamespace(forward_m=20.0, speed_mps=0.5),
            ),
        )
        source._service_data.return_value = SimpleNamespace(leadOne=SimpleNamespace(status=False, dRel=0.0))
        read = lambda: OpenpilotLiveSource._virtual_stop_distance_m(source)
        self.assertAlmostEqual(read(), 18.0)
        source._model_path_is_fresh.return_value = False
        self.assertIsNone(read())
        source._model_path_is_fresh.return_value = True
        source.parser.should_stop = False
        self.assertIsNone(read())
        source.parser.should_stop = True
        source._service_data.return_value = SimpleNamespace(leadOne=SimpleNamespace(status=True, dRel=25.0))
        self.assertIsNone(read())
        source._service_data.return_value = SimpleNamespace(leadOne=SimpleNamespace(present=True, dRel=40.0))
        self.assertAlmostEqual(read(), 18.0)

    def test_planned_stop_distance_interpolates_model_velocity(self):
        points = (
            SimpleNamespace(forward_m=0.0, speed_mps=8.0),
            SimpleNamespace(forward_m=10.0, speed_mps=3.0),
            SimpleNamespace(forward_m=20.0, speed_mps=0.0),
        )
        self.assertAlmostEqual(planned_stop_distance(points), 16.6666667)
        self.assertEqual(planned_stop_distance((
            SimpleNamespace(forward_m=0.0, speed_mps=0.5),
            SimpleNamespace(forward_m=5.0, speed_mps=0.0),
        )), 0.0)
        self.assertIsNone(planned_stop_distance((
            SimpleNamespace(forward_m=10.0, speed_mps=8.0),
            SimpleNamespace(forward_m=20.0, speed_mps=3.0),
        )))

    def test_hud_distinguishes_virtual_stop_and_hides_missing_value(self):
        hud = renderer_methods()["Hud"]()
        hud._panel_region = Mock(return_value=nullcontext())
        hud._draw_text = Mock()
        state = SimpleNamespace(
            traffic_stop_state="stopping", traffic_stop_braking=True, auto_brake_hold_active=False)
        for compact, y in ((True, 180.0 + 30.0 / 0.7), (False, 230.0 + 30.0 / 0.85)):
            hud._compact_panel = compact
            hud._draw_virtual_stop(state)
            self.assertEqual(hud._draw_text.call_args.args[:3],
                             ("Slowing for Stop Line", DESIGN_WIDTH * 0.5, y))
        hud._draw_text.reset_mock()
        state.auto_brake_hold_active = True
        hud._draw_virtual_stop(state)
        hud._draw_text.assert_not_called()
        state.auto_brake_hold_active = False
        state.traffic_stop_state = "cruise"
        state.traffic_stop_braking = False
        hud._draw_virtual_stop(state)
        hud._draw_text.assert_not_called()
        state.traffic_stop_state = "stopped"
        hud._draw_virtual_stop(state)
        self.assertEqual(hud._draw_text.call_args.args[0], "Stopped at Stop Line")

    def test_longitudinal_plan_ext_drives_traffic_stop_text(self):
        parser = RouteLogParser()
        parser._update_longitudinal_plan_ext(
            SimpleNamespace(trafficStopState="stopping", trafficStopBraking=True))
        self.assertEqual(parser.traffic_stop_state, "stopping")
        self.assertTrue(parser.traffic_stop_braking)
        parser._update_longitudinal_plan_ext(
            SimpleNamespace(trafficStopState="stopped", trafficStopBraking=False))
        self.assertEqual(parser.traffic_stop_state, "stopped")
        self.assertFalse(parser.traffic_stop_braking)


class ChestnutHealthTests(unittest.TestCase):
    def setUp(self):
        self.sampler = SystemStatsSampler()
        self.flags = {"ChestnutLoading": False, "ChestnutActive": True}
        self.params = Mock()
        def read_bool(key):
            if key not in self.flags:
                raise ValueError(f"Unexpected param key: {key}")
            return self.flags[key]
        self.params.get_bool.side_effect = read_bool
        self.sampler._params = self.params
        self.device = SimpleNamespace(started=True, chestnutPresent=True)
        self.model = SimpleNamespace(big=True)
        self.sm = SimpleNamespace(
            alive={"deviceState": True, "modelV2": True},
            valid={"deviceState": True, "modelV2": True},
            updated={"deviceState": True, "modelV2": True},
            recv_frame={"deviceState": 10, "modelV2": 10},
            update=Mock(),
        )

        class Messages:
            def __init__(messages, owner):
                messages.__dict__.update(owner.sm.__dict__)
                messages.owner = owner

            def __getitem__(messages, key):
                return messages.owner.device if key == "deviceState" else messages.owner.model

        self.sm = Messages(self)
        self.sampler._chestnut_sm = self.sm

    def test_healthy_big_model_is_active(self):
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)

    def test_small_model_requires_valid_live_publications(self):
        self.model.big = False
        self.flags["ChestnutActive"] = False
        self.sampler._read_chestnut_state()
        self.assertEqual(self.sampler._read_model_name(None), "stock")
        for service in ("modelV2", "deviceState"):
            for field in ("alive", "valid"):
                with self.subTest(service=service, field=field):
                    getattr(self.sm, field)[service] = False
                    state = self.sampler._read_chestnut_state()
                    self.assertNotEqual(self.sampler._read_model_name(state), "stock")
                    getattr(self.sm, field)[service] = True

    def test_stale_active_cannot_hide_runtime_failures(self):
        for failure in ("disconnected", "device_stale", "model_stale", "small_model"):
            with self.subTest(failure=failure):
                self.setUp()
                self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)
                if failure == "disconnected":
                    self.device.chestnutPresent = False
                elif failure == "device_stale":
                    self.sm.alive["deviceState"] = False
                elif failure == "model_stale":
                    self.sm.alive["modelV2"] = False
                else:
                    self.model.big = False
                with patch("cluster_system_monitor.time.monotonic", return_value=1.0):
                    self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_LOADING)
                with patch("cluster_system_monitor.time.monotonic", return_value=12.0):
                    self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_FAILED)

    def test_failure_is_latched_until_offroad(self):
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)
        self.model.big = False
        with patch("cluster_system_monitor.time.monotonic", return_value=1.0):
            self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_LOADING)
        with patch("cluster_system_monitor.time.monotonic", return_value=12.0):
            self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_FAILED)
        self.model.big = True
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_FAILED)
        self.device.started = False
        self.assertIsNone(self.sampler._read_chestnut_state())
        self.device.started = True
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)

    def test_startup_waits_for_device_and_model(self):
        self.sm.recv_frame["deviceState"] = 0
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_LOADING)
        self.sm.recv_frame["deviceState"] = 10
        self.sm.updated["modelV2"] = False
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_LOADING)
        self.sm.updated["modelV2"] = True
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)

    def test_transient_failure_returns_to_active_without_latching(self):
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)
        self.device.chestnutPresent = False
        with patch("cluster_system_monitor.time.monotonic", return_value=1.0):
            self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_LOADING)
        self.device.chestnutPresent = True
        with patch("cluster_system_monitor.time.monotonic", return_value=5.0):
            self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)

    def test_offroad_disconnected_is_inactive(self):
        self.device.started = False
        self.device.chestnutPresent = False
        self.assertIsNone(self.sampler._read_chestnut_state())

    def test_read_failure_is_logged_and_not_active(self):
        self.sm.update.side_effect = RuntimeError("messaging failed")
        with self.assertLogs("cluster_system_monitor", level="ERROR"):
            self.assertIsNone(self.sampler._read_chestnut_state())

    def test_model_validity_does_not_latch_gpu_failure(self):
        self.sm.valid["modelV2"] = False
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)
        self.sm.valid["modelV2"] = True
        self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)

    def test_present_but_disabled_or_stock_route_is_inactive(self):
        for flags in ({"ChestnutActive": False},):
            with self.subTest(flags=flags):
                self.setUp()
                self.flags.update(flags)
                self.assertIsNone(self.sampler._read_chestnut_state())

    def test_initializes_messaging_from_cereal_package(self):
        self.sampler._chestnut_sm = None
        cereal = ModuleType("openpilot.cereal")
        cereal.messaging = SimpleNamespace(SubMaster=Mock(return_value=self.sm))
        with patch.dict(sys.modules, {"openpilot.cereal": cereal}):
            self.assertEqual(self.sampler._read_chestnut_state(), CHESTNUT_ACTIVE)
        cereal.messaging.SubMaster.assert_called_once_with(["deviceState", "modelV2"])


class StatusLabelTests(unittest.TestCase):
    def setUp(self):
        self.ns = renderer_methods()
        self.hud = self.ns["Hud"]()
        self.hud.width, self.hud.height = 960, 360
        self.hud._compact_panel = False
        self.hud._model_label_text = ""
        self.hud._model_label_started_at = 0.0
        self.hud._measure_text = Mock(return_value=(50.0, 30.0))
        self.hud._draw_text = Mock()
        self.hud._current_theme = Mock(return_value=SimpleNamespace(text=(255, 255, 255), muted=(100, 100, 100)))
        self.rl = self.ns["rl"]

    def draw_name(self, text, now):
        with patch.object(time, "monotonic", return_value=now):
            self.hud._draw_model_label(text)
        return self.hud._draw_text.call_args

    def test_short_name_centered_without_scissor(self):
        for width in (50.0, self.ns["MODEL_LABEL_MAX_WIDTH"]):
            self.hud._measure_text.return_value = (width, 30.0)
            call = self.draw_name("TEE Time", 10.0)
            self.assertEqual(call.kwargs["anchor"], "center")
            self.assertEqual(call.args[2], self.ns["CHESTNUT_GEAR_LABEL_Y"])
            self.assertEqual(call.args[3], 18.0)
        self.rl.begin_scissor_mode.assert_not_called()

    def test_long_name_pauses_scrolls_and_returns(self):
        width = self.ns["MODEL_LABEL_MAX_WIDTH"]
        speed = self.ns["MODEL_LABEL_SCROLL_SPEED"]
        pause = self.ns["MODEL_LABEL_SCROLL_PAUSE_S"]
        self.hud._measure_text.return_value = (width + 96.0, 30.0)
        start = self.draw_name("Long model name", 10.0).args[1]
        travel = 96.0 / speed
        for elapsed, offset in (
            (pause / 2, 0),
            (pause + travel / 2, 48),
            (pause + travel + pause / 2, 96),
            (2 * pause + 1.5 * travel, 48),
            (2 * (pause + travel), 0),
        ):
            with self.subTest(elapsed=elapsed):
                self.assertAlmostEqual(self.draw_name("Long model name", 10.0 + elapsed).args[1], start - offset)
        self.assertEqual(self.rl.begin_scissor_mode.call_count, self.rl.end_scissor_mode.call_count)

    def test_name_change_resets_scroll(self):
        self.hud._measure_text.return_value = (300.0, 30.0)
        start = self.draw_name("First long name", 10.0).args[1]
        self.assertLess(self.draw_name("First long name", 13.0).args[1], start)
        self.assertEqual(self.draw_name("Second long name", 13.0).args[1], start)

    def test_scroll_is_independent_of_frame_count(self):
        self.hud._measure_text.return_value = (300.0, 30.0)
        self.draw_name("Long model name", 10.0)
        self.assertEqual(
            self.hud._draw_text.call_args.args[1],
            self.ns["CHESTNUT_GEAR_ICON_X"] - self.ns["MODEL_LABEL_MAX_WIDTH"] / 2,
        )
        x_without_frames = self.draw_name("Long model name", 13.0).args[1]
        for now in (10.5, 11.0, 11.5, 12.0, 12.5):
            self.draw_name("Long model name", now)
        self.assertEqual(self.draw_name("Long model name", 13.0).args[1], x_without_frames)

    def test_scissor_uses_output_pixels_and_releases_on_error(self):
        self.hud._measure_text.return_value = (300.0, 30.0)
        self.hud._draw_text.side_effect = RuntimeError("draw failed")
        with self.assertRaises(RuntimeError):
            self.draw_name("Long model name", 10.0)
        x, y, width, height = self.rl.begin_scissor_mode.call_args.args
        scale = 0.82
        center = self.ns["LARGE_MODEL_CENTER_X"]
        half_width = self.ns["MODEL_LABEL_MAX_WIDTH"] * scale / 2
        left, right = (center - half_width) / 2, (center + half_width) / 2
        top = (
            self.ns["LARGE_MODEL_CENTER_Y"]
            + (self.ns["CHESTNUT_GEAR_LABEL_Y"] - self.ns["CHESTNUT_GEAR_ICON_Y"] - 15) * scale
        ) / 2
        bottom = top + (30 + 18.0 * self.ns["TEXT_VERTICAL_CENTER_OFFSET_RATIO"]) * scale / 2
        self.assertEqual(x, math.floor(left))
        self.assertEqual(y, math.floor(top))
        self.assertEqual(width, math.ceil(right) - math.floor(left))
        self.assertEqual(height, math.ceil(bottom) - math.floor(top))
        self.rl.end_scissor_mode.assert_called_once()

    def test_model_clip_tracks_both_panels_at_native_and_scaled_resolution(self):
        self.hud._measure_text.return_value = (300.0, 30.0)
        for compact, width, height in ((True, 1920, 462), (True, 960, 231), (False, 1920, 720), (False, 960, 360)):
            with self.subTest(width=width, height=height):
                self.hud._compact_panel = compact
                self.hud.width, self.hud.height = width, height
                self.draw_name("Long model name", 10.0)
                x, y, w, h = self.rl.begin_scissor_mode.call_args.args
                scale = 0.62 if compact else 0.82
                center_x = self.ns["COMPACT_MODEL_CENTER_X"] if compact else self.ns["LARGE_MODEL_CENTER_X"]
                center_y = self.ns["COMPACT_MODEL_CENTER_Y"] if compact else self.ns["LARGE_MODEL_CENTER_Y"]
                native_height = 462 if compact else 720
                center = center_x
                half_width = self.ns["MODEL_LABEL_MAX_WIDTH"] * scale / 2
                top = center_y + (
                    self.ns["CHESTNUT_GEAR_LABEL_Y"] - self.ns["CHESTNUT_GEAR_ICON_Y"] - 15
                ) * scale
                bottom = top + (30 + 18.0 * self.ns["TEXT_VERTICAL_CENTER_OFFSET_RATIO"]) * scale
                self.assertEqual(x, math.floor((center - half_width) * width / 1920))
                self.assertEqual(w, math.ceil((center + half_width) * width / 1920) - x)
                self.assertEqual(y, math.floor(top * height / native_height))
                self.assertEqual(h, math.ceil(bottom * height / native_height) - y)

    def test_compact_short_name_remains_centered_beneath_gpu(self):
        self.hud._compact_panel = True
        for name in ("stock", "TT", "loading"):
            call = self.draw_name(name, 10.)
            self.assertEqual(call.args[1], self.ns["CHESTNUT_GEAR_ICON_X"])
            self.assertEqual(call.kwargs["anchor"], "center")
        self.rl.begin_scissor_mode.assert_not_called()

    def test_front_distance_mirrors_speed_limit_about_lfa(self):
        self.hud._top_row_tint = Mock(return_value=(0, 255, 0))
        self.hud._acc_status = Mock(return_value="on")
        self.hud._follow_gap_lane_texture = object()
        self.hud._draw_bottom_aligned_texture_icon = Mock(return_value=True)
        self.hud._rounded_rect = Mock()
        self.hud._front_vehicle_distance_m = 42.0
        for progress in (0.0, 0.5, 1.0):
            with self.subTest(progress=progress):
                self.hud._draw_follow_gap_lane_icon(SimpleNamespace(cruise_gap=2), progress)
                lfa_x = (
                    self.ns["LFA_STATUS_CENTER_X"]
                    + (self.ns["DESIGN_WIDTH"] * 0.5 - self.ns["LFA_STATUS_CENTER_X"]) * (1.0 - progress)
                )
                distance_x = self.hud._draw_text.call_args.args[1]
                self.assertAlmostEqual(
                    self.hud._draw_bottom_aligned_texture_icon.call_args.args[1],
                    distance_x,
                )
                self.assertAlmostEqual(
                    distance_x - lfa_x,
                    lfa_x - self.ns["ACC_STATUS_CENTER_X"],
                )

    def test_acc_speed_and_placeholder_share_size_and_height(self):
        self.hud._b_gear_standby = Mock(return_value=False)
        self.hud._top_row_tint = Mock(return_value=(0, 255, 0))
        self.hud._cruise_set_color = Mock(return_value=(0, 255, 0))
        self.hud._acc_status_texture = SimpleNamespace(width=146, height=128)
        self.hud._draw_bottom_aligned_texture_icon = Mock(return_value=True)
        for speed in ("--", "100"):
            self.hud._cruise_set_speed_text = Mock(return_value=speed)
            self.hud._draw_acc_status_icon(SimpleNamespace())
            draw_icon_args = self.hud._draw_bottom_aligned_texture_icon.call_args.args
            expected_height = self.ns["LFA_STATUS_ICON_SIZE"]
            expected_width = expected_height * 146 / 128
            self.assertEqual(draw_icon_args[4], expected_height)
            self.assertAlmostEqual(draw_icon_args[3], expected_width)
            args = self.hud._draw_text.call_args.args
            self.assertEqual(args[2], self.ns["TOP_STATUS_DETAIL_CENTER_Y"])
            self.assertEqual(args[3], self.ns["TOP_STATUS_LABEL_FONT_SIZE"])

    def test_lfa_alignment_and_transition_clearance(self):
        self.hud._lfa_texture = object()
        self.hud._top_row_tint = Mock(return_value=(0, 255, 0))
        self.hud._draw_bottom_aligned_texture_icon = Mock(return_value=True)
        self.hud._draw_steering_angle_text = Mock()
        state = SimpleNamespace(wheel_critical=False, steering_angle_deg=10.0)
        for settle in (1.0, 1.05):
            self.hud._acc_layout_settle_scale = settle
            for progress in (0.0, 0.25, 0.5, 0.75, 1.0):
                with self.subTest(settle=settle, progress=progress):
                    self.hud._draw_lfa_status_icon(state, progress)
                    bottom = self.hud._draw_bottom_aligned_texture_icon.call_args.args[2]
                    _, _, _, center_y, size = self.hud._draw_steering_angle_text.call_args.args
                    self.assertGreater(center_y - size * 0.5, bottom)
                    if progress == 1.0:
                        self.assertAlmostEqual(center_y, self.ns["TOP_STATUS_DETAIL_CENTER_Y"])
                        self.assertEqual(size, self.ns["TOP_STATUS_LABEL_FONT_SIZE"])


    def test_large_acc_off_lfa_grows_and_moves_without_changing_engaged_or_compact(self):
        self.hud._lfa_texture = object()
        self.hud._top_row_tint = Mock(return_value=(0, 255, 0))
        self.hud._draw_bottom_aligned_texture_icon = Mock(return_value=True)
        self.hud._draw_steering_angle_text = Mock()
        self.hud._acc_layout_settle_scale = 1.0
        state = SimpleNamespace(wheel_critical=False, steering_angle_deg=10.0)
        for compact in (False, True):
            self.hud._compact_panel = compact
            for progress in (0., .5, 1.):
                self.hud._draw_lfa_status_icon(state, progress)
                args = self.hud._draw_bottom_aligned_texture_icon.call_args.args
                font = self.hud._draw_steering_angle_text.call_args.args[-1]
                base_scale = 1 + (self.ns["ACC_OFF_LFA_SCALE"] - 1) * (1 - progress)
                base_font = self.ns["TOP_STATUS_LABEL_FONT_SIZE"] * base_scale
                base_center = self.ns["TURN_SIGNAL_CENTER_Y"] + (
                    360 - base_font * .625 + self.ns["ACC_OFF_LFA_OFFSET_Y"] - self.ns["TURN_SIGNAL_CENTER_Y"]
                ) * (1 - progress)
                extra_scale = 1 if compact else 1 + .5 * (1 - progress)
                self.assertAlmostEqual(args[3], self.ns["LFA_STATUS_ICON_SIZE"] * base_scale * extra_scale)
                self.assertAlmostEqual(font, base_font * extra_scale)
                self.assertAlmostEqual((args[2] - args[4] / 2 - base_center) * .9,
                                       0 if compact else 50 * (1 - progress))


if __name__ == "__main__":
    unittest.main()
