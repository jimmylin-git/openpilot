import ast
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
TREE = ast.parse((ROOT / "cluster_renderer.py").read_text(encoding="utf-8"))
RENDERER = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "ClusterUiRenderer")


def test_external_cluster_uses_lightweight_procedural_ego_vehicle():
    open_method = next(node for node in RENDERER.body
                       if isinstance(node, ast.FunctionDef) and node.name == "open")
    draw_method = next(node for node in RENDERER.body
                       if isinstance(node, ast.FunctionDef) and node.name == "_draw_vehicle")
    assert "_load_vehicle_model" not in ast.unparse(open_method)
    assert "_draw_vehicle_model" not in ast.unparse(draw_method)


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, -0.7])
@pytest.mark.parametrize("confidence", [0.0, 1.0])
@pytest.mark.parametrize("dimensions", [(2.0, 4.5, 1.5), (0.5, 1.0, 0.5)])
@pytest.mark.parametrize("compact", [False, True])
def test_vehicle_car_marker_enlarges_dimensions_preserving_base_and_confidence(yaw, confidence, dimensions, compact):
    names = {"_draw_vehicle_marker", "_draw_vehicle_car"}
    methods = [node for node in RENDERER.body if isinstance(node, ast.FunctionDef) and node.name in names]
    dimensions_fn = next(node for node in TREE.body if isinstance(node, ast.FunctionDef)
                         and node.name == "vehicle_marker_dimensions")
    namespace = {"Vec3": lambda x, y, z: SimpleNamespace(x=x, y=y, z=z),
                 "VehicleBox": object, "clamp": lambda value, low, high: max(low, min(high, value))}
    exec("from __future__ import annotations\n", namespace)
    exec(compile(ast.Module(body=[dimensions_fn, *methods], type_ignores=[]), "<vehicle car>", "exec"), namespace)
    quads = []
    renderer = SimpleNamespace(_compact_panel=compact, _draw_quad=lambda *args: quads.append(args))
    renderer._draw_vehicle_car = lambda *args: namespace["_draw_vehicle_car"](renderer, *args)
    vehicle = SimpleNamespace(center=SimpleNamespace(x=3.0, y=20.0), right_x=math.cos(yaw), right_y=math.sin(yaw),
                              forward_x=-math.sin(yaw), forward_y=math.cos(yaw), width_m=dimensions[0], length_m=dimensions[1],
                              height_m=dimensions[2], confidence=confidence, body_color=(100, 160, 200, 220),
                              side_color=(80, 130, 160, 200), rear_color=(70, 110, 140, 200),
                              top_highlight=(130, 180, 220, 235))
    namespace["_draw_vehicle_marker"](renderer, vehicle)
    assert len(quads) == 16
    assert all(quad[-1][3] == int(80 + 150 * confidence) for quad in quads)
    scale = 1.5 * (1.2 * 0.9 if compact else 1.0)
    width = max(0.55, dimensions[0] * 0.68) * scale * 0.8
    length = max(1.05, dimensions[1] * 0.64) * scale
    original_height = max(0.42, dimensions[2] * 0.45)
    height = original_height * scale
    base_z = dimensions[2] * 0.32 - original_height * 0.5
    lateral, longitudinal, elevations = [], [], []
    for quad in quads:
        for point in quad[:4]:
            dx, dy = point.x - 3.0, point.y - 20.0
            lateral.append(dx * vehicle.right_x + dy * vehicle.right_y)
            longitudinal.append(dx * vehicle.forward_x + dy * vehicle.forward_y)
            elevations.append(point.z)
            assert abs(lateral[-1]) <= width * 0.5 + 0.003
            assert abs(longitudinal[-1]) <= length * 0.5 + 0.003
            assert base_z <= point.z <= base_z + height + 1e-9
    assert max(lateral) - min(lateral) == pytest.approx(width)
    assert max(longitudinal) - min(longitudinal) == pytest.approx(length + 0.002)
    assert max(elevations) == pytest.approx(base_z + height)
    assert any(quad[-1][:3] == (35, 48, 60) for quad in quads)
    assert any(quad[-1][:3] == (210, 46, 40) for quad in quads)


@pytest.mark.parametrize("product_id,rotated", [(None, False), (0x0092, False), (0x0123, True)])
def test_output_rotation_is_only_enabled_for_12p3_usb(product_id, rotated):
    init = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assignment = next(n for n in init.body if isinstance(n, ast.Assign)
                      and ast.unparse(n.targets[0]) == "self._usb_rotate_180")
    renderer = SimpleNamespace()
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<USB orientation>", "exec"),
         {"self": renderer, "usb_product_id": product_id})
    assert renderer._usb_rotate_180 is rotated


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("method_name", ["render_to_nv12_buffer", "_render_to_image"])
def test_portrait_upload_rotation_flips_both_source_axes(method_name, rotated):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    source = next(n for n in ast.walk(method) if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == "source")
    namespace = {
        "self": SimpleNamespace(_usb_rotate_180=rotated),
        "target": SimpleNamespace(texture=SimpleNamespace(width=1920, height=720)),
        "rl": SimpleNamespace(Rectangle=lambda *args: args),
    }
    exec(compile(ast.Module(body=[source], type_ignores=[]), "<GPU upload orientation>", "exec"), namespace)
    assert namespace["source"] == ((0., 0., -1920., -720.) if rotated else (0., 0., 1920., 720.))


@pytest.mark.parametrize("rotated", [False, True])
def test_landscape_readback_rotation_preserves_framebuffer_vertical_correction(rotated):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_render_to_image")
    block = next(n for n in ast.walk(method) if isinstance(n, ast.If)
                 and ast.unparse(n.test) == "self._usb_rotate_180")
    calls = []
    namespace = {
        "self": SimpleNamespace(_usb_rotate_180=rotated), "image": object(),
        "rl": SimpleNamespace(image_flip_horizontal=lambda image: calls.append("horizontal"),
                              image_flip_vertical=lambda image: calls.append("vertical")),
    }
    exec(compile(ast.Module(body=[block], type_ignores=[]), "<landscape orientation>", "exec"), namespace)
    assert calls == (["horizontal"] if rotated else ["vertical"])


@pytest.mark.parametrize("is_offroad", [False, True])
@pytest.mark.parametrize("gear", [None, "P", "R", "N", "D", "B"])
def test_offroad_gear_defaults_to_park_without_overriding_onroad(is_offroad, gear):
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    value = next(node.value for node in ast.walk(tree)
                 if isinstance(node, ast.keyword) and node.arg == "gear_text")
    result = eval(compile(ast.Expression(value), "<display gear>", "eval"),
                  {"is_offroad": is_offroad, "state": SimpleNamespace(gear_text=gear)})
    assert result == ("P" if is_offroad else gear)


class Matrix:
    def __init__(self):
        self.stack = []
        self.transform = (1.0, 1.0, 0.0, 0.0)
        self.calls = []

    def rl_push_matrix(self):
        self.stack.append(self.transform)
        self.calls.append("push")

    def rl_pop_matrix(self):
        self.transform = self.stack.pop()
        self.calls.append("pop")

    def rl_translatef(self, x, y, z):
        sx, sy, tx, ty = self.transform
        self.transform = (sx, sy, tx + sx * x, ty + sy * y)

    def rl_scalef(self, x, y, z):
        sx, sy, tx, ty = self.transform
        self.transform = (sx * x, sy * y, tx, ty)

    def point(self, x, y):
        sx, sy, tx, ty = self.transform
        return sx * x + tx, sy * y + ty


def region_method(matrix):
    constants = [node for node in TREE.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in ("SPEED_VALUE_CENTER_X", "SPEED_VALUE_CENTER_Y", "GEAR_STATUS_CENTER_X", "GEAR_STATUS_CENTER_Y",
                                            "CHESTNUT_GEAR_ICON_X", "CHESTNUT_GEAR_ICON_Y",
                                            "COMPACT_MODEL_CENTER_X", "COMPACT_MODEL_CENTER_Y",
                                            "LARGE_MODEL_CENTER_X", "LARGE_MODEL_CENTER_Y",
                                           "COMPACT_TOP_STATUS_SCALE", "COMPACT_TOP_STATUS_Y",
                                           "LARGE_TOP_STATUS_SCALE", "LARGE_TOP_STATUS_Y", "LARGE_LFA_OFF_SCALE")]
    method = next(node for node in RENDERER.body if isinstance(node, ast.FunctionDef) and node.name == "_panel_region")
    namespace = {"rl": matrix, "contextmanager": contextmanager, "DESIGN_HEIGHT": 720, "TURN_SIGNAL_CENTER_Y": 94}
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *constants, method,
    ], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "<panel layout>", "exec"), namespace)
    return namespace["_panel_region"]


@pytest.mark.parametrize("region,source,target,scale", [
    ("speed", (255, 350), (220, 240), 0.9),
    ("gear", (1615, 350), (1660, 240), 0.62),
    ("model", (1687, 468), (1845, 390), 0.62),
    ("status", (960, 0), (960, 16), 0.7),
    ("top_status", (960, 0), (960, -14), 0.91),
    ("lfa", (960, 0), (960, -14), 0.91),
])
def test_compact_native_centers_and_undistorted_sizes(region, source, target, scale):
    matrix = Matrix()
    matrix.rl_scalef(1, 462 / 720, 1)
    outer = matrix.transform
    with region_method(matrix)(SimpleNamespace(_compact_panel=True), region):
        assert matrix.point(*source) == pytest.approx(target)
        assert matrix.transform[:2] == pytest.approx((scale, scale))
    assert matrix.transform == outer
    assert matrix.stack == []


@pytest.mark.parametrize("region,source,target,scale", [
    ("speed", (255, 350), (225, 360), .9),
    ("gear", (1615, 350), (1675, 360), .82),
    ("model", (1687, 468), (1845, 640), .82),
    ("status", (960, 0), (960, 0), .85),
    ("top_status", (960, 94), (960, 98.6), 1.17),
    ("lfa", (960, 94), (960, 98.6), 1.17),
])
def test_large_panel_matches_new_background_and_keeps_aspect_ratio(region, source, target, scale):
    matrix = Matrix()
    with region_method(matrix)(SimpleNamespace(_compact_panel=False), region):
        assert matrix.point(*source) == pytest.approx(target)
        assert matrix.transform[:2] == pytest.approx((scale, scale))
    assert matrix.transform == (1, 1, 0, 0)
    assert matrix.stack == []


@pytest.mark.parametrize("progress", [0., .5, 1.])
def test_large_lfa_keeps_acc_off_scale_and_blends_to_enlarged_top_row(progress):
    matrix = Matrix()
    with region_method(matrix)(SimpleNamespace(_compact_panel=False, _acc_layout_progress=progress), "lfa"):
        assert matrix.transform[:2] == pytest.approx((.9 + .27 * progress,) * 2)
        assert matrix.point(960, 94) == pytest.approx((960, 98.6))


def test_compact_status_row_stays_between_side_panels_and_above_road():
    matrix = Matrix()
    matrix.rl_scalef(1, 462 / 720, 1)
    with region_method(matrix)(SimpleNamespace(_compact_panel=True), "top_status"):
        # Include the full turn-signal texture on each side and the detail row.
        left, _ = matrix.point(960 + (604.5 - 960) / .91 - 64, 94)
        right, bottom = matrix.point(960 + (1315.5 - 960) / .91 + 64, 190)
        assert left >= 440
        assert right <= 1480
        assert bottom <= 160
    with region_method(matrix)(SimpleNamespace(_compact_panel=True), "status"):
        # ACC-off wheel and steering text remain within the shorter panel.
        _, off_bottom = matrix.point(960, 600)
        assert off_bottom < 462


@pytest.mark.parametrize("compact", [False, True])
def test_panel_transform_cleanup_after_draw_error(compact):
    matrix = Matrix()
    with pytest.raises(RuntimeError, match="draw failed"):
        with region_method(matrix)(SimpleNamespace(_compact_panel=compact), "speed"):
            raise RuntimeError("draw failed")
    assert matrix.transform == (1, 1, 0, 0)
    assert matrix.stack == []


def test_compact_top_row_moves_thirty_pixels_without_moving_other_status():
    matrix = Matrix()
    matrix.rl_scalef(1, 462 / 720, 1)
    region = region_method(matrix)
    renderer = SimpleNamespace(_compact_panel=True)
    with region(renderer, "status"):
        original = matrix.point(960, 94)
    with region(renderer, "top_status"):
        moved = matrix.point(960, 94)
        _, top = matrix.point(960, 94 - 64)
    assert moved == pytest.approx((original[0], -14 + 94 * .91))
    assert top >= 0
    calls = {}
    for method in RENDERER.body:
        if not isinstance(method, ast.FunctionDef):
            continue
        for block in ast.walk(method):
            if not isinstance(block, ast.With):
                continue
            regions = [item.context_expr.args[0].value for item in block.items
                       if isinstance(item.context_expr, ast.Call)
                       and isinstance(item.context_expr.func, ast.Attribute)
                       and item.context_expr.func.attr == "_panel_region"]
            for call in ast.walk(block):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and regions:
                    calls.setdefault(call.func.attr, set()).update(regions)
    for name in ("_draw_turn_signal", "_draw_acc_status_icon", "_draw_follow_gap_lane_icon",
                 "_draw_chestnut_icon", "_draw_model_label"):
        assert calls[name] == ({"model"} if name in ("_draw_chestnut_icon", "_draw_model_label") else {"top_status"})
    assert calls["_draw_lfa_status_icon"] == {"lfa"}


def test_compact_acc_off_lfa_moves_down_fifty_pixels_without_growing():
    matrix = Matrix()
    matrix.rl_scalef(1, 462 / 720, 1)
    with region_method(matrix)(SimpleNamespace(_compact_panel=True, _acc_layout_progress=0.), "lfa"):
        assert matrix.point(960, 360) == pytest.approx((960, -14 + .7 * 360 + 50))
        assert matrix.transform[:2] == pytest.approx((.7, .7))


@pytest.mark.parametrize("side,original,target", [("left", 595, 604.5), ("right", 1325, 1315.5)])
def test_compact_turn_signals_move_one_hundred_native_pixels_outward(side, original, target):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_turn_signal")
    block = next(n for n in method.body if isinstance(n, ast.If) and ast.unparse(n.test) == "self._compact_panel")
    namespace = {"self": SimpleNamespace(_compact_panel=True), "side": side, "cx": original,
                 "DESIGN_WIDTH": 1920, "COMPACT_TOP_STATUS_SCALE": .91}
    exec(compile(ast.Module(body=[block], type_ignores=[]), "<turn signal position>", "exec"), namespace)
    assert 960 + (namespace["cx"] - 960) * .91 == pytest.approx(target)


@pytest.mark.parametrize("side,original,offset", [("left", 595, 33), ("right", 1325, -10)])
def test_large_turn_signals_match_background_clearances(side, original, offset):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_turn_signal")
    block = next(n for n in method.body if isinstance(n, ast.If) and ast.unparse(n.test) == "self._compact_panel")
    namespace = {"self": SimpleNamespace(_compact_panel=False), "side": side, "cx": original,
                 "LARGE_TOP_STATUS_SCALE": 1.17}
    exec(compile(ast.Module(body=[block], type_ignores=[]), "<large turn signal position>", "exec"), namespace)
    assert (namespace["cx"] - original) * 1.17 == pytest.approx(offset)
    left_gap = 960 + (595 - 960) * 1.17 + 33 + (21 - 64) * 1.17 - 449
    right_gap = 1490 - (960 + (1325 - 960) * 1.17 - 10 + (104 - 64) * 1.17)
    assert abs(left_gap - right_gap) < 1


@pytest.mark.parametrize("compact", [False, True])
def test_road_clipping_matches_panel_and_cleans_up(compact):
    method = next(node for node in RENDERER.body if isinstance(node, ast.FunctionDef) and node.name == "_render_world")
    start = next(index for index, node in enumerate(method.body) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "self._compact_panel")
    nodes = method.body[start:start + 2]
    events = []
    rl = SimpleNamespace(
        begin_scissor_mode=lambda *bounds: events.append(bounds),
        end_scissor_mode=lambda: events.append("end"),
    )

    def draw(*args):
        events.append("draw")
        raise RuntimeError("draw failed")

    renderer = SimpleNamespace(_compact_panel=compact, width=1920, height=462 if compact else 720, _draw_scene=draw)
    with pytest.raises(RuntimeError, match="draw failed"):
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<road clipping>", "exec"),
             {"self": renderer, "rl": rl, "scene": None, "state": None, "DESIGN_WIDTH": 1920, "DESIGN_HEIGHT": 720})
    assert events == ([(510, 125, 900, 337), "draw", "end"] if compact else [(440, 205, 1040, 515), "draw", "end"])


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("fov", [30., 60., 90.])
def test_scene_zoom_is_uniform_and_compact_only(compact, fov):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_scene")
    constant = next(n for n in TREE.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "COMPACT_SCENE_ZOOM")
    namespace = {"self": SimpleNamespace(_compact_panel=compact),
                 "scene": SimpleNamespace(camera=SimpleNamespace(fovy_deg=fov)), "math": math}
    exec(compile(ast.Module(body=[constant, *method.body[:2]], type_ignores=[]), "<scene zoom>", "exec"), namespace)
    magnification = math.tan(math.radians(fov) / 2) / math.tan(math.radians(namespace["fovy_deg"]) / 2)
    assert magnification == pytest.approx(1.15 * 1.3 if compact else 1.)
    camera = method.body[2].value
    assert ast.unparse(camera.args[3]) == "fovy_deg"


@pytest.mark.parametrize("compact", [False, True])
def test_panel_projection_grows_only_horizontal_axis(compact):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_scene")
    start = next(i for i, n in enumerate(method.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == "projection")
    nodes = method.body[start:start + 4]
    projection = SimpleNamespace(m0=2., m5=3., m9=0., m10=4.)
    written = []
    namespace = {
        "self": SimpleNamespace(_compact_panel=compact), "COMPACT_SCENE_WIDTH_SCALE": 1.56,
        "LARGE_SCENE_WIDTH_SCALE": 1.3,
        "COMPACT_SCENE_Y_OFFSET_PX": -80.,
        "rl": SimpleNamespace(rl_get_matrix_projection=lambda: projection,
                              rl_set_matrix_projection=lambda matrix: written.append(matrix)),
    }
    constants = [n for n in TREE.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in ("COMPACT_SCENE_WIDTH_SCALE", "LARGE_SCENE_WIDTH_SCALE")]
    exec(compile(ast.Module(body=constants, type_ignores=[]), "<scene scales>", "exec"), namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<horizontal zoom>", "exec"), namespace)
    assert projection.m0 == pytest.approx(3.12 if compact else 2.6)
    assert (projection.m5, projection.m10) == (3., 4.)
    assert projection.m9 == pytest.approx(-160. / 462. if compact else 0.)
    assert len(written) == 1


@pytest.mark.parametrize("compact,expected", [(False, 1.3), (True, 1.56)])
def test_both_projected_label_paths_share_scene_width(compact, expected):
    calls = [node for node in ast.walk(RENDERER) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "world_to_screen_label_anchor"]
    assert len(calls) == 2
    namespace = {"self": SimpleNamespace(_compact_panel=compact)}
    constants = [n for n in TREE.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in ("COMPACT_SCENE_WIDTH_SCALE", "LARGE_SCENE_WIDTH_SCALE")]
    exec(compile(ast.Module(body=constants, type_ignores=[]), "<scene scales>", "exec"), namespace)
    for call in calls:
        assert eval(compile(ast.Expression(call.args[-1]), "<label scale>", "eval"), namespace) == pytest.approx(expected)


@pytest.mark.parametrize("horizontal_scale", [1., 1.3, 1.56])
def test_label_projection_matches_horizontal_scene_zoom(horizontal_scale):
    method = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "world_to_screen_label_anchor")
    namespace = {"math": math, "camera_depth_m": lambda *args: 10.,
                 "rl": SimpleNamespace(get_world_to_screen_ex=lambda *args: SimpleNamespace(x=1100., y=300.))}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "<label projection>", "exec"), namespace)
    screen = namespace["world_to_screen_label_anchor"](None, None, 1920, 462, horizontal_scale)
    assert screen.x == pytest.approx(960 + 140 * horizontal_scale)
    assert screen.y == 300.


@pytest.mark.parametrize("compact", [False, True])
def test_metric_font_sizes_match_each_panel(compact):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_system_top_metrics")
    assignment = next(n for n in method.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "metric_font_size")
    namespace = {"self": SimpleNamespace(_compact_panel=compact), "TOP_SYSTEM_METRIC_FONT_SIZE": 24.}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<metric font>", "exec"), namespace)
    assert namespace["metric_font_size"] == pytest.approx(28.8 if compact else 26.4)
    calls = [n for n in ast.walk(method) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "_draw_text"]
    assert all(ast.unparse(n.args[3]) == "metric_font_size" for n in calls)


@pytest.mark.parametrize("compact", [False, True])
def test_side_metrics_follow_each_background(compact):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_system_top_metrics")
    positions = [n for n in method.body if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("left_x", "right_x")]
    namespace = {"self": SimpleNamespace(_compact_panel=compact),
                 "TOP_SYSTEM_METRIC_LEFT_X": 295, "TOP_SYSTEM_METRIC_RIGHT_X": 1620}
    exec(compile(ast.Module(body=positions, type_ignores=[]), "<metric positions>", "exec"), namespace)
    assert (namespace["left_x"], namespace["right_x"]) == ((310, 1610) if compact else (295, 1620))


@pytest.mark.parametrize("compact", [False, True])
def test_side_metrics_stay_at_top_on_both_panels(compact):
    method = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_system_top_metrics")
    position = next(n for n in method.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "metric_y")
    namespace = {"self": SimpleNamespace(_compact_panel=compact), "TOP_SYSTEM_METRIC_Y": 100., "DESIGN_HEIGHT": 720.}
    exec(compile(ast.Module(body=[position], type_ignores=[]), "<metric height>", "exec"), namespace)
    assert namespace["metric_y"] == pytest.approx(100. - 30. * 720. / 462. if compact else 100.)
    texts = [n for n in ast.walk(method) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "_draw_text"]
    namespace["metric_y"] = 0.
    namespace["TOP_SYSTEM_METRIC_LINE_GAP"] = 30.
    heights = [eval(compile(ast.Expression(n.args[2]), "<metric text height>", "eval"), namespace) for n in texts]
    assert heights == ([30., 0., 30.] if compact else [-20., -30., 0.])


@pytest.mark.parametrize("compact", [False, True])
def test_speed_and_gear_fonts_increase_exactly_twenty_percent_on_compact_panel(compact):
    speed = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_speed_block")
    assignment = next(n for n in speed.body if isinstance(n, ast.Assign)
                      and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "speed_font_size")
    namespace = {"self": SimpleNamespace(_compact_panel=compact)}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<speed font>", "exec"), namespace)
    assert namespace["speed_font_size"] == pytest.approx(198 if compact else 235.95)
    unit = next(n for n in speed.body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "unit_font_size")
    assert ast.literal_eval(unit.value) == 24

    gear = next(n for n in RENDERER.body if isinstance(n, ast.FunctionDef) and n.name == "_draw_drive_status")
    draw = next(n for n in ast.walk(gear) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == "_draw_text")
    size = eval(compile(ast.Expression(body=draw.args[3]), "<gear font>", "eval"),
                {**namespace, "GEAR_STATUS_FONT_SIZE": 100})
    assert size == pytest.approx(120 if compact else 195)
