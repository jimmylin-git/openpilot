from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[5]
CLUSTER_DIR = ROOT / "openpilot" / "selfdrive" / "dp" / "cluster"


class ClusterIntegrationTests(unittest.TestCase):
    def test_direct_openpilot_imports_exist(self):
        for source in CLUSTER_DIR.glob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("openpilot."):
                    module = ROOT.joinpath(*node.module.split("."))
                    with self.subTest(source=source.name, module=node.module):
                        self.assertTrue(module.with_suffix(".py").is_file() or (module / "__init__.py").is_file())

    def test_manager_starts_cluster_supervisor(self):
        tree = ast.parse((ROOT / "openpilot/system/manager/process_config.py").read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "PythonProcess" and len(node.args) >= 3
            and isinstance(node.args[0], ast.Constant) and node.args[0].value == "cluster_d"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[1].value, "openpilot.selfdrive.dp.cluster_autorun")
        self.assertEqual(calls[0].args[2].id, "cluster")
        self.assertTrue((ROOT / "openpilot/selfdrive/dp/__init__.py").is_file())

    def test_all_cluster_params_are_registered_and_persistent(self):
        tree = ast.parse((CLUSTER_DIR / "cluster_config.py").read_text())
        params = {
            node.value.value for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str) and node.value.value.startswith("ClusterHud")
        }
        self.assertEqual(len(params), 13)
        keys = (ROOT / "openpilot/common/params_keys.h").read_text(encoding="utf-8")
        for param in params:
            with self.subTest(param=param):
                self.assertRegex(keys, rf'\{{"{re.escape(param)}", \{{PERSISTENT, (INT|STRING)\}}\}}')

    def test_native_encoder_build_target_and_assets_exist(self):
        build = (ROOT / "openpilot/system/loggerd/SConscript").read_text()
        tree = ast.parse(build)
        target = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If) and ast.unparse(node.test) == "arch == 'comma_arm64'"
            and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "SharedLibrary" for call in ast.walk(node))
        )
        self.assertIn("'cluster_h264_encoder_bridge'", ast.unparse(target))
        for name in ("cluster_h264_encoder.cc", "cluster_h264_encoder_bridge.cc"):
            self.assertIn(name, ast.unparse(target))
            self.assertTrue((ROOT / "openpilot/system/loggerd/encoder" / name).is_file())
        for asset in ("bg.png", "chestnut.png", "fonts/JetBrainsMono-Medium.ttf"):
            with self.subTest(asset=asset):
                data = (CLUSTER_DIR / "assets" / asset).read_bytes()
                self.assertGreater(len(data), 1024)
                self.assertFalse(data.startswith(b"version https://git-lfs.github.com"))

    def test_output_gate_uses_candy_offroad_param(self):
        source = (CLUSTER_DIR / "main.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        cls = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "ClusterHudOutputGateParamReader")
        method = next(node for node in cls.body
                      if isinstance(node, ast.FunctionDef) and node.name == "allowed")
        call = next(node for node in ast.walk(method) if isinstance(node, ast.Constant)
                    and node.value == "IsOffroad")
        self.assertIsNotNone(call)
        self.assertNotIn("IsOnroad", source)

    def test_fresh_install_defaults_to_tr_9_2_everywhere(self):
        keys = (ROOT / "openpilot/common/params_keys.h").read_text(encoding="utf-8")
        self.assertIn('{"dp_ui_display_mode", {PERSISTENT, INT, "5"}}', keys)
        for path in (
            ROOT / "openpilot/system/manager/process_config.py",
            ROOT / "openpilot/selfdrive/ui/ui_state.py",
            ROOT / "openpilot/selfdrive/dp/cluster_autorun.py",
        ):
            with self.subTest(path=path):
                self.assertIn("return_default=True", path.read_text(encoding="utf-8"))

    def test_mici_device_settings_expose_cluster_modes(self):
        path = ROOT / "openpilot/selfdrive/ui/mici/layouts/settings/device/device_layout.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cluster_class = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ClusterDisplayToggle"
        )
        modes = next(
            ast.literal_eval(node.value)
            for node in cluster_class.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "DISPLAY_MODES" for target in node.targets)
        )
        self.assertEqual(modes, (0, 5, 6))
        self.assertTrue(
            any(
                isinstance(node, ast.Attribute) and node.attr == "_cluster_display"
                for node in ast.walk(tree)
            )
        )


if __name__ == "__main__":
    unittest.main()
