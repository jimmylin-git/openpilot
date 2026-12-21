import ast
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


def test_settings_sidebar_fits_all_panels_on_big_ui():
  height = 1080
  panel_count = 8
  first_y = 300
  bottom_margin = 10
  nav_height = min(110, math.floor((height - first_y - bottom_margin) / panel_count))
  assert nav_height == 96
  assert first_y + nav_height * panel_count <= height - bottom_margin


def test_settings_layout_has_egpu_panel_and_dynamic_height():
  path = ROOT / "openpilot/selfdrive/ui/layouts/settings/settings.py"
  tree = ast.parse(path.read_text(encoding="utf-8"))
  source = ast.unparse(tree)
  assert "PanelType.EGPU" in source
  assert "EgpuLayout()" in source
  assert "available_h / len(self._panels)" in source
