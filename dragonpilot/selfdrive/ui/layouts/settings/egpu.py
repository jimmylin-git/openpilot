import os
import time

from dragonpilot.egpu.bundles import available_bundles, get_active_bundle, pointer_for
from dragonpilot.egpu.constants import (
  P_ACTIVE_BUNDLE, P_AUTO_DEFAULT, P_CLEAR_CACHE, P_DELETE_REF, P_DOWNLOAD_REF, P_ENABLED,
  P_MANIFEST_SYNC, P_POINTERS, P_STATUS, model_root, onnx_path,
)
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets import DialogResult, Widget
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog, alert_dialog
from openpilot.system.ui.widgets.list_view import button_item, text_item, toggle_item
from openpilot.system.ui.widgets.option_dialog import MultiOptionDialog
from openpilot.system.ui.widgets.scroller_tici import Scroller


DESCRIPTION = (
  "Run compiled big driving models on a connected Chestnut or USB AMD eGPU. " +
  "Models not compiled on this device are downloaded and compiled while offroad."
)


def _cache_size_mb() -> float:
  total = 0
  try:
    for entry in os.scandir(model_root()):
      if entry.is_file():
        total += entry.stat().st_size
  except OSError:
    pass
  pointers = ui_state.params.get(P_POINTERS)
  for pointer in pointers.values() if isinstance(pointers, dict) else []:
    try:
      total += onnx_path(pointer["oid"]).stat().st_size
    except (OSError, KeyError, TypeError):
      pass
  return total / (1024 * 1024)


class EgpuLayout(Widget):
  def __init__(self):
    super().__init__()
    self._bundles: list[dict] = []
    self._dialog: MultiOptionDialog | None = None
    self._cache_mb = 0.0
    self._refresh_at = 0.0

    active = get_active_bundle(ui_state.params)
    self._state_item = text_item(lambda: tr("eGPU Status"), self._status_text)
    self._enabled_item = toggle_item(
      lambda: tr("Enable eGPU Big Models"),
      lambda: tr(DESCRIPTION),
      initial_state=ui_state.params.get_bool(P_ENABLED),
      callback=self._on_enabled,
      enabled=ui_state.is_offroad,
    )
    self._model_item = button_item(
      lambda: tr("Big Model"), lambda: tr("SELECT"),
      callback=self._open_model_dialog, enabled=ui_state.is_offroad,
    )
    self._model_item.action_item.set_value(active["display_name"] if active else tr("No big model"))
    self._progress_item = button_item(
      lambda: tr("Download / Compile"), lambda: tr("Cancel"), callback=self._cancel,
      enabled=lambda: ui_state.is_offroad() and bool(ui_state.params.get(P_DOWNLOAD_REF)),
    )
    self._progress_item.action_item.set_value(self._progress_text)
    self._refresh_item = button_item(
      lambda: tr("Refresh Model List"), lambda: tr("REFRESH"),
      lambda: tr("Fetch the latest public model catalog."),
      callback=self._refresh, enabled=ui_state.is_offroad,
    )
    self._refresh_item.action_item.set_value(lambda: f"{len(self._bundles)} models")
    self._delete_item = button_item(
      lambda: tr("Delete Model"), lambda: tr("DELETE"),
      lambda: tr("Delete one downloaded ONNX and compiled model cache."),
      callback=self._open_delete_dialog, enabled=ui_state.is_offroad,
    )
    self._clear_item = button_item(
      lambda: tr("Clear Model Cache"), lambda: tr("CLEAR"),
      lambda: tr("Delete all downloaded and compiled files except the active model."),
      callback=self._clear_cache, enabled=ui_state.is_offroad,
    )
    self._clear_item.action_item.set_value(lambda: f"{self._cache_mb:.0f} MB")
    self._scroller = Scroller(
      [self._state_item, self._enabled_item, self._model_item, self._progress_item,
       self._refresh_item, self._delete_item, self._clear_item],
      line_separator=True, spacing=0,
    )

  def _status_text(self) -> str:
    if not ui_state.params.get_bool(P_ENABLED):
      return tr("Disabled; using small model")
    if ui_state.params.get_bool("dp_egpu_failed"):
      return tr("Failed; small-model fallback for this drive")
    if ui_state.params.get_bool("dp_egpu_running"):
      return tr("Big model active")
    if ui_state.params.get_bool("dp_egpu_loading"):
      return tr("Loading big model")
    if ui_state.params.get_bool("dp_egpu_present"):
      return tr("eGPU connected; ready for next drive")
    return tr("eGPU not connected")

  def _progress_text(self) -> str:
    status = ui_state.params.get(P_STATUS) or {}
    state = status.get("state", "idle")
    name = status.get("name", "")
    if state == "downloading":
      return f"{name}: {status.get('progress', 0):.0f}%"
    if state in ("compiling_warp", "compiling"):
      return f"{name}: {tr(state)}"
    if state == "waiting_egpu":
      return f"{name}: {tr('waiting for eGPU')}"
    return tr(state.title())

  def _on_enabled(self, enabled: bool) -> None:
    ui_state.params.put_bool(P_ENABLED, enabled)

  def _cancel(self) -> None:
    ui_state.params.put_bool(P_AUTO_DEFAULT, False)
    ui_state.params.remove(P_DOWNLOAD_REF)

  def _refresh(self) -> None:
    ui_state.params.put(P_MANIFEST_SYNC, 0)

  def _clear_cache(self) -> None:
    def callback(result):
      if result == DialogResult.CONFIRM:
        ui_state.params.put_bool(P_CLEAR_CACHE, True)
    gui_app.push_widget(ConfirmDialog(
      tr("Delete downloaded ONNX and compiled models except the active model?"),
      tr("Clear"), callback=callback,
    ))

  def _open_model_dialog(self) -> None:
    self._bundles = available_bundles(ui_state.params)
    if not self._bundles:
      gui_app.push_widget(alert_dialog(tr("No models found. Refresh the model list.")))
      return
    labels = {
      f"{bundle['display_name']} [{tr('READY') if bundle.get('compiled') else tr('DOWNLOAD')}]": bundle
      for bundle in self._bundles
    }
    active = get_active_bundle(ui_state.params)
    current = next((label for label, bundle in labels.items()
                    if active and bundle["ref"] == active.get("ref")), "")

    def callback(result):
      dialog, self._dialog = self._dialog, None
      if result != DialogResult.CONFIRM or dialog is None:
        return
      bundle = labels.get(dialog.selection)
      if bundle is None:
        return
      ui_state.params.put_bool(P_AUTO_DEFAULT, False)
      if bundle.get("compiled"):
        pointer = pointer_for(ui_state.params, bundle["ref"])
        if pointer:
          ui_state.params.put(P_ACTIVE_BUNDLE, {**bundle, "sha256": pointer["oid"]}, block=True)
          ui_state.params.put_bool("dp_egpu_failed", False, block=True)
          self._model_item.action_item.set_value(bundle["display_name"])
          return
      ui_state.params.put(P_DOWNLOAD_REF, bundle["ref"], block=True)

    self._dialog = MultiOptionDialog(tr("Select Big Model"), list(labels), current, callback=callback)
    gui_app.push_widget(self._dialog)

  def _open_delete_dialog(self) -> None:
    on_disk = [bundle for bundle in self._bundles if bundle.get("downloaded") or bundle.get("compiled")]
    if not on_disk:
      gui_app.push_widget(alert_dialog(tr("No downloaded or compiled models.")))
      return
    labels = [bundle["display_name"] for bundle in on_disk]

    def on_select(result):
      dialog, self._dialog = self._dialog, None
      if result != DialogResult.CONFIRM or dialog is None:
        return
      bundle = next(item for item in on_disk if item["display_name"] == dialog.selection)
      ui_state.params.put(P_DELETE_REF, bundle["ref"])

    self._dialog = MultiOptionDialog(tr("Delete Which Model?"), labels, labels[0], callback=on_select)
    gui_app.push_widget(self._dialog)

  def _update_state(self) -> None:
    if time.monotonic() - self._refresh_at < 2.0:
      return
    self._refresh_at = time.monotonic()
    self._bundles = available_bundles(ui_state.params)
    self._cache_mb = _cache_size_mb()
    self._refresh_item.action_item.set_value(f"{len(self._bundles)} models")
    active = get_active_bundle(ui_state.params)
    self._model_item.action_item.set_value(active["display_name"] if active else tr("No big model"))

  def show_event(self) -> None:
    super().show_event()
    self._refresh_at = 0.0
    self._scroller.show_event()

  def _render(self, rect) -> None:
    self._scroller.render(rect)
