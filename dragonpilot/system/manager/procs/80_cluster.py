from pathlib import Path

from openpilot.selfdrive.dp.cluster.cluster_config import CLUSTER_DISPLAY_MODE_PARAM, CLUSTER_DISPLAY_PRODUCT_IDS
from openpilot.system.manager.process import PythonProcess

USB_DEVICES_PATH = Path("/sys/bus/usb/devices")


def _usb_display_present(product_id: int) -> bool:
  try:
    for device in USB_DEVICES_PATH.glob("*"):
      try:
        vendor = int((device / "idVendor").read_text(), 16)
        product = int((device / "idProduct").read_text(), 16)
        if vendor == 0x1CBE and product == product_id:
          return True
      except (OSError, ValueError):
        continue
  except OSError:
    pass
  return False


def _cluster(started, params, CP) -> bool:
  product_id = CLUSTER_DISPLAY_PRODUCT_IDS.get(int(params.get(CLUSTER_DISPLAY_MODE_PARAM) or 0))
  return product_id is not None and _usb_display_present(product_id)


PROCS = [
  PythonProcess("cluster_d", "openpilot.selfdrive.dp.cluster_autorun", _cluster),
]
