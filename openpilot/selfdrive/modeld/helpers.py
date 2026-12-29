import sys
import time
from pathlib import Path

from openpilot.common.hardware import AGNOS
from openpilot.common.hardware.usb import USB_DEVICES_PATH, is_egpu_usb_device

MODELS_DIR = Path(__file__).resolve().parent / 'models'


def modeld_pkl_path(chestnut: bool):
  if chestnut:
    from openpilot.common.params import Params
    from dragonpilot.egpu.bundles import active_ready, get_active_bundle
    from dragonpilot.egpu.constants import model_pkl_name, model_root

    bundle = get_active_bundle(Params())
    if not active_ready(bundle):
      raise FileNotFoundError("no compiled eGPU model is selected")
    return Path(model_root()) / model_pkl_name(bundle["sha256"])
  return MODELS_DIR / 'driving_tinygrad.pkl'

def load_oob(path, chestnut=False):
  from tinygrad import Context
  device = 'USB+AMD:LLVM' if chestnut else 'QCOM' if AGNOS else 'METAL' if sys.platform == 'darwin' else 'CPU:LLVM'
  with Context(DEV=device):
    from tinygrad_repo.examples.openpilot.helpers import load_pickle
    return load_pickle(path, out_of_band=True)

def chestnut_present() -> bool:
  for d in USB_DEVICES_PATH.glob("*"):
    try:
      usb_id = (int((d / "idVendor").read_text(), 16), int((d / "idProduct").read_text(), 16))
      product = (d / "product").read_text().strip()
      if is_egpu_usb_device(*usb_id, product):
        return True
    except Exception:
      pass
  return False

def wait_for_chestnut(timeout: float = 10.) -> None:
  # the cable is detected before chestnut enumerates
  st = time.monotonic()
  while not chestnut_present():
    if time.monotonic() - st > timeout:
      raise TimeoutError("chestnut did not enumerate")
    time.sleep(0.1)

def chestnut_compiled() -> bool:
  try:
    from dragonpilot.egpu.bundles import active_ready, get_active_bundle
    from openpilot.common.params import Params
    params = Params()
    if params.get_bool("dp_egpu_failed"):
      return False
    return active_ready(get_active_bundle(params))
  except Exception:
    return False
