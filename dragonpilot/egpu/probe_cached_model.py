#!/usr/bin/env python3
import tg_env

tg_env.check()

import os

os.environ.setdefault("HCQDEV_WAIT_TIMEOUT_MS", "3000")
os.environ.setdefault("DEV", "QCOM")
os.environ.setdefault("AM_POWER_LIMIT", "100")

from openpilot.common.params import Params
from dragonpilot.egpu.bundles import cached_ready_bundle
from dragonpilot.egpu.constants import CAMERA_CONFIGS, BIG_MODEL_TIMEOUT, PCIE_WAIT, model_pkl_name, model_root, warp_pkl_name
from dragonpilot.egpu.runner import EgpuModelState
from dragonpilot.egpu.usb import wait_pcie_link


def main() -> None:
  params = Params()
  bundle = cached_ready_bundle(params)
  if bundle is None:
    raise RuntimeError("no complete cached eGPU model")
  up, ltssm = wait_pcie_link(PCIE_WAIT)
  if not up:
    raise RuntimeError(f"eGPU PCIe link not up: LTSSM={ltssm}")
  tg_env.patch_fetch_fw()
  cam_w, cam_h = CAMERA_CONFIGS[0]
  model = EgpuModelState(
    cam_w,
    cam_h,
    bundle,
    os.path.join(model_root(), model_pkl_name(bundle["sha256"])),
    os.path.join(model_root(), warp_pkl_name(cam_w, cam_h)),
  )
  model.warmup()
  print(f"cached eGPU model OK: {bundle['sha256']} ({model.layout}), timeout={BIG_MODEL_TIMEOUT}s")


if __name__ == "__main__":
  main()
