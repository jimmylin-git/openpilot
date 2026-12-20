#!/usr/bin/env python3
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog

from dragonpilot.egpu.bundles import cached_ready_bundle
from dragonpilot.egpu.constants import P_ENABLED, P_PRESENT, P_SEEN
from dragonpilot.egpu.usb import egpu_present, egpu_rom_present


def main() -> None:
  params = Params()
  ratekeeper = Ratekeeper(1.0, print_delay_threshold=None)
  previous_present = False
  previous_bundle = None
  while True:
    present = egpu_present()
    rom_present = egpu_rom_present()
    params.put_bool(P_PRESENT, present, block=False)
    if present:
      params.put_bool(P_SEEN, True)
      if not previous_present:
        cloudlog.warning("egpu cache: device detected")
    elif rom_present and not previous_present:
      cloudlog.warning("egpu cache: ASM2464 ROM device detected, model unavailable")

    if params.get_bool(P_ENABLED) and present:
      try:
        bundle = cached_ready_bundle(params)
        bundle_name = bundle["short_name"] if bundle is not None else None
        if bundle_name != previous_bundle:
          cloudlog.warning(f"egpu cache: {'ready ' + bundle_name if bundle_name else 'no ready model'}")
          previous_bundle = bundle_name
      except Exception:
        cloudlog.exception("egpu cache: readiness check failed")
    previous_present = present
    ratekeeper.keep_time()


if __name__ == "__main__":
  main()
