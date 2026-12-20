from sys import executable

from dragonpilot.egpu.bundles import EGPU_ROUTE
from openpilot.common.hardware import PC
from openpilot.system.manager.process import NativeProcess, PythonProcess
from openpilot.system.manager.process_config import always_run, only_onroad, and_


def _egpu_model(started, params, CP) -> bool:
  return EGPU_ROUTE.update(started, params)


PROCS = [
  PythonProcess("egpu_manager", "dragonpilot.egpu.cache_manager", always_run, enabled=not PC),
  NativeProcess("modeld_egpu", "dragonpilot/egpu", [executable, "./modeld_egpu.py"],
                and_(only_onroad, _egpu_model), enabled=not PC),
]
