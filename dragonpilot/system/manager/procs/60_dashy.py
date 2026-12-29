from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import always_run


PROCS = [
  PythonProcess("serverd", "dragonpilot.dashy.serverd", always_run),
  PythonProcess("dashyd", "dragonpilot.dashy.dashyd", always_run),
]
