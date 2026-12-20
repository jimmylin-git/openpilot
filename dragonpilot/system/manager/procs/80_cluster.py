from openpilot.selfdrive.dp.cluster.cluster_config import CLUSTER_DISPLAY_MODE_PARAM, CLUSTER_DISPLAY_PRODUCT_IDS
from openpilot.system.manager.process import PythonProcess


def _cluster(started, params, CP) -> bool:
  return int(params.get(CLUSTER_DISPLAY_MODE_PARAM) or 0) in CLUSTER_DISPLAY_PRODUCT_IDS


PROCS = [
  PythonProcess("cluster_d", "openpilot.selfdrive.dp.cluster_autorun", _cluster),
]
