import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.filter_simple import FirstOrderFilter

PARAM_REFRESH_FRAMES = 20

class LongBlend:
  def __init__(self):
    self.params = Params()
    self.frame = 0
    self.enabled = False
    self.ratio_filter = FirstOrderFilter(0.0, 0.25, DT_MDL)

  def is_enabled(self):
    return self.enabled

  def get_blend(self, v_ego, a_target_cruise, a_target_e2e):
    blendRatio = self.ratio_filter.x
    return float((1 - blendRatio) * a_target_cruise + blendRatio * a_target_e2e)

  def update(self, sm):
    self.frame += 1
    if self.frame % PARAM_REFRESH_FRAMES == 0:
      self.enabled = self.params.get_bool("LongBlend")

    model = sm['modelV2']
    if sm.updated['modelV2']:
      meta = model.meta
      disengagePredictions = meta.disengagePredictions
      brakePressProbs = sum(disengagePredictions.brakePressProbs) / len(disengagePredictions.brakePressProbs)
      ratio = np.interp(brakePressProbs, [0.2, 0.4],[0.0, 1.0])
      self.ratio_filter.update(float(ratio))
