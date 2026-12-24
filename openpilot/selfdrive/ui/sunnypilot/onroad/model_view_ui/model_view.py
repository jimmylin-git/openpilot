import raylib_nb as rl

from openpilot.common.realtime import DT_MDL
from openpilot.common.filter_simple import FirstOrderFilter

from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.selfdrive.ui.ui_state import ui_state



class Model_View_Renderer(Widget):
  def __init__(self):
    super().__init__()
    self._font_bold: rl.Font = gui_app.font(FontWeight.BOLD)
    self._font_semi_bold: rl.Font = gui_app.font(FontWeight.SEMI_BOLD)

    #--- 一階梯通率波 ---
    self.engagedProb_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)
    self.desirePrediction_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)
    self.desireState_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)

    self.brakeDisengageProbs_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)
    self.gasDisengageProbs_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)
    self.steerOverrideProbs_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)
    self.gasPressProbs_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)
    self.brakePressProbs_filter = FirstOrderFilter(0.0, 0.15, DT_MDL)

  def _update_state(self) -> None:
    sm = ui_state.sm
    model = sm['modelV2']
    if sm.updated['modelV2']:
      meta = model.meta
      desirePrediction = sum(meta.desirePrediction) / len(meta.desirePrediction)
      desireState = sum(meta.desireState) / len(meta.desireState)
      self.engagedProb_filter.update(meta.engagedProb)
      self.desirePrediction_filter.update(desirePrediction)
      self.desireState_filter.update(desireState)

      disengagePredictions = meta.disengagePredictions
      brakeDisengageProbs = sum(disengagePredictions.brakeDisengageProbs) / len(disengagePredictions.brakeDisengageProbs)
      gasDisengageProbs = sum(disengagePredictions.gasDisengageProbs) / len(disengagePredictions.gasDisengageProbs)
      steerOverrideProbs = sum(disengagePredictions.steerOverrideProbs) / len(disengagePredictions.steerOverrideProbs)
      gasPressProbs = sum(disengagePredictions.gasPressProbs) / len(disengagePredictions.gasPressProbs)
      brakePressProbs = sum(disengagePredictions.brakePressProbs) / len(disengagePredictions.brakePressProbs)
      self.brakeDisengageProbs_filter.update(brakeDisengageProbs)
      self.gasDisengageProbs_filter.update(gasDisengageProbs)
      self.steerOverrideProbs_filter.update(steerOverrideProbs)
      self.gasPressProbs_filter.update(gasPressProbs)
      self.brakePressProbs_filter.update(brakePressProbs)


  def _render(self, rect: rl.Rectangle) -> None:
    # ------------------------------------------------------------
    # 色彩與視覺常數定義（直接放在函式內，無須額外修改 __init__）
    # ------------------------------------------------------------
    bg_color = rl.Color(18, 22, 28, 205)            # 卡片深色半透明底色
    border_color = rl.Color(120, 135, 155, 110)     # 卡片外框低對比冷灰線
    title_color = rl.Color(235, 240, 248, 240)      # 標題文字顏色
    muted_text_color = rl.Color(170, 180, 195, 210) # 刻度與副標題顏色
    val_text_color = rl.Color(240, 244, 250, 245)   # 一般數值文字顏色
    label_color = rl.Color(200, 210, 222, 230)      # 底部雙行標籤顏色
    trough_color = rl.Color(55, 62, 74, 150)        # 長條底槽顏色（代表 100% 滿格）
    grid_color = rl.Color(150, 165, 185, 55)        # 25% / 75% 水平格線
    mid_grid_color = rl.Color(175, 190, 210, 105)   # 50% 中線（視覺加亮）
    base_line_color = rl.Color(190, 202, 218, 155)  # 0% 底部基準線
    divider_color = rl.Color(145, 160, 180, 125)    # 狀態/意圖 與 踏板/接管 的分組虛線
    brake_alert_border = rl.Color(255, 235, 225, 235)  # 煞車超過閾值時的細亮外框

    brake_alert_threshold = 0.50  # 煞車機率高亮閾值（50%）

    # ------------------------------------------------------------
    # 繪製背景卡片與外框（依最短邊換算固定像素圓角比例）
    # ------------------------------------------------------------
    corner_radius_px = 12.0
    min_dim = min(rect.width, rect.height)
    roundness = min(1.0, (2.0 * corner_radius_px) / min_dim)
    rl.draw_rectangle_rounded(rect, roundness, 12, bg_color)
    rl.draw_rectangle_rounded_lines_ex(rect, roundness, 12, 1.5, border_color)

    # ------------------------------------------------------------
    # 計算內距與可用繪製範圍
    # ------------------------------------------------------------
    pad_x = min(16.0, rect.width * 0.05)
    pad_y = min(12.0, rect.height * 0.05)
    inner_x = rect.x + pad_x
    inner_y = rect.y + pad_y
    inner_w = rect.width - pad_x * 2.0
    inner_h = rect.height - pad_y * 2.0

    # ------------------------------------------------------------
    # 定義 8 欄指標資料（煞車相鄰、油門相鄰，方便觀察 E2E 減速）
    # 格式：(第一行標籤, 第二行標籤, 濾波數值, 一般色, 高亮色, 是否為煞車欄)
    # ------------------------------------------------------------
    bars = (
      ("Eng", "Prob", self.engagedProb_filter.x, rl.Color(64, 196, 255, 235), None, False),
      ("Des", "Pred", self.desirePrediction_filter.x, rl.Color(175, 155, 215, 220), None, False),
      ("Des", "State", self.desireState_filter.x, rl.Color(130, 155, 190, 220), None, False),
      ("Brk", "Press", self.brakePressProbs_filter.x, rl.Color(235, 70, 70, 240), rl.Color(255, 95, 95, 255), True),
      ("Brk", "Dis", self.brakeDisengageProbs_filter.x, rl.Color(245, 125, 50, 235), rl.Color(255, 155, 70, 255), True),
      ("Gas", "Press", self.gasPressProbs_filter.x, rl.Color(65, 200, 120, 235), None, False),
      ("Gas", "Dis", self.gasDisengageProbs_filter.x, rl.Color(55, 185, 175, 235), None, False),
      ("Str", "Ovr", self.steerOverrideProbs_filter.x, rl.Color(240, 195, 65, 235), None, False),
    )

    num_bars = len(bars)
    slot_w = inner_w / num_bars
    # 間距預設佔單欄寬度 28%，最小 4px；極窄視窗下縮減間距以保留長條寬度
    gap = max(4.0, slot_w * 0.28)
    if gap >= slot_w - 2.0:
      gap = slot_w * 0.25
    bar_w = max(1.0, slot_w - gap)

    # ------------------------------------------------------------
    # 依視窗比例計算字型大小與垂直分區座標
    # ------------------------------------------------------------
    title_size = int(max(12, min(24, inner_h * 0.08)))
    val_size = int(max(11, min(22, min(slot_w * 0.28, inner_h * 0.07))))
    label_size = int(max(10, min(18, min(slot_w * 0.24, inner_h * 0.06))))

    header_h = title_size + 6.0
    header_gap = 4.0
    val_h = val_size + 4.0
    val_gap = 3.0
    label_gap = 5.0
    line_gap = 2.0
    label_h = label_size * 2.0 + line_gap

    plot_top = inner_y + header_h + header_gap + val_h + val_gap
    plot_bottom = inner_y + inner_h - label_h - label_gap
    plot_h = plot_bottom - plot_top
    if plot_h <= 4.0:
      return

    # ------------------------------------------------------------
    # 繪製標題列（左側標題、右側 0-100% 刻度提示）
    # ------------------------------------------------------------
    title_text = "E2E Model Prob"
    scale_text = "0-100%"
    title_sz = measure_text_cached(self._font_semi_bold, title_text, title_size)
    scale_sz = measure_text_cached(self._font_semi_bold, scale_text, max(10, title_size - 2))
    rl.draw_text_ex(
      self._font_semi_bold,
      title_text,
      rl.Vector2(inner_x, inner_y + (header_h - title_sz.y) * 0.5),
      title_size,
      0.0,
      title_color,
    )
    rl.draw_text_ex(
      self._font_semi_bold,
      scale_text,
      rl.Vector2(inner_x + inner_w - scale_sz.x, inner_y + (header_h - scale_sz.y) * 0.5),
      max(10, title_size - 2),
      0.0,
      muted_text_color,
    )

    # ------------------------------------------------------------
    # 繪製水平參考格線（25% / 50% / 75%）與 0% 基準底線
    # ------------------------------------------------------------
    for level in (0.25, 0.50, 0.75):
      gy = plot_bottom - plot_h * level
      is_mid = (level == 0.50)
      rl.draw_line_ex(
        rl.Vector2(inner_x, gy),
        rl.Vector2(inner_x + inner_w, gy),
        1.2 if is_mid else 1.0,
        mid_grid_color if is_mid else grid_color,
      )

    rl.draw_line_ex(
      rl.Vector2(inner_x, plot_bottom),
      rl.Vector2(inner_x + inner_w, plot_bottom),
      1.5,
      base_line_color,
    )

    # ------------------------------------------------------------
    # 在第 3 欄（Des State）與第 4 欄（Brk Press）之間繪製分組虛線
    # ------------------------------------------------------------
    div_x = inner_x + 3.0 * slot_w
    dash_len = 5.0
    dash_gap = 4.0
    cur_y = plot_top
    while cur_y < plot_bottom:
      seg_end = min(plot_bottom, cur_y + dash_len)
      rl.draw_line_ex(
        rl.Vector2(div_x, cur_y),
        rl.Vector2(div_x, seg_end),
        1.0,
        divider_color,
      )
      cur_y += dash_len + dash_gap

    # ------------------------------------------------------------
    # 逐欄繪製底槽、由下往上的機率長條、頂部百分比與底部雙行標籤
    # ------------------------------------------------------------
    for idx, (lbl1, lbl2, raw_val, base_color, hi_color, is_brake) in enumerate(bars):
      # 轉為 float 並防範 NaN（無須額外 import math），再夾限於 [0.0, 1.0]
      val = float(raw_val)
      val = 0.0 if val != val else max(0.0, min(1.0, val))

      slot_left = inner_x + idx * slot_w
      bar_x = slot_left + gap * 0.5
      center_x = slot_left + slot_w * 0.5

      # 繪製長條灰色底槽
      trough_rect = rl.Rectangle(bar_x, plot_top, bar_w, plot_h)
      rl.draw_rectangle_rec(trough_rect, trough_color)

      # 判斷煞車欄位是否超過高亮閾值
      is_alert = is_brake and (val >= brake_alert_threshold) and (hi_color is not None)
      fill_color = hi_color if is_alert else base_color

      # 繪製由下往上填充的機率長條
      fill_h = plot_h * val
      if fill_h > 0.5:
        fill_rect = rl.Rectangle(bar_x, plot_bottom - fill_h, bar_w, fill_h)
        rl.draw_rectangle_rec(fill_rect, fill_color)
        # 煞車高閾值時加上細亮外框，強化餘光辨識度
        if is_alert and fill_h >= 2.0:
          rl.draw_rectangle_lines_ex(fill_rect, 1.5, brake_alert_border)

      # 繪製長條正上方的置中百分比數值
      val_text = f"{val * 100.0:.0f}%"
      val_sz = measure_text_cached(self._font_bold, val_text, val_size)
      val_y = plot_top - val_gap - val_sz.y
      rl.draw_text_ex(self._font_bold, val_text, rl.Vector2(center_x - val_sz.x * 0.5, val_y), val_size, 0.0, hi_color if is_alert else val_text_color)

      # 繪製底部置中雙行簡短標籤
      lbl1_sz = measure_text_cached(self._font_semi_bold, lbl1, label_size)
      lbl2_sz = measure_text_cached(self._font_semi_bold, lbl2, label_size)
      lbl1_y = plot_bottom + label_gap
      lbl2_y = lbl1_y + label_size + line_gap
      rl.draw_text_ex(self._font_semi_bold, lbl1, rl.Vector2(center_x - lbl1_sz.x * 0.5, lbl1_y), label_size, 0.0, label_color)
      rl.draw_text_ex(self._font_semi_bold, lbl2, rl.Vector2(center_x - lbl2_sz.x * 0.5, lbl2_y), label_size, 0.0, label_color)
