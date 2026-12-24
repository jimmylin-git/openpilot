#!/usr/bin/env python3
"""
GPS-INS 離線回放與修正參數對比視覺化工具（CandyPilot / openpilot）。

功能特色：
1. 支援單一 rlog 檔或整個 route 資料夾（多段 segment 自動排序串接）。
2. 支援單次回放，或一鍵「冷啟動 vs 熱機預載」雙輪對比（--compare-cold-warm），
   亦可指定自訂基準／實驗組 JSON 參數檔進行對照。
3. 產出單檔互動式 HTML（Leaflet 地圖 + 參數收斂時間軸圖表 + 統計總覽面板）：
   - 地圖上標註原始 GPS、融合軌跡（對照組／實驗組）、斷訊真實區間、高架匝道點、
     單步異常跳變點（> 5m），以及定時／事件「修正參數標記點」（點擊顯示當下
     wheel_speed_scale、wheel_speed_offset、liveLatency、樣本數、車速與誤差）。
   - 底部可折疊時間軸圖表繪製 scale / offset / liveLatency / positionError 隨時間變化，
     點擊圖表任意時間點可直接定位到地圖對應位置。

使用範例：
  # 1. 單次回放並匯出含修正參數標註的 HTML
  python3 openpilot/sunnypilot/selfdrive/locationd/tests/replay_gps_ins_compare.py \
    --rlog /data/replay/00000046--fc30aeab19 \
    --dropout 60:90 --dropout 600:630 --dropout 1200:1230 \
    --export-html params/replay_compare.html

  # 2. 冷啟動 vs 熱機預載（自動跑兩輪並在同一張 HTML 對比修正狀況）
  python3 openpilot/sunnypilot/selfdrive/locationd/tests/replay_gps_ins_compare.py \
    --rlog /data/replay/00000091--1eebbc29ab \
    --dropout 60:90 --dropout 600:630 --dropout 1200:1230 \
    --compare-cold-warm \
    --export-html params/cold_vs_warm.html
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


# ==============================================================================
# 離線 Params 模擬器（相容 str 與 dict / ParamKeyType.JSON）
# ==============================================================================
class MemoryParamsBackend:
  """離線回放專用 Params 後端，避免污染車機真實 Params，並同時相容 str 與 dict 寫入。"""

  def __init__(self, initial_data: dict[str, Any] | None = None, json_path: str | None = None):
    self._data: dict[str, Any] = {}
    self.json_path = json_path
    if json_path and os.path.exists(json_path):
      try:
        with open(json_path, "r", encoding="utf-8") as f:
          loaded = json.load(f)
          if isinstance(loaded, dict):
            self._data.update(loaded)
      except (OSError, json.JSONDecodeError):
        pass
    if initial_data:
      self._data.update(initial_data)

  def get(self, key: str, return_default: bool = False) -> Any:
    val = self._data.get(key)
    if val is None and return_default:
      return None
    return val

  def put(self, key: str, value: Any) -> None:
    self._data[key] = value
    if self.json_path:
      parent = os.path.dirname(os.path.abspath(self.json_path))
      if parent:
        os.makedirs(parent, exist_ok=True)
      with open(self.json_path, "w", encoding="utf-8") as f:
        json.dump(self._data, f, ensure_ascii=False, indent=2)

  def snapshot(self) -> dict[str, Any]:
    return json.loads(json.dumps(self._data, ensure_ascii=False))


# ==============================================================================
# Route / Segment 路徑解析
# ==============================================================================
def _extract_segment_index(name: str) -> int | None:
  m = re.search(r"--(\d+)$", name)
  if m:
    return int(m.group(1))
  if name.isdigit():
    return int(name)
  return None


def _pick_log_in_dir(seg_dir: str) -> str | None:
  for candidate in ("rlog.zst", "rlog.bz2", "rlog", "qlog.zst", "qlog.bz2", "qlog"):
    full = os.path.join(seg_dir, candidate)
    if os.path.isfile(full):
      return full
  return None


def resolve_rlog_files(rlog_path: str, segment_slice: tuple[int, int] | None = None) -> list[str]:
  """解析單一 rlog 檔或 route 目錄，回傳依 segment 編號排序的檔案清單。"""
  if os.path.isfile(rlog_path):
    return [rlog_path]
  if not os.path.isdir(rlog_path):
    raise FileNotFoundError(f"找不到指定的 rlog 檔案或目錄：{rlog_path}")

  direct_log = _pick_log_in_dir(rlog_path)
  entries = sorted(os.listdir(rlog_path))
  indexed: list[tuple[int, str]] = []
  for name in entries:
    sub = os.path.join(rlog_path, name)
    if not os.path.isdir(sub):
      continue
    seg_idx = _extract_segment_index(name)
    if seg_idx is None:
      continue
    log_file = _pick_log_in_dir(sub)
    if log_file is not None:
      indexed.append((seg_idx, log_file))

  if indexed:
    indexed.sort(key=lambda item: item[0])
    if segment_slice is not None:
      s_start, s_end = segment_slice
      indexed = [(idx, path) for idx, path in indexed if s_start <= idx < s_end]
    if not indexed:
      raise FileNotFoundError(f"在 {rlog_path} 的範圍 {segment_slice} 內找不到任何 segment log。")
    return [path for _, path in indexed]

  if direct_log is not None:
    return [direct_log]

  raise FileNotFoundError(f"在 {rlog_path} 下找不到 rlog / qlog 檔案。")


def _parse_segment_slice(raw: str | None) -> tuple[int, int] | None:
  if not raw:
    return None
  parts = raw.split(":")
  if len(parts) != 2:
    raise ValueError(f"無效的 --segments 格式 '{raw}'，應為 START:END（例如 0:10）")
  s, e = int(parts[0]), int(parts[1])
  if e <= s:
    raise ValueError(f"--segments 結束值必須大於起始值：{raw}")
  return (s, e)


def _parse_dropout_windows(raw_windows: list[str]) -> list[tuple[float, float]]:
  windows: list[tuple[float, float]] = []
  for item in raw_windows:
    parts = item.split(":")
    if len(parts) != 2:
      raise ValueError(f"無效的 --dropout 格式 '{item}'，應為 START:END（例如 60:90）")
    s, e = float(parts[0]), float(parts[1])
    if e <= s:
      raise ValueError(f"--dropout 結束時間必須大於起始時間：{item}")
    windows.append((s, e))
  return windows


# ==============================================================================
# 單輪離線回放資料結構與核心流程
# ==============================================================================
@dataclass
class RunResult:
  label: str
  color: str
  route_path: str
  num_segments: int
  fused_pts: list[dict[str, Any]]
  raw_gps_pts: list[dict[str, Any]]
  dropout_gt_pts: list[dict[str, Any]]
  dropout_windows: list[tuple[float, float]]
  dropout_window_stats: list[dict[str, Any]]
  dropout_overall: dict[str, Any]
  param_timeline: list[dict[str, Any]]
  param_markers: list[dict[str, Any]]
  jump_events: list[dict[str, Any]]
  ramp_pts: list[list[float]]
  initial_params: dict[str, Any]
  final_params: dict[str, Any]
  pos_err_mean_m: float | None
  pos_err_p95_m: float | None


def _dist_m_fast(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  r = 6378137.0
  dn = math.radians(lat2 - lat1) * r
  de = math.radians(lon2 - lon1) * r * math.cos(math.radians(lat1))
  return math.hypot(de, dn)


def _interp_enu_at_time(fuser: Any, t_target: float, fallback_e: float, fallback_n: float) -> tuple[float, float]:
  """從 fuser.history 以線性內插取得延遲對齊後的 (E, N) 位置。"""
  hist = getattr(fuser, "history", None)
  if not hist:
    return fallback_e, fallback_n
  prev_e = None
  for entry in reversed(hist):
    if entry.t <= t_target:
      if prev_e is None:
        return float(entry.x[0]), float(entry.x[1])
      dt = prev_e.t - entry.t
      if dt > 1e-6:
        alpha = max(0.0, min(1.0, (t_target - entry.t) / dt))
        e = float(entry.x[0]) * (1.0 - alpha) + float(prev_e.x[0]) * alpha
        n = float(entry.x[1]) * (1.0 - alpha) + float(prev_e.x[1]) * alpha
        return e, n
      return float(entry.x[0]), float(entry.x[1])
    prev_e = entry
  oldest = hist[0]
  return float(oldest.x[0]), float(oldest.x[1])


def _extract_gyro_bias(fuser: Any) -> tuple[float, float]:
  """若 fuser.x 具備 ESKF 狀態向量，讀取 bg_z / bg_y（deg/s）。"""
  x = getattr(fuser, "x", None)
  if x is not None and len(x) >= 7:
    return math.degrees(float(x[5])), math.degrees(float(x[6]))
  return 0.0, 0.0


def _create_fuser(params_backend: Any | None) -> Any:
  """相容新舊版 GpsInsFuser.__init__ 簽章（含是否接受 params_backend 參數）。"""
  from openpilot.sunnypilot.selfdrive.locationd.gps_ins_fuser import GpsInsFuser  # type: ignore

  sig = inspect.signature(GpsInsFuser.__init__)
  if "params_backend" in sig.parameters:
    return GpsInsFuser(params_backend=params_backend)
  fuser = GpsInsFuser()
  if params_backend is not None and hasattr(fuser, "params_backend"):
    fuser.params_backend = params_backend
    if hasattr(fuser, "_load_live_params"):
      fuser._load_live_params()
  return fuser


def run_single_replay(
  rlog_path: str,
  rlog_files: list[str],
  dropout_windows: list[tuple[float, float]],
  label: str,
  color: str,
  params_backend: MemoryParamsBackend | None = None,
  marker_interval_sec: float = 60.0,
  timeline_hz: float = 1.0,
  jump_threshold_m: float = 5.0,
) -> tuple[RunResult, dict[str, Any]]:
  """執行單輪離線回放，收集軌跡、延遲對齊斷訊誤差與完整修正參數歷程。"""
  try:
    from openpilot.tools.lib.logreader import LogReader  # type: ignore
    from openpilot.sunnypilot.selfdrive.locationd.gps_ins_fuser import (  # type: ignore
      CameraOdometrySample,
      CarStateSample,
      DeviceMotionSample,
      GpsMeasurement,
    )
  except ImportError as exc:
    raise RuntimeError(
      "找不到 openpilot / CandyPilot 環境套件，請在 openpilot 環境下執行 --rlog 回放。"
    ) from exc

  fuser = _create_fuser(params_backend)
  init_st = fuser.get_state()
  initial_params = {
    "scale": round(float(init_st.wheel_speed_scale), 5),
    "offset": round(float(init_st.wheel_speed_offset), 4),
    "offset_samples": int(init_st.live_offset_samples),
    "latency_ms": round(float(init_st.gps_latency_sec) * 1000.0, 1),
    "latency_samples": int(init_st.live_latency_samples),
  }

  t0: float | None = None
  latest_car = CarStateSample(t=0.0, v_ego=0.0)
  latest_cam: Any = None

  fused_pts: list[dict[str, Any]] = []
  raw_gps_pts: list[dict[str, Any]] = []
  dropout_gt_pts: list[dict[str, Any]] = []
  dropout_errors_by_win: list[list[float]] = [[] for _ in dropout_windows]

  param_timeline: list[dict[str, Any]] = []
  param_markers: list[dict[str, Any]] = []
  jump_events: list[dict[str, Any]] = []
  ramp_pts: list[list[float]] = []

  last_timeline_t = -1e9
  timeline_dt = 1.0 / max(0.1, timeline_hz)
  next_marker_t = 0.0
  prev_in_dropout = False
  prev_lat: float | None = None
  prev_lon: float | None = None
  first_learned_marked = False

  def _make_marker(rel_t: float, st: Any, tag: str, kind: str, extra: str = "") -> dict[str, Any]:
    bg_z_dps, bg_y_dps = _extract_gyro_bias(fuser)
    return {
      "t": round(rel_t, 1),
      "lat": round(float(st.lat), 7),
      "lon": round(float(st.lon), 7),
      "alt": round(float(st.alt), 1),
      "speed_kmh": round(float(st.speed_mps) * 3.6, 1),
      "scale": round(float(st.wheel_speed_scale), 5),
      "offset": round(float(st.wheel_speed_offset), 4),
      "offset_samples": int(st.live_offset_samples),
      "latency_ms": round(float(st.gps_latency_sec) * 1000.0, 1),
      "latency_samples": int(st.live_latency_samples),
      "pos_err": round(float(st.position_error_m), 2) if math.isfinite(st.position_error_m) else None,
      "h_std": round(float(st.horizontal_std_m), 2),
      "bg_z_dps": round(bg_z_dps, 3),
      "bg_y_dps": round(bg_y_dps, 3),
      "tag": tag,
      "kind": kind,
      "extra": extra,
    }

  print(f"\n[{label}] 開始回放 {len(rlog_files)} 段 segment...")
  for seg_i, seg_file in enumerate(rlog_files, start=1):
    print(f"  [{label}] ({seg_i}/{len(rlog_files)}) {seg_file}")
    lr = LogReader(seg_file)
    for msg in lr:
      which = msg.which()
      t = msg.logMonoTime * 1e-9
      if t0 is None:
        t0 = t
      rel_t = t - t0

      if which == "carParams":
        fuser.update_vehicle_params(wheelbase=msg.carParams.wheelbase)
      elif which == "vehicleParameters":
        vp = msg.vehicleParameters
        fuser.update_vehicle_params(steer_ratio=vp.steerRatio, angle_offset_deg=vp.angleOffsetDeg)
      elif which == "extrinsicsCalibration":
        rpy = list(msg.extrinsicsCalibration.rpyCalib)
        if len(rpy) == 3:
          fuser.update_extrinsics((float(rpy[0]), float(rpy[1]), float(rpy[2])))
      elif which == "carState":
        cs = msg.carState
        ws = cs.wheelSpeeds
        wheel_tuple = (float(ws.fl), float(ws.fr), float(ws.rl), float(ws.rr)) if ws is not None else None
        latest_car = CarStateSample(
          t=t,
          v_ego=float(cs.vEgo),
          wheel_speeds=wheel_tuple,
          standstill=bool(cs.standstill),
          gear_shifter=str(cs.gearShifter),
          steering_angle_deg=float(cs.steeringAngleDeg),
          a_ego=float(cs.aEgo),
        )
      elif which == "cameraOdometry":
        co = msg.cameraOdometry
        trans = list(co.trans)
        rot = list(co.rot)
        if len(trans) >= 3 and len(rot) >= 3:
          latest_cam = CameraOdometrySample(
            t=t,
            v_forward=float(trans[0]),
            v_up=-float(trans[2]),
            pitch_rate=float(rot[1]),
            yaw_rate_cw=float(rot[2]),
            valid=bool(msg.valid),
          )
      elif which in ("gpsLocation", "gpsLocationExternal"):
        g = getattr(msg, which)
        gps_sample = GpsMeasurement(
          t=t,
          lat=float(g.latitude),
          lon=float(g.longitude),
          alt=float(g.altitude),
          bearing_deg=float(g.bearingDeg),
          speed=float(g.speed),
          horizontal_accuracy=float(g.horizontalAccuracy),
          vertical_accuracy=float(g.verticalAccuracy),
          bearing_accuracy_deg=float(g.bearingAccuracyDeg),
          speed_accuracy=float(g.speedAccuracy),
          has_fix=bool(g.hasFix),
          source=which,
          latency=None,
        )
        if gps_sample.has_fix and abs(gps_sample.lat) <= 90.0 and abs(gps_sample.lon) <= 180.0:
          raw_gps_pts.append({"t": rel_t, "lat": gps_sample.lat, "lon": gps_sample.lon, "alt": gps_sample.alt})

        matched_win_idx = next((idx for idx, (s, e) in enumerate(dropout_windows) if s <= rel_t <= e), None)
        if matched_win_idx is not None:
          if gps_sample.has_fix and fuser.initialized and fuser.enu_frame is not None:
            dropout_gt_pts.append({
              "t": rel_t,
              "lat": gps_sample.lat,
              "lon": gps_sample.lon,
              "alt": gps_sample.alt,
              "win_idx": matched_win_idx,
            })
            st = fuser.get_state(t)
            lat_sec = float(fuser.get_latency_state(gps_sample.source).latency_sec)
            pred_e, pred_n = _interp_enu_at_time(fuser, t - lat_sec, st.enu_e, st.enu_n)
            gt_enu = fuser.enu_frame.geodetic_to_enu(gps_sample.lat, gps_sample.lon, gps_sample.alt)
            err_2d = math.hypot(pred_e - float(gt_enu[0]), pred_n - float(gt_enu[1]))
            dropout_errors_by_win[matched_win_idx].append(err_2d)
        elif msg.valid:
          fuser.update_gps(gps_sample)

      elif which == "deviceMotion":
        dm_raw = msg.deviceMotion
        w = dm_raw.angularVelocityDevice
        o = dm_raw.orientationNED
        orient = (
          (float(o.x), float(o.y), float(o.z))
          if (o.valid and math.isfinite(o.x) and math.isfinite(o.y) and math.isfinite(o.z))
          else None
        )
        dm = DeviceMotionSample(
          t=t,
          angular_velocity_device=(float(w.x), float(w.y), float(w.z)),
          orientation_ned=orient,
          valid=bool(msg.valid),
        )
        fuser.predict(dm, latest_car, cam_odom=latest_cam)
        st = fuser.get_state(t)
        if not st.valid:
          continue

        fused_pts.append({
          "t": rel_t,
          "lat": float(st.lat),
          "lon": float(st.lon),
          "alt": float(st.alt),
          "pos_err": float(st.position_error_m),
        })

        if abs(st.delta_alt_15s_m) >= 4.0 and (len(fused_pts) % 5 == 0):
          ramp_pts.append([round(float(st.lat), 7), round(float(st.lon), 7)])

        # 單步跳變偵測
        if prev_lat is not None and prev_lon is not None:
          step_m = _dist_m_fast(prev_lat, prev_lon, float(st.lat), float(st.lon))
          if step_m >= jump_threshold_m:
            jump_events.append({
              **_make_marker(rel_t, st, f"跳變 {step_m:.1f} m", "jump", f"單步位置修正 {step_m:.2f} m"),
              "jump_m": round(step_m, 2),
            })
        prev_lat, prev_lon = float(st.lat), float(st.lon)

        # 時間軸降採樣紀錄（預設 1Hz）
        if rel_t - last_timeline_t >= timeline_dt:
          last_timeline_t = rel_t
          bg_z_dps, _ = _extract_gyro_bias(fuser)
          param_timeline.append({
            "t": round(rel_t, 1),
            "lat": round(float(st.lat), 6),
            "lon": round(float(st.lon), 6),
            "v": round(float(st.speed_mps) * 3.6, 1),
            "scale": round(float(st.wheel_speed_scale), 5),
            "offset": round(float(st.wheel_speed_offset), 4),
            "lat_ms": round(float(st.gps_latency_sec) * 1000.0, 1),
            "err": round(float(st.position_error_m), 2) if math.isfinite(st.position_error_m) else None,
            "bg_z": round(bg_z_dps, 3),
          })

        # 關鍵事件標記：首次開始學習 liveOffset
        if not first_learned_marked and st.live_offset_samples > initial_params["offset_samples"]:
          first_learned_marked = True
          param_markers.append(_make_marker(rel_t, st, "開始學習 liveOffset", "event"))

        # 關鍵事件標記：進出斷訊區間
        in_dropout = any(s <= rel_t <= e for s, e in dropout_windows)
        if in_dropout and not prev_in_dropout:
          param_markers.append(_make_marker(rel_t, st, "進入 GPS 斷訊", "dropout_start"))
        elif not in_dropout and prev_in_dropout:
          param_markers.append(_make_marker(rel_t, st, "GPS 斷訊復歸", "dropout_end"))
        prev_in_dropout = in_dropout

        # 定時修正參數檢查點
        if rel_t >= next_marker_t:
          param_markers.append(_make_marker(rel_t, st, f"t={int(rel_t)}s", "periodic"))
          next_marker_t = rel_t + marker_interval_sec

  if hasattr(fuser, "save_live_params"):
    fuser.save_live_params(force=True)
  final_st = fuser.get_state()
  if fused_pts and final_st.valid:
    param_markers.append(_make_marker(fused_pts[-1]["t"], final_st, "終點最終收斂", "final"))

  final_params = {
    "scale": round(float(final_st.wheel_speed_scale), 5),
    "offset": round(float(final_st.wheel_speed_offset), 4),
    "offset_samples": int(final_st.live_offset_samples),
    "latency_ms": round(float(final_st.gps_latency_sec) * 1000.0, 1),
    "latency_samples": int(final_st.live_latency_samples),
  }

  valid_errs = [p["pos_err"] for p in fused_pts if math.isfinite(p["pos_err"])]
  pos_err_mean = round(float(np.mean(valid_errs)), 2) if valid_errs else None
  pos_err_p95 = round(float(np.percentile(valid_errs, 95)), 2) if valid_errs else None

  win_stats: list[dict[str, Any]] = []
  all_drop_errs: list[float] = []
  for (s, e), errs in zip(dropout_windows, dropout_errors_by_win):
    all_drop_errs.extend(errs)
    win_stats.append({
      "window": f"{s:.0f}–{e:.0f}s",
      "start": s,
      "end": e,
      "count": len(errs),
      "rmse": round(float(np.sqrt(np.mean(np.square(errs)))), 2) if errs else None,
      "p95": round(float(np.percentile(errs, 95)), 2) if errs else None,
      "max": round(float(max(errs)), 2) if errs else None,
    })

  dropout_overall = {
    "count": len(all_drop_errs),
    "rmse": round(float(np.sqrt(np.mean(np.square(all_drop_errs)))), 2) if all_drop_errs else None,
    "p95": round(float(np.percentile(all_drop_errs, 95)), 2) if all_drop_errs else None,
    "max": round(float(max(all_drop_errs)), 2) if all_drop_errs else None,
  }

  saved_snapshot = params_backend.snapshot() if params_backend is not None else {}
  res = RunResult(
    label=label,
    color=color,
    route_path=rlog_path,
    num_segments=len(rlog_files),
    fused_pts=fused_pts,
    raw_gps_pts=raw_gps_pts,
    dropout_gt_pts=dropout_gt_pts,
    dropout_windows=dropout_windows,
    dropout_window_stats=win_stats,
    dropout_overall=dropout_overall,
    param_timeline=param_timeline,
    param_markers=param_markers,
    jump_events=jump_events,
    ramp_pts=ramp_pts,
    initial_params=initial_params,
    final_params=final_params,
    pos_err_mean_m=pos_err_mean,
    pos_err_p95_m=pos_err_p95,
  )
  _print_run_summary(res)
  return res, saved_snapshot


def _print_run_summary(res: RunResult) -> None:
  print("=" * 72)
  print(f"[{res.label}] 回放完成：{res.route_path}（共 {res.num_segments} 段 segment）")
  print(f"  有效融合點數：{len(res.fused_pts)} | 原始 GPS 點數：{len(res.raw_gps_pts)} | 跳變事件(>5m)：{len(res.jump_events)}")
  print(
    f"  初始參數：scale={res.initial_params['scale']:.5f}, offset={res.initial_params['offset']:+.4f} m/s, "
    f"latency={res.initial_params['latency_ms']:.1f} ms"
  )
  print(
    f"  最終參數：scale={res.final_params['scale']:.5f}, offset={res.final_params['offset']:+.4f} m/s "
    f"(n={res.final_params['offset_samples']}), latency={res.final_params['latency_ms']:.1f} ms "
    f"(n={res.final_params['latency_samples']})"
  )
  if res.pos_err_mean_m is not None:
    print(f"  GPS-INS 2D 誤差：平均={res.pos_err_mean_m:.2f} m | P95={res.pos_err_p95_m:.2f} m")
  if res.dropout_overall["count"] > 0:
    ov = res.dropout_overall
    print(f"  [GPS 斷訊壓力測試（延遲對齊）] 整體 RMSE={ov['rmse']:.2f} m | P95={ov['p95']:.2f} m | 最大漂移={ov['max']:.2f} m")
    for ws in res.dropout_window_stats:
      if ws["count"] > 0:
        print(f"    區間 {ws['window']}: 點數={ws['count']} | RMSE={ws['rmse']:.2f} m | 最大漂移={ws['max']:.2f} m")
  print("=" * 72)


# ==============================================================================
# HTML 互動比對地圖與修正參數視覺化匯出
# ==============================================================================
def _downsample_track(pts: list[dict[str, Any]], max_points: int = 12000) -> list[list[float]]:
  if not pts:
    return []
  step = max(1, len(pts) // max_points)
  coords = [[round(p["lat"], 7), round(p["lon"], 7)] for p in pts[::step]]
  last = [round(pts[-1]["lat"], 7), round(pts[-1]["lon"], 7)]
  if coords[-1] != last:
    coords.append(last)
  return coords


def export_comparison_html(filepath: str, runs: list[RunResult]) -> None:
  """產出單檔互動式 HTML（Leaflet 地圖 + 修正參數標記點 + 時間軸曲線 + 對比面板）。"""
  if not runs:
    raise ValueError("至少需要一筆回放結果才能匯出 HTML。")

  primary = runs[-1]
  center = (
    [round(primary.fused_pts[0]["lat"], 7), round(primary.fused_pts[0]["lon"], 7)]
    if primary.fused_pts
    else [22.728, 120.306]
  )
  raw_coords = [[round(p["lat"], 7), round(p["lon"], 7)] for p in primary.raw_gps_pts]

  # 將斷訊 GT 依區間分組，避免 Leaflet polyline 跨段連線
  gt_groups: dict[int, list[list[float]]] = {}
  for p in primary.dropout_gt_pts:
    gt_groups.setdefault(int(p.get("win_idx", 0)), []).append([round(p["lat"], 7), round(p["lon"], 7)])
  gt_segments = [gt_groups[k] for k in sorted(gt_groups.keys())]

  payload = {
    "center": center,
    "route": primary.route_path,
    "num_segments": primary.num_segments,
    "dropout_windows": [[s, e] for s, e in primary.dropout_windows],
    "raw_coords": raw_coords,
    "gt_segments": gt_segments,
    "ramp_pts": primary.ramp_pts,
    "runs": [
      {
        "label": r.label,
        "color": r.color,
        "dashed": (idx == 0 and len(runs) > 1),
        "coords": _downsample_track(r.fused_pts),
        "initial_params": r.initial_params,
        "final_params": r.final_params,
        "pos_err_mean_m": r.pos_err_mean_m,
        "pos_err_p95_m": r.pos_err_p95_m,
        "dropout_overall": r.dropout_overall,
        "dropout_window_stats": r.dropout_window_stats,
        "timeline": r.param_timeline,
        "markers": r.param_markers,
        "jumps": r.jump_events,
      }
      for idx, r in enumerate(runs)
    ],
  }

  html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <title>GPS-INS 離線回放與修正參數對比地圖</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{ height: 100%; margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif; background: #0f172a; color: #e2e8f0; overflow: hidden; }}
    #app {{ display: flex; flex-direction: column; height: 100vh; width: 100vw; }}
    #map-wrap {{ position: relative; flex: 1; min-height: 260px; }}
    #map {{ height: 100%; width: 100%; }}

    .hud-panel {{
      position: absolute; top: 12px; left: 52px; z-index: 900;
      width: min(460px, calc(100vw - 70px)); max-height: calc(100% - 24px); overflow-y: auto;
      background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(8px);
      border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 10px;
      padding: 12px 14px; font-size: 12px; line-height: 1.5;
      box-shadow: 0 8px 24px rgba(0,0,0,0.35);
    }}
    .hud-panel.collapsed .hud-body {{ display: none; }}
    .hud-header {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; cursor: pointer; }}
    .hud-title {{ font-weight: 700; font-size: 14px; color: #f8fafc; }}
    .hud-sub {{ font-size: 11px; color: #94a3b8; word-break: break-all; margin-top: 2px; }}
    .btn-mini {{
      background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 6px;
      padding: 3px 8px; font-size: 11px; cursor: pointer;
    }}
    .btn-mini:hover {{ background: #334155; }}
    .btn-mini.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; }}

    table.stats {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 11.5px; }}
    table.stats th, table.stats td {{ padding: 4px 6px; border-bottom: 1px solid rgba(148,163,184,0.16); text-align: right; }}
    table.stats th:first-child, table.stats td:first-child {{ text-align: left; color: #cbd5e1; }}
    table.stats th {{ color: #94a3b8; font-weight: 600; }}
    .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
    .badge-good {{ color: #4ade80; font-weight: 600; }}
    .badge-warn {{ color: #fbbf24; font-weight: 600; }}
    .badge-bad {{ color: #f87171; font-weight: 600; }}

    #chart-dock {{
      height: 230px; background: #0f172a; border-top: 1px solid #1e293b;
      display: flex; flex-direction: column; padding: 8px 14px 10px;
    }}
    #chart-dock.collapsed {{ height: 38px; }}
    #chart-dock.collapsed #chart-canvas-wrap {{ display: none; }}
    .chart-toolbar {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }}
    .chart-tabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    #chart-canvas-wrap {{ position: relative; flex: 1; min-height: 0; }}
    #param-chart {{ width: 100%; height: 100%; display: block; cursor: crosshair; }}
    .chart-hint {{ font-size: 11px; color: #94a3b8; }}

    .leaflet-popup-content {{ font-size: 12px; line-height: 1.5; color: #0f172a; min-width: 210px; }}
    .popup-title {{ font-weight: 700; font-size: 13px; margin-bottom: 4px; border-bottom: 1px solid #e2e8f0; padding-bottom: 3px; }}
    .popup-grid {{ display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; }}
    .popup-k {{ color: #475569; }}
    .popup-v {{ font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }}
  </style>
</head>
<body>
<div id="app">
  <div id="map-wrap">
    <div id="map"></div>
    <div id="hud" class="hud-panel">
      <div class="hud-header" onclick="document.getElementById('hud').classList.toggle('collapsed')">
        <div>
          <div class="hud-title">GPS-INS 修正參數與斷訊對比面板</div>
          <div class="hud-sub" id="hud-route"></div>
        </div>
        <button class="btn-mini" type="button">收合 / 展開</button>
      </div>
      <div class="hud-body" id="hud-body"></div>
    </div>
  </div>

  <div id="chart-dock">
    <div class="chart-toolbar">
      <div class="chart-tabs" id="chart-tabs">
        <button class="btn-mini active" data-metric="scale">輪速比例 scale</button>
        <button class="btn-mini" data-metric="offset">輪速偏移 offset (m/s)</button>
        <button class="btn-mini" data-metric="lat_ms">GPS 延遲 liveLatency (ms)</button>
        <button class="btn-mini" data-metric="err">2D 誤差 positionError (m)</button>
        <button class="btn-mini" data-metric="bg_z">陀螺零偏 bg_z (°/s)</button>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="chart-hint" id="chart-readout">點擊圖表可同步定位至地圖</span>
        <button class="btn-mini" type="button" onclick="toggleDock()">收合圖表</button>
      </div>
    </div>
    <div id="chart-canvas-wrap">
      <canvas id="param-chart"></canvas>
    </div>
  </div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};

const map = L.map('map').setView(DATA.center, 15);
const googleRoad = L.tileLayer('https://mt1.google.com/vt/lyrs=m&x={{x}}&y={{y}}&z={{z}}', {{ maxZoom: 21, attribution: '&copy; Google Maps' }}).addTo(map);
const googleHybrid = L.tileLayer('https://mt1.google.com/vt/lyrs=y&x={{x}}&y={{y}}&z={{z}}', {{ maxZoom: 21, attribution: '&copy; Google Maps' }});
const nlscEmap = L.tileLayer('https://wmts.nlsc.gov.tw/wmts/EMAP/default/GoogleMapsCompatible/{{z}}/{{y}}/{{x}}', {{ maxZoom: 19, attribution: '&copy; NLSC' }});
const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 19, attribution: '&copy; Esri' }});

const overlays = {{}};
const boundsList = [];

if (DATA.raw_coords.length) {{
  const rawLayer = L.polyline(DATA.raw_coords, {{ color: '#94a3b8', weight: 2, opacity: 0.75 }}).addTo(map);
  overlays['原始 GPS 軌跡'] = rawLayer;
}}

if (DATA.gt_segments.length) {{
  const gtGroup = L.layerGroup().addTo(map);
  DATA.gt_segments.forEach((seg, idx) => {{
    if (seg.length) {{
      L.polyline(seg, {{ color: '#ef4444', weight: 4, dashArray: '6,6', opacity: 0.95 }})
        .bindTooltip(`斷訊壓力測試區間 #${{idx + 1}}（被遮蔽真實 GPS）`)
        .addTo(gtGroup);
    }}
  }});
  overlays['斷訊真實 GPS 區間'] = gtGroup;
}}

function markerStyle(kind, runColor) {{
  if (kind === 'jump') return {{ radius: 7, color: '#dc2626', fillColor: '#f87171', fillOpacity: 0.95, weight: 2 }};
  if (kind === 'dropout_start') return {{ radius: 6, color: '#b91c1c', fillColor: '#fca5a5', fillOpacity: 0.95, weight: 2 }};
  if (kind === 'dropout_end') return {{ radius: 6, color: '#047857', fillColor: '#6ee7b7', fillOpacity: 0.95, weight: 2 }};
  if (kind === 'event' || kind === 'final') return {{ radius: 6, color: '#1d4ed8', fillColor: '#93c5fd', fillOpacity: 0.95, weight: 2 }};
  return {{ radius: 4.5, color: '#0f172a', fillColor: runColor, fillOpacity: 0.9, weight: 1.5 }};
}}

function buildPopup(runLabel, m) {{
  const errStr = (m.pos_err === null || m.pos_err === undefined) ? 'N/A' : `${{m.pos_err.toFixed(2)}} m`;
  return `
    <div class="popup-title">${{runLabel}} · ${{m.tag}}</div>
    <div class="popup-grid">
      <span class="popup-k">時間 / 車速</span><span class="popup-v">${{m.t.toFixed(1)}} s · ${{m.speed_kmh.toFixed(1)}} km/h</span>
      <span class="popup-k">輪速比例 scale</span><span class="popup-v">${{m.scale.toFixed(5)}}</span>
      <span class="popup-k">輪速偏移 offset</span><span class="popup-v">${{m.offset >= 0 ? '+' : ''}}${{m.offset.toFixed(4)}} m/s</span>
      <span class="popup-k">liveOffset 樣本</span><span class="popup-v">${{m.offset_samples}}</span>
      <span class="popup-k">GPS 延遲</span><span class="popup-v">${{m.latency_ms.toFixed(1)}} ms (n=${{m.latency_samples}})</span>
      <span class="popup-k">2D 誤差 / σ_h</span><span class="popup-v">${{errStr}} / ${{m.h_std.toFixed(2)}} m</span>
      <span class="popup-k">陀螺零偏 bg_z</span><span class="popup-v">${{m.bg_z_dps.toFixed(3)}} °/s</span>
      <span class="popup-k">海拔</span><span class="popup-v">${{m.alt.toFixed(1)}} m</span>
    </div>
    ${{m.extra ? `<div style="margin-top:4px;color:#b91c1c;font-weight:600;">${{m.extra}}</div>` : ''}}
  `;
}}

DATA.runs.forEach((run, rIdx) => {{
  if (run.coords.length) {{
    const line = L.polyline(run.coords, {{
      color: run.color,
      weight: run.dashed ? 3 : 4,
      opacity: run.dashed ? 0.85 : 0.95,
      dashArray: run.dashed ? '8,6' : null,
    }}).addTo(map);
    overlays[`軌跡：${{run.label}}`] = line;
    boundsList.push(line.getBounds());
  }}

  const mGroup = L.layerGroup();
  if (rIdx === DATA.runs.length - 1) mGroup.addTo(map);
  run.markers.forEach((m) => {{
    L.circleMarker([m.lat, m.lon], markerStyle(m.kind, run.color))
      .bindTooltip(`${{run.label}} [${{m.tag}}] scale=${{m.scale.toFixed(4)}} | lat=${{m.latency_ms.toFixed(0)}}ms`)
      .bindPopup(buildPopup(run.label, m))
      .addTo(mGroup);
  }});
  overlays[`修正參數標記：${{run.label}}`] = mGroup;

  if (run.jumps.length) {{
    const jGroup = L.layerGroup().addTo(map);
    run.jumps.forEach((j) => {{
      L.circleMarker([j.lat, j.lon], markerStyle('jump', run.color))
        .bindTooltip(`⚠ ${{run.label}} 單步跳變 ${{j.jump_m.toFixed(1)}} m @ t=${{j.t.toFixed(1)}}s`)
        .bindPopup(buildPopup(run.label, j))
        .addTo(jGroup);
    }});
    overlays[`跳變異常點：${{run.label}} (${{run.jumps.length}})`] = jGroup;
  }}
}});

if (DATA.ramp_pts.length) {{
  const rampGroup = L.layerGroup();
  DATA.ramp_pts.forEach((pt) => {{
    L.circleMarker(pt, {{ radius: 3.5, color: '#f59e0b', fillOpacity: 0.8, weight: 1 }}).addTo(rampGroup);
  }});
  overlays[`高架匝道偵測點 (${{DATA.ramp_pts.length}})`] = rampGroup;
}}

if (boundsList.length) {{
  let b = boundsList[0];
  for (let i = 1; i < boundsList.length; i++) b.extend(boundsList[i]);
  map.fitBounds(b, {{ padding: [30, 30] }});
}}

L.control.layers({{
  'Google 街道圖': googleRoad,
  'Google 衛星混合圖': googleHybrid,
  '國土測繪中心 (NLSC)': nlscEmap,
  'Esri 衛星影像': esriSat,
}}, overlays, {{ collapsed: true }}).addTo(map);

// 動態定位光標（點圖表時顯示）
const focusMarker = L.circleMarker(DATA.center, {{
  radius: 9, color: '#ffffff', fillColor: '#eab308', fillOpacity: 0.95, weight: 3
}});

// 建立 HUD 總覽與對比表
document.getElementById('hud-route').textContent = `${{DATA.route}}（${{DATA.num_segments}} segments）`;
function renderHud() {{
  let html = '<table class="stats"><thead><tr><th>組別</th><th>初始 → 最終 scale</th><th>最終延遲</th><th>2D 誤差</th><th>跳變</th></tr></thead><tbody>';
  DATA.runs.forEach((r) => {{
    const errTxt = r.pos_err_mean_m !== null ? `${{r.pos_err_mean_m.toFixed(2)}} / ${{r.pos_err_p95_m.toFixed(2)}}m` : 'N/A';
    html += `<tr>
      <td><span class="dot" style="background:${{r.color}}"></span>${{r.label}}</td>
      <td>${{r.initial_params.scale.toFixed(4)}} → <b>${{r.final_params.scale.toFixed(5)}}</b></td>
      <td><b>${{r.final_params.latency_ms.toFixed(1)}} ms</b></td>
      <td>${{errTxt}}</td>
      <td>${{r.jumps.length}}</td>
    </tr>`;
  }});
  html += '</tbody></table>';

  if (DATA.dropout_windows.length) {{
    html += '<div style="margin-top:8px;font-weight:700;color:#f8fafc;">GPS 斷訊壓力測試（延遲對齊 RMSE / Max）</div>';
    html += '<table class="stats"><thead><tr><th>區間</th>';
    DATA.runs.forEach((r) => {{ html += `<th>${{r.label}}</th>`; }});
    if (DATA.runs.length === 2) html += '<th>改善幅度</th>';
    html += '</tr></thead><tbody>';

    const numW = DATA.runs[0].dropout_window_stats.length;
    for (let i = 0; i < numW; i++) {{
      const wLabel = DATA.runs[0].dropout_window_stats[i].window;
      html += `<tr><td>${{wLabel}}</td>`;
      const rmses = [];
      DATA.runs.forEach((r) => {{
        const ws = r.dropout_window_stats[i];
        rmses.push(ws.rmse);
        html += ws.rmse !== null ? `<td>${{ws.rmse.toFixed(2)}} / ${{ws.max.toFixed(1)}}m</td>` : '<td>N/A</td>';
      }});
      if (DATA.runs.length === 2) {{
        if (rmses[0] && rmses[1] !== null) {{
          const pct = ((rmses[1] - rmses[0]) / rmses[0]) * 100;
          const cls = pct < -5 ? 'badge-good' : (pct > 5 ? 'badge-bad' : 'badge-warn');
          html += `<td class="${{cls}}">${{pct >= 0 ? '+' : ''}}${{pct.toFixed(1)}}%</td>`;
        }} else {{
          html += '<td>—</td>';
        }}
      }}
      html += '</tr>';
    }}
    html += '<tr><td><b>整體</b></td>';
    DATA.runs.forEach((r) => {{
      const ov = r.dropout_overall;
      html += ov.rmse !== null ? `<td><b>${{ov.rmse.toFixed(2)}} / ${{ov.max.toFixed(1)}}m</b></td>` : '<td>N/A</td>';
    }});
    if (DATA.runs.length === 2) {{
      const a = DATA.runs[0].dropout_overall.rmse, b = DATA.runs[1].dropout_overall.rmse;
      if (a && b !== null) {{
        const pct = ((b - a) / a) * 100;
        const cls = pct < -5 ? 'badge-good' : (pct > 5 ? 'badge-bad' : 'badge-warn');
        html += `<td class="${{cls}}"><b>${{pct >= 0 ? '+' : ''}}${{pct.toFixed(1)}}%</b></td>`;
      }} else {{
        html += '<td>—</td>';
      }}
    }}
    html += '</tr></tbody></table>';
  }}
  document.getElementById('hud-body').innerHTML = html;
}}
renderHud();

// 底部修正參數收斂時間軸 Canvas 繪製
let currentMetric = 'scale';
const canvas = document.getElementById('param-chart');
const ctx = canvas.getContext('2d');
let chartState = {{ padL: 54, padR: 16, padT: 12, padB: 24, tMin: 0, tMax: 1 }};

function drawChart(hoverT = null) {{
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const W = rect.width, H = rect.height;
  const padL = 56, padR = 16, padT = 12, padB = 24;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  ctx.clearRect(0, 0, W, H);

  let tMin = Infinity, tMax = -Infinity, vMin = Infinity, vMax = -Infinity;
  DATA.runs.forEach((r) => {{
    r.timeline.forEach((pt) => {{
      const val = pt[currentMetric];
      if (val === null || val === undefined || !isFinite(val)) return;
      if (pt.t < tMin) tMin = pt.t;
      if (pt.t > tMax) tMax = pt.t;
      if (val < vMin) vMin = val;
      if (val > vMax) vMax = val;
    }});
  }});
  if (!isFinite(tMin) || !isFinite(vMin)) return;
  if (tMax <= tMin) tMax = tMin + 1;
  if (Math.abs(vMax - vMin) < 1e-6) {{ vMin -= 0.05; vMax += 0.05; }}
  const vPad = (vMax - vMin) * 0.1;
  vMin -= vPad; vMax += vPad;
  chartState = {{ padL, padR, padT, padB, tMin, tMax, plotW, plotH }};

  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const yOf = (v) => padT + plotH - ((v - vMin) / (vMax - vMin)) * plotH;

  // 斷訊區間紅色陰影
  ctx.fillStyle = 'rgba(239, 68, 68, 0.16)';
  DATA.dropout_windows.forEach(([s, e]) => {{
    const x1 = Math.max(padL, xOf(s)), x2 = Math.min(padL + plotW, xOf(e));
    if (x2 > x1) ctx.fillRect(x1, padT, x2 - x1, plotH);
  }});

  // 格線與 Y 軸刻度
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {{
    const v = vMin + (vMax - vMin) * (i / 4);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
    const digits = (currentMetric === 'scale' || currentMetric === 'offset') ? 4 : 1;
    ctx.fillText(v.toFixed(digits), padL - 6, y + 3.5);
  }}

  // X 軸時間刻度
  ctx.textAlign = 'center';
  for (let i = 0; i <= 6; i++) {{
    const t = tMin + (tMax - tMin) * (i / 6);
    const x = xOf(t);
    ctx.fillText(`${{Math.round(t)}}s`, x, H - 6);
  }}

  // 繪製各組折線
  DATA.runs.forEach((r) => {{
    ctx.save();
    ctx.strokeStyle = r.color;
    ctx.lineWidth = r.dashed ? 1.8 : 2.2;
    if (r.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    r.timeline.forEach((pt) => {{
      const val = pt[currentMetric];
      if (val === null || val === undefined || !isFinite(val)) {{ started = false; return; }}
      const x = xOf(pt.t), y = yOf(val);
      if (!started) {{ ctx.moveTo(x, y); started = true; }} else {{ ctx.lineTo(x, y); }}
    }});
    ctx.stroke();
    ctx.restore();
  }});

  // 滑鼠定位線
  if (hoverT !== null) {{
    const hx = xOf(hoverT);
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + plotH); ctx.stroke();
  }}
}}

function locateOnMapByTime(targetT) {{
  const primaryRun = DATA.runs[DATA.runs.length - 1];
  if (!primaryRun || !primaryRun.timeline.length) return;
  let best = primaryRun.timeline[0];
  let bestDiff = Infinity;
  for (const pt of primaryRun.timeline) {{
    const d = Math.abs(pt.t - targetT);
    if (d < bestDiff) {{ bestDiff = d; best = pt; }}
  }}
  focusMarker.setLatLng([best.lat, best.lon]).addTo(map);
  map.panTo([best.lat, best.lon]);
  const parts = DATA.runs.map((r) => {{
    let p = r.timeline[0], bd = Infinity;
    for (const q of r.timeline) {{ const d = Math.abs(q.t - targetT); if (d < bd) {{ bd = d; p = q; }} }}
    const v = p ? p[currentMetric] : null;
    const digits = (currentMetric === 'scale' || currentMetric === 'offset') ? 4 : 1;
    return `${{r.label}}: ${{v !== null && v !== undefined ? v.toFixed(digits) : 'N/A'}}`;
  }});
  document.getElementById('chart-readout').textContent = `t=${{best.t.toFixed(1)}}s (${{best.v.toFixed(0)}} km/h) | ${{parts.join('  vs  ')}}`;
}}

canvas.addEventListener('click', (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const ratio = Math.max(0, Math.min(1, (x - chartState.padL) / chartState.plotW));
  const t = chartState.tMin + ratio * (chartState.tMax - chartState.tMin);
  drawChart(t);
  locateOnMapByTime(t);
}});

document.getElementById('chart-tabs').addEventListener('click', (ev) => {{
  const btn = ev.target.closest('button[data-metric]');
  if (!btn) return;
  document.querySelectorAll('#chart-tabs button').forEach((b) => b.classList.remove('active'));
  btn.classList.add('active');
  currentMetric = btn.dataset.metric;
  drawChart();
}});

function toggleDock() {{
  document.getElementById('chart-dock').classList.toggle('collapsed');
  setTimeout(() => {{ map.invalidateSize(); drawChart(); }}, 100);
}}

window.addEventListener('resize', () => drawChart());
drawChart();
</script>
</body>
</html>
"""
  parent = os.path.dirname(os.path.abspath(filepath))
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(filepath, "w", encoding="utf-8") as f:
    f.write(html)
  print(f"已匯出修正參數對比互動地圖：{filepath}")


# ==============================================================================
# 內建自測模式（不依賴 openpilot 環境，直接驗證 HTML 輸出）
# ==============================================================================
def _run_self_test(export_html: str) -> None:
  """以合成軌跡驗證冷啟動 vs 熱機 HTML 產出是否正常。"""
  def _make_mock_run(label: str, color: str, warm: bool) -> RunResult:
    fused, raw, timeline, markers, jumps = [], [], [], [], []
    base_lat, base_lon = 23.1949, 120.2629
    for i in range(180):
      t = float(i)
      lat = base_lat + i * 0.00012
      lon = base_lon + i * 0.00010 + (0.0 if warm else (0.00008 if 60 <= i <= 90 else 0.0))
      scale = 1.0386 if warm else (1.0 + 0.0386 * min(1.0, max(0.0, (t - 85.0) / 60.0)))
      lat_ms = 645.0 if warm else (200.0 + 445.0 * min(1.0, max(0.0, (t - 85.0) / 60.0)))
      err = 1.2 if warm else (15.0 if 60 <= i <= 90 else 1.4)
      fused.append({"t": t, "lat": lat, "lon": lon, "alt": 35.0, "pos_err": err})
      raw.append({"t": t, "lat": base_lat + i * 0.00012, "lon": base_lon + i * 0.00010, "alt": 35.0})
      timeline.append({"t": t, "lat": lat, "lon": lon, "v": 54.0, "scale": round(scale, 5), "offset": -0.03, "lat_ms": round(lat_ms, 1), "err": err, "bg_z": 0.02})
      if i in (0, 60, 90, 120, 179):
        markers.append({
          "t": t, "lat": lat, "lon": lon, "alt": 35.0, "speed_kmh": 54.0,
          "scale": round(scale, 5), "offset": -0.03, "offset_samples": i * 10,
          "latency_ms": round(lat_ms, 1), "latency_samples": i,
          "pos_err": err, "h_std": 1.5, "bg_z_dps": 0.02, "bg_y_dps": 0.01,
          "tag": f"t={i}s", "kind": "periodic", "extra": "",
        })
    if not warm:
      jumps.append({**markers[2], "tag": "跳變 28.5 m", "kind": "jump", "extra": "單步位置修正 28.50 m", "jump_m": 28.5})
    return RunResult(
      label=label, color=color, route_path="mock://self-test", num_segments=3,
      fused_pts=fused, raw_gps_pts=raw,
      dropout_gt_pts=[{"t": float(i), "lat": base_lat + i * 0.00012, "lon": base_lon + i * 0.00010, "alt": 35.0, "win_idx": 0} for i in range(60, 91)],
      dropout_windows=[(60.0, 90.0)],
      dropout_window_stats=[{"window": "60–90s", "start": 60.0, "end": 90.0, "count": 30, "rmse": 2.3 if warm else 16.7, "p95": 4.2 if warm else 24.5, "max": 5.7 if warm else 29.8}],
      dropout_overall={"count": 30, "rmse": 2.3 if warm else 16.7, "p95": 4.2 if warm else 24.5, "max": 5.7 if warm else 29.8},
      param_timeline=timeline, param_markers=markers, jump_events=jumps, ramp_pts=[],
      initial_params={"scale": 1.0386 if warm else 1.0, "offset": -0.03 if warm else 0.0, "offset_samples": 1800 if warm else 0, "latency_ms": 645.0 if warm else 200.0, "latency_samples": 150 if warm else 0},
      final_params={"scale": 1.0386, "offset": -0.03, "offset_samples": 1800, "latency_ms": 645.0, "latency_samples": 150},
      pos_err_mean_m=1.2 if warm else 1.4, pos_err_p95_m=3.1 if warm else 3.7,
    )

  export_comparison_html(export_html, [_make_mock_run("冷啟動 (Cold)", "#f97316", False), _make_mock_run("熱機預載 (Warm)", "#2563eb", True)])


# ==============================================================================
# CLI 進入點
# ==============================================================================
def main() -> None:
  parser = argparse.ArgumentParser(description="GPS-INS 離線回放與修正參數對比 HTML 產生器")
  parser.add_argument("--rlog", type=str, default=None, help="單一 rlog 檔或整個 route 資料夾路徑")
  parser.add_argument("--segments", type=str, default=None, help="僅回放指定 segment 範圍 START:END（例如 0:10）")
  parser.add_argument("--dropout", action="append", default=[], help="注入 GPS 斷訊區間 START:END 秒（可重複指定）")
  parser.add_argument("--compare-cold-warm", action="store_true", help="自動執行「冷啟動 vs 熱機預載」兩輪回放並疊圖對比")
  parser.add_argument("--params-json", type=str, default=None, help="單次模式（或冷啟動基準）使用的離線 Params JSON 路徑")
  parser.add_argument("--warm-params-json", type=str, default=None, help="對比模式第二輪指定的預載 Params JSON（未指定則自動沿用第一輪收斂結果）")
  parser.add_argument("--use-native-params", action="store_true", help="使用 openpilot 原生 Params()（預設使用離線記憶體模擬，避免覆蓋實車參數）")
  parser.add_argument("--marker-interval", type=float, default=60.0, help="地圖上定時修正參數標記點間隔秒數（預設 60 秒）")
  parser.add_argument("--jump-threshold", type=float, default=5.0, help="標記單步位置異常跳變的距離門檻（公尺，預設 5.0）")
  parser.add_argument("--export-html", type=str, default="params/replay_compare.html", help="輸出互動式對比 HTML 路徑")
  parser.add_argument("--self-test", action="store_true", help="使用合成資料執行自測並輸出範例 HTML（不需 openpilot 環境）")
  args = parser.parse_args()

  if args.self_test:
    _run_self_test(args.export_html)
    return

  if not args.rlog:
    parser.error("請提供 --rlog 路徑，或使用 --self-test 驗證輸出。")

  windows = _parse_dropout_windows(args.dropout)
  seg_slice = _parse_segment_slice(args.segments)
  rlog_files = resolve_rlog_files(args.rlog, segment_slice=seg_slice)

  runs: list[RunResult] = []
  if args.compare_cold_warm:
    cold_backend = MemoryParamsBackend(json_path=args.params_json)
    cold_res, learned_snapshot = run_single_replay(
      rlog_path=args.rlog,
      rlog_files=rlog_files,
      dropout_windows=windows,
      label="冷啟動 (Cold)",
      color="#f97316",
      params_backend=cold_backend,
      marker_interval_sec=args.marker_interval,
      jump_threshold_m=args.jump_threshold,
    )
    runs.append(cold_res)

    if args.warm_params_json:
      warm_backend = MemoryParamsBackend(json_path=args.warm_params_json)
    else:
      warm_backend = MemoryParamsBackend(initial_data=learned_snapshot)
    warm_res, _ = run_single_replay(
      rlog_path=args.rlog,
      rlog_files=rlog_files,
      dropout_windows=windows,
      label="熱機預載 (Warm)",
      color="#2563eb",
      params_backend=warm_backend,
      marker_interval_sec=args.marker_interval,
      jump_threshold_m=args.jump_threshold,
    )
    runs.append(warm_res)
  else:
    backend = None if args.use_native_params else MemoryParamsBackend(json_path=args.params_json)
    single_res, _ = run_single_replay(
      rlog_path=args.rlog,
      rlog_files=rlog_files,
      dropout_windows=windows,
      label="GPS-INS 融合",
      color="#2563eb",
      params_backend=backend,
      marker_interval_sec=args.marker_interval,
      jump_threshold_m=args.jump_threshold,
    )
    runs.append(single_res)

  export_comparison_html(args.export_html, runs)


if __name__ == "__main__":
  main()
