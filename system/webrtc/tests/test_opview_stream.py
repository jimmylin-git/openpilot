import asyncio
import json
import time
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from aiortc import RTCBundlePolicy, RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from cereal import log
from openpilot.system.webrtc import webrtcd


async def open_stream(client, url, cameras, modern, services=None):
  peer = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
  tracks = []
  channel_open = asyncio.Event()
  messages = asyncio.Queue()
  peer.on("track", tracks.append)
  for _ in cameras:
    peer.addTransceiver("video", direction="recvonly")
  channel = peer.createDataChannel("data")
  channel.on("open", channel_open.set)
  channel.on("message", messages.put_nowait)
  try:
    await peer.setLocalDescription(await peer.createOffer())
    request = {"sdp": peer.localDescription.sdp, "bridge_services_out": services if services is not None else (["tdx"] if modern else [])}
    request.update({"initCamera": cameras[0]} if modern else {"cameras": cameras})
    response = await client.post(url, json=request)
    assert response.status == 200, await response.text()
    answer = await response.json()
    await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    await asyncio.wait_for(channel_open.wait(), 10)
    return peer, tracks, channel, messages
  except BaseException:
    await peer.close()
    raise


def test_real_webrtc_new_and_legacy_requests(mocker):
  mocker.patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"])
  mocker.patch("teleoprtc.stream.aiortc.RTCPeerConnection",
               side_effect=lambda: RTCPeerConnection(configuration=RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE)))
  async def check():
    app = web.Application()
    app["streams"] = {}
    app["stream_lock"] = asyncio.Lock()
    app["debug"] = True
    app.router.add_post("/stream", webrtcd.get_stream)
    app.on_shutdown.append(webrtcd.on_shutdown)
    server = TestServer(app)
    await server.start_server()
    peers = []
    try:
      async with aiohttp.ClientSession() as client:
        modern, tracks, channel, messages = await open_stream(client, server.make_url("/stream"), ["road"], True)
        peers.append(modern)
        assert len(tracks) == 1
        assert await asyncio.wait_for(tracks[0].recv(), 5)
        session = next(iter(app["streams"].values()))
        assert session.opview and session.outgoing_bridge is None
        channel.send(json.dumps({"type": "clockSync", "data": {"browserSendTime": 123}}))
        pong = json.loads(await asyncio.wait_for(messages.get(), 5))
        assert pong["type"] == "clockSync"
        assert pong["data"]["action"] == "pong"
        assert pong["data"]["browserSendTime"] == 123

        legacy, tracks, _, _ = await open_stream(client, server.make_url("/stream"), ["road", "wideRoad"], False)
        peers.append(legacy)
        assert len(tracks) == 2
        assert all([await asyncio.wait_for(track.recv(), 5) for track in tracks])
        assert len(app["streams"]) == 2

        replacement, _, _, _ = await open_stream(client, server.make_url("/stream"), ["road"], True)
        peers.append(replacement)
        replaced = json.loads(await asyncio.wait_for(messages.get(), 5))
        assert replaced["type"] == "connectionReplaced"
        assert len(app["streams"]) == 2
        assert any(not item.opview for item in app["streams"].values())
        assert await asyncio.wait_for(tracks[0].recv(), 5)
    finally:
      for peer in peers:
        await peer.close()
      await server.close()

  asyncio.run(check())


def test_opview_requested_services_with_cereal_model(mocker):
  from openpilot.common import params

  services = ["carState", "selfdriveState", "controlsState", "modelV2", "liveCalibration", "radarState",
              "longitudinalPlan", "deviceState", "roadCameraState"]
  event = log.Event.new_message()
  model = event.init("modelV2")
  model.frameId = 42
  model.position.x = [1.0, 2.0]
  model.position.y = [3.0, 4.0]
  model.position.z = [5.0, 6.0]
  lead = model.init("leadsV3", 1)[0]
  lead.prob, lead.x, lead.y = 0.75, [10.0], [-1.0]
  model.rawPredictions = b"\xff" * 300_000
  reader = event.as_reader().modelV2
  mocker.patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"])
  mocker.patch("teleoprtc.stream.aiortc.RTCPeerConnection",
               side_effect=lambda: RTCPeerConnection(configuration=RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE)))
  mocker.patch.object(params, "Params")
  mocker.patch.object(webrtcd, "opview_auto_hold_available", return_value=False)
  sm = mocker.MagicMock()
  sm.services = services + ["liveTracks", "carStateExt"]
  sm.updated = dict.fromkeys(sm.services, False)
  sm.updated["modelV2"] = True
  sm.logMonoTime = {"modelV2": 1}
  sm.valid = {"modelV2": True}
  sm.__getitem__.return_value = reader
  submaster = mocker.patch.object(webrtcd.messaging, "SubMaster", return_value=sm)

  async def check():
    app = web.Application()
    app["streams"] = {}
    app["stream_lock"] = asyncio.Lock()
    app["debug"] = True
    app.router.add_post("/stream", webrtcd.get_stream)
    app.on_shutdown.append(webrtcd.on_shutdown)
    server = TestServer(app)
    await server.start_server()
    peer = None
    try:
      async with aiohttp.ClientSession() as client:
        peer, tracks, _, messages = await open_stream(client, server.make_url("/stream"), ["road"], True, services)
        assert await asyncio.wait_for(tracks[0].recv(), 5)
        data = json.loads(await asyncio.wait_for(messages.get(), 5))
        assert data["type"] == "modelV2"
        assert data["data"]["position"]["x"] == [1.0, 2.0]
        assert data["data"]["leadsV3"][0]["x"] == [10.0]
        assert "rawPredictions" not in data["data"]
        submaster.assert_called_once_with(services + ["liveTracks", "carStateExt"])
    finally:
      if peer is not None:
        await peer.close()
      await server.close()

  asyncio.run(check())


def test_invalid_requests_and_local_incoming_bridge():
  async def check():
    app = web.Application()
    app["streams"] = {}
    app["stream_lock"] = asyncio.Lock()
    app["debug"] = True
    app.router.add_post("/stream", webrtcd.get_stream)
    server = TestServer(app)
    await server.start_server()
    try:
      async with aiohttp.ClientSession() as client:
        url = server.make_url("/stream")
        for body in ({"sdp": "", "initCamera": "wrong"}, {"sdp": "", "initCamera": "road", "cameras": ["road"]},
                     {"sdp": "", "cameras": ["road", "road"]}, {"sdp": "", "cameras": ["road"], "bridge_services_out": "carState"}):
          response = await client.post(url, json=body)
          assert response.status == 400
    finally:
      await server.close()

    assert webrtcd.is_local_request(SimpleNamespace(remote="127.0.0.1"))
    assert webrtcd.is_local_request(SimpleNamespace(remote="::ffff:127.0.0.1"))
    assert not webrtcd.is_local_request(SimpleNamespace(remote="192.168.1.1"))
    assert not webrtcd.is_local_request(SimpleNamespace(remote=None))
    async def remote_request():
      return {"sdp": "", "initCamera": "road", "bridge_services_in": ["can"]}
    request = SimpleNamespace(app={"streams": {}, "debug": True}, remote="192.168.1.1", json=remote_request)
    with pytest.raises(web.HTTPForbidden):
      await webrtcd.get_stream(request)

  asyncio.run(check())


def test_opview_camera_switch_and_invalid_camera(mocker):
  async def check():
    session = webrtcd.StreamSession.__new__(webrtcd.StreamSession)
    session.opview = True
    session.video_track = SimpleNamespace(switch_camera=mocker.Mock())
    session.incoming_bridge = None
    session.incoming_bridge_services = []
    session.logger = mocker.Mock()
    await session.message_handler(json.dumps({"type": "livestreamCameraSwitch", "data": {"camera": "wideRoad"}}))
    session.video_track.switch_camera.assert_called_once_with("wideRoad")
    await session.message_handler(json.dumps({"type": "livestreamCameraSwitch", "data": {"camera": "invalid"}}))
    session.video_track.switch_camera.assert_called_once()
    session.logger.exception.assert_called_once()

  asyncio.run(check())


def test_opview_congestion_and_rate_limit(mocker):
  sm = mocker.MagicMock()
  sm.updated = {"carState": True}
  sm.logMonoTime = {"carState": 1}
  sm.valid = {"carState": True}
  sm.__getitem__.return_value = {"vEgo": 1}
  channel = mocker.Mock(bufferedAmount=webrtcd.CerealOutgoingMessageProxy.MAX_BUFFERED_BYTES + 1)
  proxy = webrtcd.CerealOutgoingMessageProxy(sm, opview=True)
  proxy.add_channel(channel)
  clock = mocker.patch.object(webrtcd.time, "monotonic", return_value=1.0)
  proxy.update()
  channel.send.assert_not_called()
  channel.bufferedAmount = 0
  proxy.update()
  assert channel.send.call_count == 1
  proxy.update()
  assert channel.send.call_count == 1
  clock.return_value = 1.031
  proxy.update()
  assert channel.send.call_count == 2


def test_opview_model_contains_display_fields_without_raw_predictions(mocker):
  xyz = SimpleNamespace(x=[1.23456, 2.0], y=[3.0, 4.0], z=[5.0, 6.0])
  model = SimpleNamespace(frameId=42, position=xyz, laneLines=[xyz], laneLineProbs=[0.8], roadEdges=[xyz],
                          roadEdgeStds=[0.2], acceleration=xyz, orientationRate=xyz,
                          leadsV3=[SimpleNamespace(prob=0.9, x=[10.0], y=[-1.0])], rawPredictions=b"\xff" * 300_000)
  sm = mocker.MagicMock()
  sm.updated = {"modelV2": True}
  sm.logMonoTime = {"modelV2": 1}
  sm.valid = {"modelV2": True}
  sm.__getitem__.return_value = model
  channel = mocker.Mock(bufferedAmount=0)
  proxy = webrtcd.CerealOutgoingMessageProxy(sm, opview=True)
  proxy.add_channel(channel)
  proxy.update()
  message = json.loads(channel.send.call_args.args[0])
  assert message["type"] == "modelV2"
  assert message["data"]["position"] == {"x": [1.235, 2.0], "y": [3.0, 4.0], "z": [5.0, 6.0]}
  assert message["data"]["leadsV3"] == [{"prob": 0.9, "x": [10.0], "y": [-1.0]}]
  assert message["data"]["orientationRate"]["z"] == [5.0, 6.0]
  assert "rawPredictions" not in message["data"]
  assert len(channel.send.call_args.args[0]) < 256 * 1024


def test_opview_model_compaction_reduces_typical_payload():
  event = log.Event.new_message()
  model = event.init("modelV2")
  values = [index * 0.123456789 for index in range(33)]

  def fill_xyz(data):
    for field in ("x", "y", "z", "t", "xStd", "yStd", "zStd"):
      setattr(data, field, values)

  for field in ("position", "orientation", "velocity", "orientationRate", "acceleration"):
    fill_xyz(getattr(model, field))
  for line in model.init("laneLines", 4):
    fill_xyz(line)
  for edge in model.init("roadEdges", 2):
    fill_xyz(edge)
  model.laneLineProbs = [0.7] * 4
  model.roadEdgeStds = [0.2] * 2
  for lead in model.init("leadsV3", 3):
    for field in ("x", "xStd", "y", "yStd", "v", "vStd", "a", "aStd", "t"):
      setattr(lead, field, values[:6])
    lead.prob = 0.7123456

  reader = event.as_reader().modelV2
  compact = json.dumps(webrtcd.compact_opview_model(reader)).encode()
  full = json.dumps(reader.to_dict()).encode()
  assert len(compact) < 10_000
  assert len(compact) < len(full) / 2


def test_opview_compact_fields_keep_display_values_and_leave_legacy_unchanged(mocker):
  state = {"vEgo": 12.5, "cruiseState": {"enabled": False, "speed": 42}, "extra": "not used"}
  sm = mocker.MagicMock()
  sm.updated = {"carState": True}
  sm.logMonoTime = {"carState": 1}
  sm.valid = {"carState": True}
  sm.__getitem__.return_value = state
  for opview, expected in ((True, {"vEgo": 12.5, "cruiseState": {"enabled": False}}), (False, state)):
    channel = mocker.Mock(bufferedAmount=0)
    proxy = webrtcd.CerealOutgoingMessageProxy(sm, opview=opview)
    proxy.add_channel(channel)
    proxy.update()
    assert json.loads(channel.send.call_args.args[0])["data"] == expected


def test_opview_egpu_and_radar_display(mocker):
  sm = mocker.MagicMock()
  sm.services = ["deviceState", "radarState", "liveTracks"]
  sm.updated = dict.fromkeys(sm.services, True)
  sm.logMonoTime = dict.fromkeys(sm.services, 1)
  sm.valid = dict.fromkeys(sm.services, True)
  sm.seen = dict.fromkeys(sm.services, True)
  sm.recv_time = {"liveTracks": 100.0}
  event = log.Event.new_message()
  points = event.init("liveTracks").init("points", 4)
  for point, values in zip(points, ((1, 15.0, -2.0, 1.5, True), (2, 10.0, 0.0, 0.0, False),
                                    (3, 46.0, 0.0, 0.0, True), (4, 8.0, float("nan"), 0.0, True)), strict=True):
    point.trackId, point.dRel, point.yRel, point.vRel, point.measured = values
  sm.__getitem__.side_effect = lambda name: {"deviceState": {"started": True}, "radarState": {"leadOne": {}},
                                               "liveTracks": event.as_reader().liveTracks}[name]
  channel = mocker.Mock(bufferedAmount=0)
  params = object()
  status = {"present": True, "loading": False, "active": True, "compiled": True}
  mocker.patch.object(webrtcd, "opview_egpu_status", return_value=status).assert_not_called()
  clock = mocker.patch.object(webrtcd.time, "monotonic", return_value=100.1)
  proxy = webrtcd.CerealOutgoingMessageProxy(sm, opview=True, hidden_services=frozenset({"liveTracks"}), egpu_params=params)
  proxy.add_channel(channel)
  proxy.update()
  messages = {message["type"]: message["data"] for call in channel.send.call_args_list
              if (message := json.loads(call.args[0]))}
  assert messages["deviceState"]["opviewEgpu"] == status
  assert messages["radarState"]["opviewTracks"] == [[1, 15.0, -2.0, 1.5]]
  assert "liveTracks" not in messages
  clock.return_value = 100.7
  channel.send.reset_mock()
  proxy.update()
  messages = {message["type"]: message["data"] for call in channel.send.call_args_list
              if (message := json.loads(call.args[0]))}
  assert messages["radarState"]["opviewTracks"] == []


def test_opview_egpu_uses_existing_dp_state(mocker):
  from dragonpilot.egpu import bundles, constants

  params = mocker.Mock()
  params.get_bool.side_effect = lambda key: key in (constants.P_PRESENT, constants.P_LOADING)
  bundle = {"ref": "test", "sha256": "test"}
  mocker.patch.object(bundles, "get_active_bundle", return_value=bundle)
  ready = mocker.patch.object(bundles, "active_ready", return_value=True)
  assert webrtcd.opview_egpu_status(params) == {"present": True, "active": False, "loading": True, "compiled": True}
  ready.assert_called_once_with(bundle)


def test_opview_auto_hold_requires_fresh_valid_state(mocker):
  sm = mocker.MagicMock()
  sm.services = ["carState", "carStateExt"]
  sm.updated = {"carState": True, "carStateExt": True}
  sm.seen = {"carStateExt": True}
  sm.valid = {"carState": True, "carStateExt": True}
  sm.logMonoTime = {"carState": 1}
  sm.recv_time = {"carStateExt": 10.0}
  sm.__getitem__.side_effect = lambda name: {"carState": {"vEgo": 0},
                                             "carStateExt": SimpleNamespace(autoBrakeHoldActive=True)}[name]
  clock = mocker.patch.object(webrtcd.time, "monotonic", return_value=10.1)
  channel = mocker.Mock(bufferedAmount=0)
  proxy = webrtcd.CerealOutgoingMessageProxy(sm, opview=True, hidden_services=frozenset({"carStateExt"}),
                                             auto_hold_available=True)
  proxy.add_channel(channel)
  proxy.update()
  assert json.loads(channel.send.call_args.args[0])["data"]["opviewAutoHold"] == {
    "available": True, "paused": False, "holding": True,
  }
  clock.return_value = 10.7
  proxy.update()
  assert "opviewAutoHold" not in json.loads(channel.send.call_args.args[0])["data"]
  sm.valid["carStateExt"] = False
  sm.recv_time["carStateExt"] = 10.7
  clock.return_value = 10.8
  proxy.update()
  assert "opviewAutoHold" not in json.loads(channel.send.call_args.args[0])["data"]


def test_opview_auto_hold_availability_uses_current_car_params(mocker):
  from cereal import car

  flags = SimpleNamespace(AUTO_BRAKE_HOLD=SimpleNamespace(value=1 << 18))
  mocker.patch.dict("sys.modules", {"opendbc.car.toyota.values": SimpleNamespace(ToyotaFlags=flags)})
  params = mocker.Mock()
  for brand, passive, enabled, expected in (("toyota", False, True, True), ("toyota", True, True, False),
                                            ("toyota", False, False, False), ("honda", False, True, False)):
    cp = car.CarParams.new_message(brand=brand, passive=passive, flags=flags.AUTO_BRAKE_HOLD.value if enabled else 0)
    params.get.return_value = cp.to_bytes()
    assert webrtcd.opview_auto_hold_available(params) is expected
  params.get.return_value = None
  assert webrtcd.opview_auto_hold_available(params) is None


def test_opview_debug_radar_frame_limits_and_stale_data(mocker):
  points = [SimpleNamespace(trackId=i, dRel=float(i), yRel=1.0, vRel=2.0, aRel=float("nan"),
                            yvRel=0.0, measured=i % 2 == 0) for i in range(1, 120)]
  sm = SimpleNamespace(seen={"liveTracks": True}, valid={"liveTracks": True}, recv_time={"liveTracks": 10.0})
  sm = mocker.MagicMock(wraps=sm)
  sm.seen, sm.valid, sm.recv_time = {"liveTracks": True}, {"liveTracks": True}, {"liveTracks": 10.0}
  sm.__getitem__.return_value = SimpleNamespace(points=points)
  frame = webrtcd.OpviewDebugLink.radar_frame(sm, 10.1, 1)
  assert frame["src"] == "liveTracks"
  assert frame["n"] == 119
  assert frame["cut"] > 0
  assert frame["pts"][0] == [1, 1.0, 1.0, 2.0, None, 0.0, 0]
  assert len(json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()) <= 1000
  assert webrtcd.OpviewDebugLink.radar_frame(sm, 10.6, 2)["pts"] == []


def test_real_opview_debug_channel(mocker):
  mocker.patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"])
  mocker.patch("teleoprtc.stream.aiortc.RTCPeerConnection",
               side_effect=lambda: RTCPeerConnection(configuration=RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE)))
  sm = mocker.MagicMock()
  services = ["liveTracks", "deviceState", "carState", "carControl", "carOutput", "onroadEvents", "managerState"]
  sm.seen = dict.fromkeys(services, True)
  sm.seen["liveTracks"] = False
  sm.valid = dict.fromkeys(services, True)
  sm.updated = dict.fromkeys(services, False)
  sm.updated["onroadEvents"] = sm.updated["managerState"] = True
  sm.recv_time = dict.fromkeys(services, time.monotonic())
  def update(_):
    sm.recv_time.update(dict.fromkeys(services, time.monotonic()))
    if sm.update.call_count > 1:
      sm.updated["onroadEvents"] = sm.updated["managerState"] = False
  sm.update.side_effect = update
  event = SimpleNamespace(name="canError", enable=False, noEntry=True, warning=True, userDisable=False, softDisable=False,
                          immediateDisable=False, preEnable=False, permanent=False, overrideLateral=False, overrideLongitudinal=False)
  process = SimpleNamespace(name="modeld", running=False, shouldBeRunning=True, exitCode=-11)
  data = {
    "deviceState": SimpleNamespace(cpuTempC=[42.0, 46.0], maxTempC=46.0, memoryUsagePercent=50,
                                   fanSpeedPercentDesired=20, freeSpacePercent=75.0),
    "carState": SimpleNamespace(aEgo=-1.2),
    "carControl": SimpleNamespace(actuators=SimpleNamespace(accel=-1.5)),
    "carOutput": SimpleNamespace(actuatorsOutput=SimpleNamespace(accel=-1.1)),
    "onroadEvents": [event],
    "managerState": SimpleNamespace(processes=[process]),
  }
  sm.__getitem__.side_effect = data.__getitem__
  mocker.patch.object(webrtcd.messaging, "SubMaster", return_value=sm)

  async def check():
    app = web.Application()
    app["streams"] = {}
    app["stream_lock"] = asyncio.Lock()
    app["debug"] = True
    app.router.add_post("/stream", webrtcd.get_stream)
    app.on_shutdown.append(webrtcd.on_shutdown)
    server = TestServer(app)
    await server.start_server()
    peer = None
    try:
      async with aiohttp.ClientSession() as client:
        peer, tracks, _, _ = await open_stream(client, server.make_url("/stream"), ["road"], True)
        assert await asyncio.wait_for(tracks[0].recv(), 5)
        channel = peer.createDataChannel("opviewDebug")
        opened, messages = asyncio.Event(), asyncio.Queue()
        channel.on("open", opened.set)
        channel.on("message", messages.put_nowait)
        await asyncio.wait_for(opened.wait(), 5)
        channel.send(json.dumps({"type": "opviewDebugPing", "t0": 123}))
        async def receive_messages():
          received = {}
          wanted = {"opviewDebug", "opviewDebugPong", "opviewDebugDev", "opviewDebugAccel", "opviewDebugEvents", "opviewDebugProc"}
          while not wanted.issubset(received):
            message = json.loads(await messages.get())
            received[message["type"]] = message
          return received

        received = await asyncio.wait_for(receive_messages(), 5)
        assert received["opviewDebug"]["pts"] == []
        assert received["opviewDebugPong"]["t0"] == 123
        assert isinstance(received["opviewDebugPong"]["tc"], int)
        assert received["opviewDebugDev"]["cpu"] == 46.0
        assert [received["opviewDebugAccel"][key] for key in ("e", "c", "o")] == [-1.2, -1.5, -1.1]
        assert received["opviewDebugEvents"]["ev"] == [["canError", "nw"]]
        assert received["opviewDebugProc"]["exit"] == -11

        closed = asyncio.Event()
        channel.on("close", closed.set)
        channel.close()
        await asyncio.wait_for(closed.wait(), 5)
        reopened = peer.createDataChannel("opviewDebug")
        ready, messages = asyncio.Event(), asyncio.Queue()
        reopened.on("open", ready.set)
        reopened.on("message", messages.put_nowait)
        await asyncio.wait_for(ready.wait(), 5)
        reopened.send(json.dumps({"type": "opviewDebugPing", "t0": 456}))
        async def receive_pong():
          while True:
            message = json.loads(await messages.get())
            if message["type"] == "opviewDebugPong":
              return message
        assert (await asyncio.wait_for(receive_pong(), 5))["t0"] == 456
    finally:
      if peer is not None:
        await peer.close()
      await server.close()

  asyncio.run(check())


def test_video_switches_source(mocker):
  from openpilot.system.webrtc.device.video import LiveStreamVideoStreamTrack

  sub_sock = mocker.patch("openpilot.system.webrtc.device.video.messaging.sub_sock", side_effect=[object(), object()])
  track = LiveStreamVideoStreamTrack("road")
  first = track._sock
  track.switch_camera("wideRoad")
  assert track._sock is not first
  sub_sock.assert_any_call("livestreamRoadEncodeData", conflate=True)
  sub_sock.assert_any_call("livestreamWideRoadEncodeData", conflate=True)


def test_stop_does_not_interrupt_stream_cleanup(mocker):
  async def check():
    started, release = asyncio.Event(), asyncio.Event()

    async def close_stream():
      started.set()
      await release.wait()

    session = webrtcd.StreamSession.__new__(webrtcd.StreamSession)
    session._stop_lock = asyncio.Lock()
    session._cleanup_lock = asyncio.Lock()
    session._cleanup_started = False
    session._cleanup_done = False
    session.debug_link = None
    session.outgoing_bridge_runner = None
    session.stream = SimpleNamespace(stop=mocker.AsyncMock(side_effect=close_stream))
    session.run_task = asyncio.create_task(session.post_run_cleanup())
    await started.wait()
    stopping = asyncio.create_task(session.stop())
    await asyncio.sleep(0)
    assert not session.run_task.cancelled()
    release.set()
    await stopping
    await session.stop()
    session.stream.stop.assert_awaited_once()

  asyncio.run(check())


@pytest.mark.parametrize("with_candidates", [True, False])
def test_single_track_offer_with_or_without_candidates(mocker, with_candidates):
  mocker.patch("aioice.ice.get_host_addresses", return_value=["127.0.0.1"])
  mocker.patch("teleoprtc.stream.aiortc.RTCPeerConnection",
               side_effect=lambda: RTCPeerConnection(configuration=RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE)))

  async def check():
    app = web.Application()
    app["streams"] = {}
    app["stream_lock"] = asyncio.Lock()
    app["debug"] = True
    app.router.add_post("/stream", webrtcd.get_stream)
    app.on_shutdown.append(webrtcd.on_shutdown)
    server = TestServer(app)
    await server.start_server()
    peer = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
    opened = asyncio.Event()
    peer.addTransceiver("video", direction="recvonly")
    peer.createDataChannel("data").on("open", opened.set)
    try:
      offer = await peer.createOffer()
      assert "a=candidate:" not in offer.sdp
      await peer.setLocalDescription(offer)
      async with aiohttp.ClientSession() as client:
        sdp = peer.localDescription.sdp if with_candidates else offer.sdp
        response = await client.post(server.make_url("/stream"), json={"sdp": sdp, "initCamera": "road"})
        assert response.status == 200, await response.text()
        answer = await response.json()
      await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
      await asyncio.wait_for(opened.wait(), 5)
    finally:
      await peer.close()
      await server.close()

  asyncio.run(check())
