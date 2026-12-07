import asyncio
import json
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from aiortc import RTCBundlePolicy, RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from openpilot.system.webrtc import webrtcd


async def open_stream(client, url, cameras, modern):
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
    request = {"sdp": peer.localDescription.sdp, "bridge_services_out": ["tdx"] if modern else []}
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
