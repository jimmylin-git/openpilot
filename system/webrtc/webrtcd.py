#!/usr/bin/env python3

import argparse
import asyncio
import contextlib
import ipaddress
import json
import time
import uuid
import logging
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

# aiortc and its dependencies have lots of internal warnings :(
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning) # TODO: remove this when google-crc32c publish a python3.12 wheel

import capnp
from aiohttp import web
if TYPE_CHECKING:
  from aiortc.rtcdatachannel import RTCDataChannel

from openpilot.system.webrtc.schema import generate_field
from cereal import messaging, log


class CerealOutgoingMessageProxy:
  MAX_BUFFERED_BYTES = 256 * 1024
  MIN_SEND_INTERVAL = 0.03

  def __init__(self, sm: messaging.SubMaster, opview: bool = False):
    self.sm = sm
    self.channels: list[RTCDataChannel] = []
    self.opview = opview
    self.last_sent: dict[str, float] = {}
    self.congested = False
    self.logger = logging.getLogger("webrtcd")

  def add_channel(self, channel: 'RTCDataChannel'):
    self.channels.append(channel)

  def to_json(self, msg_content: Any):
    if isinstance(msg_content, capnp._DynamicStructReader):
      msg_dict = msg_content.to_dict()
    elif isinstance(msg_content, capnp._DynamicListReader):
      msg_dict = [self.to_json(msg) for msg in msg_content]
    elif isinstance(msg_content, bytes):
      msg_dict = msg_content.decode()
    else:
      msg_dict = msg_content

    return msg_dict

  def update(self):
    # this is blocking in async context...
    self.sm.update(0)
    channels = [ch for ch in self.channels if not self.opview or ch.bufferedAmount <= self.MAX_BUFFERED_BYTES]
    congested = len(channels) < len(self.channels)
    if congested != self.congested:
      self.logger.warning("Opview data channel %s", "congested; dropping stale updates" if congested else "recovered")
      self.congested = congested
    if not channels:
      return
    now = time.monotonic()
    for service, updated in self.sm.updated.items():
      if not updated:
        continue
      if self.opview and now - self.last_sent.get(service, float("-inf")) < self.MIN_SEND_INTERVAL:
        continue
      msg_dict = self.to_json(self.sm[service])
      mono_time, valid = self.sm.logMonoTime[service], self.sm.valid[service]
      outgoing_msg = {"type": service, "logMonoTime": mono_time, "valid": valid, "data": msg_dict}
      encoded_msg = json.dumps(outgoing_msg).encode()
      for channel in channels:
        channel.send(encoded_msg)
      self.last_sent[service] = now


class CerealIncomingMessageProxy:
  def __init__(self, pm: messaging.PubMaster):
    self.pm = pm

  def send(self, message: bytes):
    msg_json = json.loads(message)
    msg_type, msg_data = msg_json["type"], msg_json["data"]
    size = None
    if not isinstance(msg_data, dict):
      size = len(msg_data)

    msg = messaging.new_message(msg_type, size=size)
    setattr(msg, msg_type, msg_data)
    self.pm.send(msg_type, msg)


class CerealProxyRunner:
  def __init__(self, proxy: CerealOutgoingMessageProxy):
    self.proxy = proxy
    self.is_running = False
    self.task = None
    self.logger = logging.getLogger("webrtcd")

  def start(self):
    assert self.task is None
    self.task = asyncio.create_task(self.run())

  async def stop(self):
    if self.task is None:
      return
    task = self.task
    self.task = None
    if not task.done():
      task.cancel()
      with contextlib.suppress(asyncio.CancelledError):
        await task

  async def run(self):
    from aiortc.exceptions import InvalidStateError

    while True:
      try:
        self.proxy.update()
      except InvalidStateError:
        self.logger.warning("Cereal outgoing proxy invalid state (connection closed)")
        break
      except Exception:
        self.logger.exception("Cereal outgoing proxy failure")
      await asyncio.sleep(0.01)


class DynamicPubMaster(messaging.PubMaster):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.lock = asyncio.Lock()

  async def add_services_if_needed(self, services):
    async with self.lock:
      for service in services:
        if service not in self.sock:
          self.sock[service] = messaging.pub_sock(service)


class StreamSession:
  shared_pub_master = DynamicPubMaster([])

  def __init__(self, sdp: str, cameras: list[str], incoming_services: list[str], outgoing_services: list[str],
               debug_mode: bool = False, opview: bool = False):
    from aiortc.mediastreams import VideoStreamTrack
    from openpilot.system.webrtc.device.video import LiveStreamVideoStreamTrack
    from teleoprtc import WebRTCAnswerBuilder
    from teleoprtc.info import parse_info_from_offer

    config = parse_info_from_offer(sdp)
    builder = WebRTCAnswerBuilder(sdp)

    if len(cameras) != config.n_expected_camera_tracks:
      raise ValueError("Incoming stream has misconfigured number of video tracks")
    self.video_track: LiveStreamVideoStreamTrack | None = None
    for cam in cameras:
      track = LiveStreamVideoStreamTrack(cam) if not debug_mode else VideoStreamTrack()
      builder.add_video_stream(cam, track)
      if opview and isinstance(track, LiveStreamVideoStreamTrack):
        self.video_track = track

    self.stream = builder.stream()
    self.identifier = str(uuid.uuid4())

    self.incoming_bridge: CerealIncomingMessageProxy | None = None
    self.incoming_bridge_services = incoming_services
    self.opview = opview
    self.outgoing_bridge: CerealOutgoingMessageProxy | None = None
    self.outgoing_bridge_runner: CerealProxyRunner | None = None
    if len(incoming_services) > 0:
      self.incoming_bridge = CerealIncomingMessageProxy(self.shared_pub_master)
    if len(outgoing_services) > 0:
      self.outgoing_bridge = CerealOutgoingMessageProxy(messaging.SubMaster(outgoing_services), opview=opview)
      self.outgoing_bridge_runner = CerealProxyRunner(self.outgoing_bridge)

    self.run_task: asyncio.Task | None = None
    self._stop_lock = asyncio.Lock()
    self._cleanup_lock = asyncio.Lock()
    self._cleanup_started = False
    self._cleanup_done = False
    self.logger = logging.getLogger("webrtcd")
    self.logger.info("New stream session (%s), cameras %s, incoming services %s, outgoing services %s",
                      self.identifier, cameras, incoming_services, outgoing_services)

  def start(self) -> asyncio.Task:
    self.run_task = asyncio.create_task(self.run())
    return self.run_task

  async def stop(self):
    async with self._stop_lock:
      if self.run_task is not None and self.run_task is not asyncio.current_task():
        if not self.run_task.done() and not self._cleanup_started:
          self.run_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
          await self.run_task
      self.run_task = None
      await self.post_run_cleanup()

  async def get_answer(self):
    return await self.stream.start()

  async def message_handler(self, message: bytes):
    try:
      payload = json.loads(message)
      if not isinstance(payload, dict):
        raise ValueError("data channel message must be an object")
      msg_type = payload.get("type")
      if self.opview and msg_type == "livestreamCameraSwitch":
        camera = payload["data"]["camera"]
        if camera not in VALID_CAMERAS:
          raise ValueError(f"unknown camera {camera!r}")
        if self.video_track is None:
          raise ValueError("camera switching is unavailable")
        self.video_track.switch_camera(camera)
      elif self.opview and msg_type == "clockSync":
        data = {"action": "pong", "browserSendTime": payload["data"]["browserSendTime"], "deviceTime": time.time() * 1000}  # noqa: TID251
        self.stream.get_messaging_channel().send(json.dumps({"type": "clockSync", "data": data}))
      elif self.incoming_bridge is not None and msg_type in self.incoming_bridge_services:
        self.incoming_bridge.send(message)
      elif self.opview:
        self.logger.warning("Unsupported Opview data channel message: %s", msg_type)
    except Exception:
      self.logger.exception("Cereal incoming proxy failure")

  async def run(self):
    try:
      if self.opview or self.incoming_bridge is not None:
        self.stream.set_message_handler(self.message_handler)
      await self.stream.wait_for_connection()
      if self.stream.has_messaging_channel():
        if self.incoming_bridge is not None:
          await self.shared_pub_master.add_services_if_needed(self.incoming_bridge_services)
        if self.outgoing_bridge_runner is not None:
          channel = self.stream.get_messaging_channel()
          self.outgoing_bridge_runner.proxy.add_channel(channel)
          self.outgoing_bridge_runner.start()
      self.logger.info("Stream session (%s) connected", self.identifier)

      await self.stream.wait_for_disconnection()

      self.logger.info("Stream session (%s) ended", self.identifier)
    except Exception:
      self.logger.exception("Stream session failure")
    finally:
      await self.post_run_cleanup()

  async def post_run_cleanup(self):
    async with self._cleanup_lock:
      if self._cleanup_done:
        return
      self._cleanup_started = True
      if self.outgoing_bridge_runner is not None:
        await self.outgoing_bridge_runner.stop()
      await self.stream.stop()
      self._cleanup_done = True


VALID_CAMERAS = ("road", "wideRoad", "driver")


def is_local_request(request: 'web.Request') -> bool:
  if request.remote == "localhost":
    return True
  try:
    address = ipaddress.ip_address(request.remote or "")
  except ValueError:
    return False
  return address.is_loopback or (isinstance(address, ipaddress.IPv6Address) and
                                 address.ipv4_mapped is not None and address.ipv4_mapped.is_loopback)


@dataclass
class StreamRequestBody:
  sdp: str
  cameras: list[str]
  bridge_services_in: list[str] = field(default_factory=list)
  bridge_services_out: list[str] = field(default_factory=list)


async def get_stream(request: 'web.Request'):
  stream_dict, debug_mode = request.app['streams'], request.app['debug']
  try:
    raw_body = await request.json()
  except (ValueError, UnicodeDecodeError) as e:
    raise web.HTTPBadRequest(text="Invalid JSON") from e
  if not isinstance(raw_body, dict):
    raise web.HTTPBadRequest(text="Stream request must be an object")
  # The initCamera protocol uses Opview's single-track control messages.
  opview = "initCamera" in raw_body
  if opview:
    if "cameras" in raw_body:
      raise web.HTTPBadRequest(text="Specify initCamera or cameras, not both")
    raw_body["cameras"] = [raw_body.pop("initCamera")]
    unknown = raw_body.keys() - StreamRequestBody.__dataclass_fields__.keys()
    if unknown:
      logging.getLogger("webrtcd").warning("Ignoring unknown Opview request fields: %s", sorted(unknown))
      raw_body = {key: value for key, value in raw_body.items() if key not in unknown}
  try:
    body = StreamRequestBody(**raw_body)
  except TypeError as e:
    raise web.HTTPBadRequest(text=f"Invalid stream request: {e}") from e
  if (not isinstance(body.sdp, str) or not isinstance(body.cameras, list)
      or any(not isinstance(cam, str) or cam not in VALID_CAMERAS for cam in body.cameras)
      or len(body.cameras) != len(set(body.cameras))):
    raise web.HTTPBadRequest(text="Invalid SDP or cameras")
  for services in (body.bridge_services_in, body.bridge_services_out):
    if not isinstance(services, list) or any(not isinstance(service, str) for service in services):
      raise web.HTTPBadRequest(text="Bridge services must be lists of strings")
  if opview:
    if body.bridge_services_in and not is_local_request(request):
      raise web.HTTPForbidden(text="Opview incoming bridge services are only allowed from localhost")
    body.bridge_services_out = [service for service in body.bridge_services_out if service != "tdx"]

  async with request.app['stream_lock']:
    if opview:
      for previous in list(stream_dict.values()):
        if previous.opview:
          if previous.run_task is not None and not previous.run_task.done() and previous.stream.has_messaging_channel():
            try:
              previous.stream.get_messaging_channel().send(json.dumps({"type": "connectionReplaced", "data": "Another device has connected"}))
            except Exception:
              logging.getLogger("webrtcd").exception("Could not notify the replaced Opview session")
          await previous.stop()
          stream_dict.pop(previous.identifier, None)

    try:
      session = StreamSession(body.sdp, body.cameras, body.bridge_services_in, body.bridge_services_out, debug_mode, opview=opview)
    except ValueError as e:
      raise web.HTTPBadRequest(text=f"Invalid stream offer: {e}") from e
    try:
      answer = await session.get_answer()
    except ValueError as e:
      await session.stop()
      raise web.HTTPBadRequest(text=f"Invalid stream offer: {e}") from e
    except Exception:
      await session.stop()
      raise
    task = session.start()
    stream_dict[session.identifier] = session

    def session_finished(completed: asyncio.Task) -> None:
      stream_dict.pop(session.identifier, None)
      if not completed.cancelled() and (error := completed.exception()) is not None:
        logging.getLogger("webrtcd").error("Stream session cleanup failed", exc_info=(type(error), error, error.__traceback__))

    task.add_done_callback(session_finished)

  return web.json_response({"sdp": answer.sdp, "type": answer.type})


async def get_schema(request: 'web.Request'):
  services = request.query["services"].split(",")
  services = [s for s in services if s]
  assert all(s in log.Event.schema.fields and not s.endswith("DEPRECATED") for s in services), "Invalid service name"
  schema_dict = {s: generate_field(log.Event.schema.fields[s]) for s in services}
  return web.json_response(schema_dict)

async def post_notify(request: 'web.Request'):
  try:
    payload = await request.json()
  except Exception as e:
    raise web.HTTPBadRequest(text="Invalid JSON") from e

  for session in list(request.app.get('streams', {}).values()):
    try:
      ch = session.stream.get_messaging_channel()
      ch.send(json.dumps(payload))
    except Exception:
      continue

  return web.Response(status=200, text="OK")

async def on_shutdown(app: 'web.Application'):
  for session in list(app['streams'].values()):
    await session.stop()
  app['streams'].clear()


def webrtcd_thread(host: str, port: int, debug: bool):
  logging.basicConfig(level=logging.CRITICAL, handlers=[logging.StreamHandler()])
  logging_level = logging.DEBUG if debug else logging.INFO
  logging.getLogger("WebRTCStream").setLevel(logging_level)
  logging.getLogger("webrtcd").setLevel(logging_level)

  app = web.Application()

  app['streams'] = dict()
  app['stream_lock'] = asyncio.Lock()
  app['debug'] = debug
  app.on_shutdown.append(on_shutdown)
  app.router.add_post("/stream", get_stream)
  app.router.add_post("/notify", post_notify)
  app.router.add_get("/schema", get_schema)

  web.run_app(app, host=host, port=port)


def main():
  parser = argparse.ArgumentParser(description="WebRTC daemon")
  parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to listen on")
  parser.add_argument("--port", type=int, default=5001, help="Port to listen on")
  parser.add_argument("--debug", action="store_true", help="Enable debug mode")
  args = parser.parse_args()

  webrtcd_thread(args.host, args.port, args.debug)


if __name__=="__main__":
  main()
