"""
Reader for sunnypilot plain model artifacts.

The file stores compiled GPU programs plus a reference frame. Rebuilding the
TinyJit lets a device use a published plain model without having its ONNX.
"""
import builtins
import dataclasses
import io
import json
import math
import mmap
import pickle
import re
import struct

import numpy as np

MAGIC = b"SPTGPLN1"
ALIGNMENT = 256
METADATA_TYPES = ("slice", "tuple", "list", "dict", "set", "frozenset", "complex")
TOLERANCE = 1e-3
DTYPE_ALIASES = {
  "f16": "float16", "f32": "float32", "f64": "float64",
  "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64",
  "u8": "uint8", "u16": "uint16", "u32": "uint32", "u64": "uint64",
}


class PlainFormatError(ValueError):
  pass


class _MetadataUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if module == "builtins" and name in METADATA_TYPES:
      return getattr(builtins, name)
    raise pickle.UnpicklingError(f"{module}.{name} is not allowed in model metadata")


def is_plain(path) -> bool:
  with open(path, "rb") as f:
    return f.read(len(MAGIC)) == MAGIC


def read(path) -> tuple[dict, memoryview, dict]:
  with open(path, "rb") as f:
    data = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
  if bytes(data[:len(MAGIC)]) != MAGIC:
    raise PlainFormatError("not a plain model")
  start = len(MAGIC) + 8 + struct.unpack_from("<Q", data, len(MAGIC))[0]
  header = json.loads(bytes(data[len(MAGIC) + 8:start]))
  blob = data[start + -start % ALIGNMENT:]
  parts = {str(e["key"]): (e["header"], blob[slice(*e["blob"])]) for e in header["parts"]}
  if "run" not in parts:
    raise PlainFormatError("no model in the file")
  extras = _MetadataUnpickler(io.BytesIO(bytes(blob[slice(*header["extras"])]))).load()
  return *parts["run"], extras


def _dtype(text: str):
  from tinygrad.dtype import DType, dtypes
  match = re.fullmatch(r"dtypes\.([a-z][a-z0-9]*)", text)
  name = DTYPE_ALIASES.get(match[1], match[1]) if match else ""
  dtype = getattr(dtypes, name, None)
  if not isinstance(dtype, DType):
    raise PlainFormatError(f"unknown dtype {text!r}")
  return dtype


def _program(call: dict, lib: bytes):
  from tinygrad.helpers import Target
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp
  params = []
  for name, slot, dtype, shape in call["signature"]:
    param = UOp.param(call["globals"][slot], _dtype(dtype), math.prod(shape))
    params.append(param.replace(arg=dataclasses.replace(param.arg, name=name)))
  target_data = call["target"]
  target = Target(**{key: target_data[key] for key in ("device", "renderer", "arch", "interface", "indices") if key in target_data})
  info = ProgramInfo(global_size=tuple(call["global_size"]), local_size=tuple(call["local_size"]),
                     vars=(), globals=tuple(call["globals"]), outs=tuple(call["outs"]),
                     ins=tuple(call["ins"]), target=target)
  return UOp(Ops.PROGRAM, src=(UOp(Ops.SINK, arg=KernelInfo(name=call["name"])),
                               UOp(Ops.LINEAR, src=tuple(params)), UOp(Ops.SOURCE, arg=""),
                               UOp(Ops.BINARY, arg=lib)), arg=info)


def reference(header: dict, blob: memoryview) -> tuple[dict, list[np.ndarray]]:
  def array(stored):
    return np.frombuffer(blob[slice(*stored["data"])], dtype=np.dtype(stored["dtype"])).reshape(stored["shape"]).copy()

  check = header.get("check")
  if not check or check.get("output_container") != "output_buffers":
    raise PlainFormatError("the file has no reference frame")
  inputs: dict = {"output_buffers": {}}
  for path, stored, _ in check["inputs"]:
    (inputs if len(path) == 1 else inputs[path[0]])[path[-1]] = array(stored)
  return inputs, [array(o) for o in check["outputs"]]


def build(header: dict, blob: memoryview, inputs: dict):
  from tinygrad.device import Buffer, Device
  from tinygrad.dtype import dtypes
  from tinygrad.engine.jit import CapturedJit, _prepare_jit_inputs, _TinyJit, jit_lower
  from tinygrad.uop.ops import Ops, UOp

  if header["returns"]["kind"] != "NoneType":
    raise PlainFormatError("the model returns tensors, only output buffers are supported")
  input_uops, _, names, input_info = _prepare_jit_inputs((), inputs)
  if names != header["input_names"] or len(input_uops) != len(header["inputs"]):
    raise PlainFormatError(f"unexpected inputs {names}")
  for spec, uop in zip(sorted(header["inputs"], key=lambda s: s["slot"]), input_uops, strict=True):
    if (_dtype(spec["dtype"]), spec["numel"]) != (uop.dtype, uop.max_numel()):
      raise PlainFormatError(f"unexpected input {spec['name']}")

  bases = []
  for entry in header["buffers"]:
    initial = bytes(blob[slice(*entry["init"])]) if "init" in entry else None
    dtype = _dtype(entry["dtype"])
    if entry["nbytes"] % dtype.itemsize:
      raise PlainFormatError(f"buffer byte size is not divisible by {entry['dtype']}")
    buffer = Buffer(Device.DEFAULT, entry["nbytes"] // dtype.itemsize, dtype, initial_value=initial).ensure_allocated()
    bases.append(UOp.from_buffer(buffer))

  def argument(described: dict):
    if "input" in described:
      return input_uops[described["input"]]
    base = bases[described["buffer"]]
    dtype = _dtype(described["dtype"])
    offset, nbytes = described["offset"], described["nbytes"]
    if offset == 0 and nbytes == header["buffers"][described["buffer"]]["nbytes"] and dtype == base.dtype:
      return base
    source = base if base.dtype.itemsize == 1 else base.bitcast(dtypes.uint8)
    return source.shrink(((offset, offset + nbytes),)).bitcast(dtype)

  calls = []
  for call in header["calls"]:
    arguments = [argument(a) for a in call["args"]]
    if call["kind"] == "program":
      calls.append(_program(call, bytes(blob[slice(*call["lib"])])).call(*arguments))
    else:
      calls.append(arguments[0].store_call(arguments[1]))
  linear = jit_lower(UOp(Ops.LINEAR, src=tuple(calls)), set(bases), input_uops)
  return _TinyJit(None, captured=CapturedJit(None, linear, names, input_info))
