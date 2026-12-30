import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def test_modeld_accepts_external_egpu_loader_without_stock_model():
  tree = ast.parse((ROOT / "openpilot/selfdrive/modeld/modeld.py").read_text(encoding="utf-8"))
  main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
  assert [arg.arg for arg in main.args.args] == ["demo", "egpu_loader"]
  source = ast.unparse(main)
  assert "EGPU = egpu_loader is not None" in source
  assert "CHESTNUT = EGPU" in source
  assert "cable_connected() and not usb_host_connected()" not in source
  assert "model = egpu_loader(cam_w, cam_h)" in source
  assert "if EGPU or not model.chestnut:" in source
  assert "model.get_action(" in source


def test_manager_routes_stock_and_cached_egpu_exclusively():
  process = ast.parse((ROOT / "openpilot/system/manager/process_config.py").read_text(encoding="utf-8"))
  stock = next(node for node in process.body if isinstance(node, ast.FunctionDef) and node.name == "stock_modeld")
  assert "not EGPU_ROUTE.update(started, params)" in ast.unparse(stock)
  procs = ast.parse((ROOT / "dragonpilot/system/manager/procs/75_egpu.py").read_text(encoding="utf-8"))
  source = ast.unparse(procs)
  assert "NativeProcess('modeld_egpu'" in source
  assert "PythonProcess('egpu_manager'" in source
  assert "_egpu_model" in source


def test_cached_runner_uses_v1_cereal_and_finish_callback():
  path = ROOT / "dragonpilot/egpu/runner.py"
  source = path.read_text(encoding="utf-8")
  tree = ast.parse(source)
  run = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "run")
  run_source = ast.unparse(run)
  assert "from openpilot.cereal import log" in source
  assert "from cereal import log" not in source
  assert "after_enqueue is not None" in run_source
  assert "for attempt in range(2)" in run_source
  assert "usbgpu_bus_lock()" in source
  assert "result = self._run(bufs, transforms, inputs)" in run_source
  assert "model output not finite" in source
  assert run_source.index("after_enqueue()") > run_source.index("with usbgpu_bus_lock():")
  assert "with usbgpu_bus_lock():\n          self.reset()" in source


def test_external_egpu_initialization_excludes_cluster_usb_transfers():
  source = (ROOT / "dragonpilot/egpu/modeld_egpu.py").read_text(encoding="utf-8")
  tree = ast.parse(source)
  loader = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "make_loader")
  body = ast.unparse(loader)
  assert "with usbgpu_bus_lock():" in body
  assert body.index("m = EgpuModelState") > body.index("with usbgpu_bus_lock():")
  assert body.index("m.warmup()") > body.index("m = EgpuModelState")
  assert body.index("params.put_bool(P_LOADING, False)") > body.index("t.join(BIG_MODEL_TIMEOUT)")
  assert body.index("params.put_bool(P_RUNNING, True)") > body.index("t.join(BIG_MODEL_TIMEOUT)")
  assert "ltssm is not None else 'unavailable'" in body


def test_external_egpu_records_failures_before_fallible_startup_imports():
  source = (ROOT / "dragonpilot/egpu/modeld_egpu.py").read_text(encoding="utf-8")
  startup_failure = source.index('raise RuntimeError(f"eGPU startup failed before modeld entry: {e!r}")')
  assert source.index("_startup_params.put_bool(P_LOADING, True") < source.index("import tg_env")
  assert source.index("_startup_params.put_bool(P_FAILED, True") < startup_failure
  assert source.index("tg_env.check()") < startup_failure


def test_hardwared_chestnut_io_uses_egpu_bus_lock():
  monitoring = (ROOT / "openpilot/system/hardware/chestnut/monitoring.py").read_text(encoding="utf-8")
  monitoring_tree = ast.parse(monitoring)
  read_state = next(
    node for node in monitoring_tree.body if isinstance(node, ast.FunctionDef) and node.name == "read_chestnut_state")
  read_source = ast.unparse(read_state)
  assert "with usbgpu_bus_lock():" in read_source
  assert read_source.index("handle.controlRead") > read_source.index("with usbgpu_bus_lock():")

  hardwared = (ROOT / "openpilot/system/hardware/hardwared.py").read_text(encoding="utf-8")
  hardware_tree = ast.parse(hardwared)
  chestnut = next(node for node in hardware_tree.body if isinstance(node, ast.ClassDef) and node.name == "Chestnut")
  flash = next(node for node in chestnut.body if isinstance(node, ast.FunctionDef) and node.name == "flash")
  flash_source = ast.unparse(flash)
  assert "with usbgpu_bus_lock():" in flash_source
  assert flash_source.index("subprocess.run") > flash_source.index("with usbgpu_bus_lock():")
  flashing = next(node for node in chestnut.body if isinstance(node, ast.FunctionDef) and node.name == "flashing")
  assert "STARTUP_TIMEOUT" not in ast.unparse(flashing)
  assert "timeout=CHESTNUT_FLASH_TIMEOUT + 10.0" in flash_source
  assert "'sudo', 'timeout', '-k', '5s'" in flash_source


def test_compile_and_pcie_probe_exclude_cluster_usb_traffic():
  usb_source = (ROOT / "dragonpilot/egpu/usb.py").read_text(encoding="utf-8")
  assert "with usbgpu_bus_lock():" in usb_source

  manager_source = (ROOT / "dragonpilot/egpu/manager.py").read_text(encoding="utf-8")
  manager_tree = ast.parse(manager_source)
  manager = next(
    node for node in manager_tree.body if isinstance(node, ast.ClassDef) and node.name == "EgpuModelManager")
  compile_method = next(
    node for node in manager.body if isinstance(node, ast.FunctionDef) and node.name == "_run_compile")
  compile_source = ast.unparse(compile_method)
  assert "with usbgpu_bus_lock():" in compile_source
  assert compile_source.index("subprocess.Popen") > compile_source.index("with usbgpu_bus_lock():")


def test_missing_egpu_checks_usb_before_stale_presence_param():
  source = (ROOT / "dragonpilot/egpu/bundles.py").read_text(encoding="utf-8")
  tree = ast.parse(source)
  route = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "egpu_should_drive")
  body = ast.unparse(route)
  assert "present = egpu_present()" in body
  assert 'if not present:' in body
  assert 'if not params.get_bool(P_PRESENT)' not in body


def test_route_retries_one_cold_start_failure_after_delay():
  source = (ROOT / "dragonpilot/egpu/bundles.py").read_text(encoding="utf-8")
  assert "self._attempts < 2" in source
  assert "params.put_bool(P_FAILED, False, block=True)" in source
  assert "time.monotonic() - self._failed_at < self.retry_delay()" in source
  assert "return 15.0" in source
