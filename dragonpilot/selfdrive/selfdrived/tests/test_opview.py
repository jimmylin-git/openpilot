import unittest

from dragonpilot.selfdrive.selfdrived.opview import blocking_not_running


class TestBlockingNotRunning(unittest.TestCase):
  def test_off_is_upstream(self):
    for procs in (set(), {"webrtcd"}, {"stream_encoderd", "webrtcd"}, {"webrtcd", "modeld"}):
      with self.subTest(procs=procs):
        self.assertEqual(blocking_not_running(procs, False), procs)

  def test_on_ignores_only_the_display(self):
    self.assertEqual(blocking_not_running({"webrtcd", "stream_encoderd"}, True), set())
    self.assertEqual(blocking_not_running({"webrtcd", "modeld", "encoderd"}, True), {"modeld", "encoderd"})

  def test_input_is_not_mutated(self):
    procs = {"webrtcd", "modeld"}
    blocking_not_running(procs, True)
    self.assertEqual(procs, {"webrtcd", "modeld"})


if __name__ == "__main__":
  unittest.main()
