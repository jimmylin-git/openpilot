DISPLAY_PROCS = frozenset(("webrtcd", "stream_encoderd"))


def blocking_not_running(not_running: set[str], opview_on: bool) -> set[str]:
  return not_running - DISPLAY_PROCS if opview_on else not_running
