"""Optional Windows test loop when asyncio's loopback socketpair is unavailable."""
import asyncio
import sys


def make_loop():
    if sys.platform != "win32":
        return asyncio.new_event_loop()

    class ShortPoll(asyncio.windows_events.IocpProactor):
        def select(self,timeout=None):
            return super().select(.01 if timeout is None else min(.01,timeout))

    class InProcess(asyncio.ProactorEventLoop):
        # Thread wakeups use 10 ms polling in this test harness only.
        def _make_self_pipe(self):
            self._ssock = self._csock = None

        def _loop_self_reading(self,f=None):
            return

        def _close_self_pipe(self):
            self._ssock = self._csock = None

    return InProcess(ShortPoll())
