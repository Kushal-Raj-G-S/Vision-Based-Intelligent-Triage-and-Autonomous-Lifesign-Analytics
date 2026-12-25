"""One camera, one reader, any number of viewers.

Every open page used to run its own copy of the frame loop on the single shared camera: two tabs each took half the frames and fed the same
engines twice, which spoiled both readings. Now one background thread runs the loop and publishes the newest picture; every page only looks.
A slow or frozen page skips pictures instead of slowing the measurement down.
"""
import logging
import threading
import time

log = logging.getLogger("vital.feed")
IDLE_S = 2.0            # nobody watching for this long: stop reading (a page reload reconnects well within it)


class _Feed:
    def __init__(self, epoch):
        self.epoch, self.cond = epoch, threading.Condition()
        self.chunk, self.seq, self.done = None, 0, False
        self.viewers = []                                   # styles of the pages watching, oldest first


class Hub:
    def __init__(self, make_frames):
        """make_frames(style) -> the frame-loop generator; style() -> (clean, pulse) wanted right now."""
        self.make, self.lock, self.feed, self.epoch = make_frames, threading.Lock(), None, 0

    def new_session(self):
        """The camera was reopened or released: the running loop belongs to the old session and must end."""
        with self.lock:
            self.epoch += 1

    def _join(self, style):
        with self.lock:
            f = self.feed
            if f is None or f.done or f.epoch != self.epoch:
                old, f = f, _Feed(self.epoch)
                self.feed = f
                f.viewers.append(style)
                threading.Thread(target=self._run, args=(f, old), name="camera-feed", daemon=True).start()
            else:
                f.viewers.append(style)
            return f

    def _run(self, f, old):
        if old is not None:
            with old.cond:                                  # never two loops on one camera, not even for a frame
                old.cond.wait_for(lambda: old.done, timeout=3.0)
        last = (False, False)

        def style():
            nonlocal last
            v = f.viewers[-1:]                              # the page opened last decides how the picture is drawn
            last = v[0] if v else last
            return last
        frames, alone = self.make(style), None
        try:
            for chunk in frames:
                with f.cond:
                    f.chunk, f.seq = chunk, f.seq + 1
                    f.cond.notify_all()
                alone = None if f.viewers else (alone or time.monotonic())
                if f.epoch != self.epoch:
                    break
                if alone and time.monotonic() - alone > IDLE_S:
                    with self.lock:                         # decided under the lock, so a page cannot join a feed that is ending
                        if not f.viewers:
                            f.done = True
                            break
        except Exception:                                   # noqa: BLE001  the pages must be told, not left waiting
            log.exception("camera feed stopped by an error")
        finally:
            frames.close()
            with f.cond:
                f.done = True
                f.cond.notify_all()

    def stream(self, clean=False, pulse=False):
        style = (bool(clean), bool(pulse))
        f, seen = self._join(style), 0
        try:
            while True:
                if f.done and f.epoch != self.epoch:        # another page started a new scan: follow it
                    self._leave(f, style)
                    f, seen = self._join(style), 0
                with f.cond:
                    f.cond.wait_for(lambda: f.seq != seen or f.done, timeout=1.0)
                    chunk, now, done = f.chunk, f.seq, f.done
                if now != seen:
                    seen = now
                    yield chunk
                elif done:
                    return
        finally:
            self._leave(f, style)

    def _leave(self, f, style):
        with self.lock:
            if style in f.viewers:
                f.viewers.remove(style)
