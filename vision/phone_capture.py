"""USB phone frame grabber: adb screenrecord H.264 stream -> ffmpeg -> newest RGB frame.
Decisions at 2 Hz; get() waits at most 150 ms for a new frame, then reuses the last valid one."""
import subprocess, threading, time

W, H = 720, 1600  # decode size; all calibration is in screen fractions, so resolution is free
# No picture for this long: restart the stream, the link may be dead without having closed. A still screen
# (menus) also sends nothing, so this must be far longer than any normal pause; an exited process restarts at once.
SILENT_S = 30
RESTART_S = 1.0  # pause before restarting a crashed capture worker
MAX_ERRORS = 5  # this many crashes in a row with no picture in between: get() raises instead of serving stale data


class PhoneCapture:
    def __init__(self, serial=None):
        from vision.adb_executor import validate_serial

        serial = validate_serial(serial)
        self.adb = ["adb"] + (["-s", serial] if serial else [])
        self._cond = threading.Condition()
        self._frame, self._ts, self._given = None, 0, 0
        self._stop, self._procs, self._heard = False, [], time.monotonic()
        self.stale_reuses = 0
        self.errors, self.last_error, self.bad_streak = 0, None, 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        # The worker must never die quietly: a crash here (ffmpeg or adb missing, bad frame, ...) used to end the
        # thread, and get() then served the last frame as "stale" forever. Log, tear down, retry.
        while not self._stop:
            try:
                self._run()
            except Exception as e:
                self.errors += 1
                self.bad_streak += 1
                self.last_error = repr(e)
                print(f"[phone_capture] capture worker crashed, restarting in {RESTART_S:g} s: {e!r}", flush=True)
                self._kill()
                time.sleep(RESTART_S)

    def _run(self):
        import numpy as np
        n = W * H * 3
        while not self._stop:  # screenrecord caps at 180 s per run -> restart
            rec = subprocess.Popen(self.adb + ["exec-out", "screenrecord", "--output-format=h264", "--size", f"{W}x{H}",
                                               "--bit-rate", "8000000", "--time-limit", "180", "-"],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._procs = [rec]  # registered at once: if the ffmpeg start below fails, _kill() still reaches rec
            # small probesize matters: the default buffers megabytes before emitting frame 1.
            # NO "-fflags nobuffer": it drops the packets read while probing, i.e. the first IDR frame, so the decoder
            # starts on a P frame, hits "Frame num gap", and synthesizes ~65k missing frames: ~10 s with no picture
            # at every (re)start. Without it, frame 1 arrives ~0.4 s after launch. "-threads 1" + low_delay: no
            # frame-threading queue, each frame is emitted as soon as it is decoded.
            try:
                dec = subprocess.Popen(["ffmpeg", "-loglevel", "quiet", "-probesize", "32", "-analyzeduration", "0",
                                        "-flags", "low_delay", "-threads", "1", "-f", "h264", "-i", "-",
                                        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                       stdin=rec.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            finally:
                if rec.stdout is not None:
                    rec.stdout.close()
            self._procs, self._heard = [rec, dec], time.monotonic()
            while not self._stop:
                buf = dec.stdout.read(n)
                if len(buf) < n:
                    break
                self._heard = time.monotonic()
                self.bad_streak = 0
                im = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                if im[::16, ::16].std() < 5:  # black / blank frame
                    continue
                with self._cond:
                    self._frame, self._ts = im, int(time.time() * 1000)
                    self._cond.notify_all()
            self._kill()
            time.sleep(0.2)

    def _kill(self):  # only processes we started; the phone side exits when its pipe closes
        procs, self._procs = list(self._procs), []
        for p in procs:
            try:
                p.kill()  # not terminate(): ffmpeg ignores SIGTERM while blocked on a full pipe
            except OSError:
                pass
            try:
                p.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                pass
            for stream in (p.stdin, p.stdout, p.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def get(self, timeout=0.15):
        """-> (frame RGB uint8 [H,W,3] or None, host receive time ms, is_stale)"""
        if not self._thread.is_alive() and not self._stop:
            raise RuntimeError(f"phone capture worker is not running (last error: {self.last_error})")
        if getattr(self, "bad_streak", 0) >= MAX_ERRORS and not self._stop:  # adb/ffmpeg stays broken: say so
            raise RuntimeError(f"phone capture failed {self.bad_streak} times in a row (last error: {self.last_error})")
        with self._cond:
            fresh = self._cond.wait_for(lambda: self._ts > self._given, timeout)
            silent = time.monotonic() - self._heard > SILENT_S
            if silent:
                self._heard = time.monotonic()
            self.stale_reuses += not fresh
            self._given = self._ts
            got = self._frame, self._ts, not fresh
        if silent:  # outside the lock: _kill waits for the processes to exit
            self._kill()  # ends the blocked read in _loop, which starts a new stream
        return got

    def peek(self):
        """-> (newest frame or None, its host receive time ms), without waiting or marking it as given."""
        with self._cond:
            return self._frame, self._ts

    def close(self):
        self._stop = True
        self._kill()
