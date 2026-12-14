"""
Live mix playback: renders the plan in short chunks just ahead of the
playhead and streams them to the sound card, so you can listen (and seek,
and change settings) without rendering the whole mix first.
"""
import collections
import threading
import time

import numpy as np

from . import dsp
from .dsp import SR
from .renderer import _env, _apply_stems, _make_fx, FX_LEVEL, load_stereo

XF = int(0.04 * SR)          # crossfade between chunks (hides seams)
PRE = 0.6                    # seconds rendered before each chunk to warm up filters / stretcher


class AudioCache:
    def __init__(self, size=6):
        self.size = size
        self.d = collections.OrderedDict()
        self.lock = threading.Lock()

    def get(self, path):
        with self.lock:
            if path in self.d:
                self.d.move_to_end(path)
                return self.d[path]
        x = load_stereo(path)
        with self.lock:
            self.d[path] = x
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        return x


def _segment(P, x, a, b, plan, keylock, stems_engine, is_start, is_end):
    """Render one track/loop for mix time [a, b) with all its automation."""
    y = dsp.render_track_audio(x, P["tmap"], a, b, keylock=keylock,
                               pitch_pts=P.get("pitch_pts") if keylock else None)
    if len(y) == 0:
        return y
    t = a + np.arange(len(y)) / SR
    y = _apply_stems(y, t, P, stems_engine)
    e_lo, e_hi = _env(P["env"]["lo"], t), _env(P["env"]["hi"], t)
    if e_lo is not None or e_hi is not None:
        lo, hi = dsp.split_bands(y)
        y = lo * (e_lo[:, None] if e_lo is not None else 1) + hi * (e_hi[:, None] if e_hi is not None else 1)
    for f in P["filters"]:
        pts = sorted(f["points"])
        if pts[-1][0] < a or pts[0][0] > b:
            continue
        s0 = int(max(0, (pts[0][0] - a) * SR))
        s1 = int(min(len(y), (pts[-1][0] - a) * SR + 1))
        if s1 - s0 < 64:
            continue
        fr = np.interp(t[s0:s1], [p[0] for p in pts], [p[1] for p in pts])
        filt = dsp.filter_sweep(y[s0:s1], f["kind"], fr)
        if s1 < len(y):
            xf = min(len(filt), int(0.03 * SR))
            w = dsp.fade(xf, "out")[:, None]
            filt[-xf:] = filt[-xf:] * w + y[s1 - xf:s1] * (1 - w)
        y[s0:s1] = filt
    e_v = _env(P["env"]["vol"], t)
    e_u = _env(P["env"].get("fade"), t)
    if e_u is not None:
        e_v = e_u if e_v is None else e_v * e_u
    if e_v is not None:
        y *= e_v[:, None]
    f = min(len(y) // 4, int(0.006 * SR))
    if f > 0:
        if is_start:
            y[:f] *= dsp.fade(f, "in")[:, None]
        if is_end:
            y[-f:] *= dsp.fade(f, "out")[:, None]
    return y * (10 ** (P["gain_db"] / 20))


def render_window(plan, t0, t1, keylock=True, cache=None, stems_engine=None, fx_cache=None):
    """Mix audio for mix time [t0, t1) -> (n, 2) float32 (not limited)."""
    cache = cache or AudioCache()
    engine = stems_engine or plan.get("stems", "off")
    n = int(round((t1 - t0) * SR))
    out = np.zeros((n, 2), np.float32)
    items = [(P, False) for P in plan["tracks"]] + [(A, True) for A in plan.get("aux", [])]
    for P, is_aux in items:
        m0, m1 = P["mix_start_play"], P["mix_end"]
        if m1 <= t0 or m0 >= t1:
            continue
        a = max(m0, t0 - PRE)
        b = min(m1, t1)
        x = cache.get(P["track"]["path"])
        y = _segment(P, x, a, b, plan, keylock, engine, is_start=(a == m0), is_end=(b == m1))
        i0 = int(round((a - t0) * SR))
        s, e = max(0, i0), min(n, i0 + len(y))
        if e > s:
            out[s:e] += y[s - i0:e - i0]
    # effects (generated whole once, then sliced)
    fx_cache = fx_cache if fx_cache is not None else {}
    gains = {P["track"]["path"]: 10 ** (P["gain_db"] / 20) for P in plan["tracks"]}
    for k, e in enumerate(plan["fx"]):
        if e["mix_end"] <= t0 or e["mix_start"] >= t1:
            continue
        key = (k, e["type"], round(e["mix_start"], 4))
        fxa = fx_cache.get(key)
        if fxa is None:
            x = cache.get(e["owner"])
            g = FX_LEVEL.get(e["type"], gains.get(e["owner"], 1.0))
            fxa = _make_fx(e, x) * g
            fx_cache[key] = fxa
        j0 = int(round((e["mix_start"] - t0) * SR))
        s, en = max(0, j0), min(n, j0 + len(fxa))
        if en > s:
            out[s:en] += fxa[s - j0:en - j0]
    return out


def soft_limit(c, knee=0.85):
    a = np.abs(c)
    over = a > knee
    if np.any(over):
        c = c.copy()
        c[over] = np.sign(c[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return np.clip(c, -0.999, 0.999)


class ChunkStream:
    """Background renderer producing seamless chunks from a start time."""

    def __init__(self, plan, start, keylock, chunk=3.0, ahead=9.0):
        self.plan = plan
        self.keylock = keylock
        self.chunk = chunk
        self.ahead = ahead
        self.pos = start                # next mix time to render
        self.start = start
        self.q = collections.deque()    # rendered int16 byte blocks
        self.queued_s = 0.0
        self.lock = threading.Lock()
        self.stop_ev = threading.Event()
        self.cache = AudioCache()
        self.fx_cache = {}
        self.tail = None                # previous chunk's crossfade tail
        self.recent = collections.deque(maxlen=8)   # (mix start, float audio) for the visualizer
        self.lim = dsp.Limiter()
        self.done = False
        self.error = None
        self.busy_until = start         # end of the chunk being rendered right now
        self.first = True
        engine = plan.get("stems", "off")
        self.engine = "dsp" if engine == "demucs" else engine   # AI is too slow for live; export uses it
        self._spawn()

    def _spawn(self):
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def frontier(self):
        """First mix time not yet rendered (or being rendered)."""
        with self.lock:
            return max(self.pos, self.busy_until)

    def swap_plan(self, plan, F):
        """Switch to `plan` without dropping buffered audio. Only allowed if
        nothing at or after mix time F has been rendered yet (plan must match
        the old one before F)."""
        with self.lock:
            if max(self.pos, self.busy_until) > F:
                return False
            self.plan = plan
            self.fx_cache = {}
            restart = self.done or not self.th.is_alive()
            self.done = False
        if restart and not self.stop_ev.is_set():
            self._spawn()
        return True

    def _run(self):
        try:
            while not self.stop_ev.is_set():
                with self.lock:
                    plan, fx_cache = self.plan, self.fx_cache
                    dur = plan["duration"]
                    if self.pos >= dur:
                        self.done = True
                        break
                    q = self.queued_s
                    if q < self.ahead:
                        ln = min(1.5 if self.first else self.chunk, dur - self.pos)
                        self.busy_until = self.pos + ln + XF / SR
                if q >= self.ahead:
                    time.sleep(0.05)
                    continue
                y = render_window(plan, self.pos, self.pos + ln + XF / SR, self.keylock,
                                  self.cache, self.engine, fx_cache)
                body, tail = y[:-XF], y[-XF:]
                if self.tail is not None and len(body) >= XF:
                    w = np.sin(np.linspace(0, np.pi / 2, XF))[:, None].astype(np.float32)
                    body[:XF] = body[:XF] * w + self.tail * np.cos(np.linspace(0, np.pi / 2, XF))[:, None]
                self.tail = tail
                body = self.lim.process(body)
                pcm = (body * 32767).astype("<i2").tobytes()
                with self.lock:
                    self.q.append(pcm)
                    self.recent.append((self.pos, body))
                    self.queued_s += len(body) / SR
                    self.pos += ln
                    self.busy_until = self.pos + XF / SR     # the crossfade tail is already rendered
                self.first = False
        except Exception as e:  # surface to the UI
            import traceback
            traceback.print_exc()
            self.error = str(e)

    def take(self, max_bytes):
        out = bytearray()
        with self.lock:
            while self.q and len(out) < max_bytes:
                blk = self.q[0]
                need = max_bytes - len(out)
                if len(blk) <= need:
                    out += blk
                    self.q.popleft()
                else:
                    need -= need % 4
                    out += blk[:need]
                    self.q[0] = blk[need:]
            self.queued_s -= len(out) / (SR * 4)
        return bytes(out)

    def audio_at(self, t, n=2048):
        """Mono samples of the mix around mix time t (for the visualizer)."""
        with self.lock:
            blocks = list(self.recent)
        for t0, y in blocks:
            i = int((t - t0) * SR)
            if 0 <= i and i + n <= len(y):
                return y[i:i + n].mean(axis=1)
        return None

    def buffered(self):
        with self.lock:
            return self.queued_s

    def stop(self):
        self.stop_ev.set()


class LivePlayer:
    """Streams the mix to the sound card (Qt QAudioSink, push mode)."""

    def __init__(self, parent=None, on_position=None, on_state=None):
        from PySide6.QtCore import QTimer
        from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
        fmt = QAudioFormat()
        fmt.setSampleRate(SR)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.Int16)
        self.fmt = fmt
        self.QAudioSink, self.QMediaDevices = QAudioSink, QMediaDevices
        self.parent = parent
        self.sink = None
        self.io = None
        self.stream = None
        self.plan = None
        self.keylock = True
        self.start_t = 0.0
        self.written = 0
        self.playing = False
        self.on_position = on_position
        self.on_state = on_state
        self.timer = QTimer(parent)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._pump)

    # ------------------------------------------------------------ control
    def set_plan(self, plan, keylock=True):
        """Swap in a new plan; if playing, continue from the same spot with it."""
        self.plan = plan
        self.keylock = keylock
        if self.playing:
            self.play(self.position())

    def play(self, t=None):
        if not self.plan:
            return
        if t is None:
            t = self.position() if self.stream else 0.0
        t = float(np.clip(t, 0, max(0.0, self.plan["duration"] - 0.5)))
        self._teardown()
        self.start_t = t
        self.written = 0
        self.stream = ChunkStream(self.plan, t, self.keylock)
        dev = self.QMediaDevices.defaultAudioOutput()
        if dev.isNull():
            self._teardown()
            self._state("error: no audio output device found")
            return
        self.sink = self.QAudioSink(dev, self.fmt, self.parent)
        self.sink.setBufferSize(int(SR * 4 * 0.5))
        self.io = self.sink.start()
        self.playing = True
        self.timer.start()
        self._state("buffering")

    def pause(self):
        if self.sink and self.playing:
            self.sink.suspend()
            self.playing = False
            self.timer.stop()
            self._state("paused")

    def resume(self):
        if self.sink and not self.playing:
            self.sink.resume()
            self.playing = True
            self.timer.start()
            self._state("playing")
        elif not self.sink:
            self.play()

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            self.resume()

    def stop(self):
        self._teardown()
        self.playing = False
        self._state("stopped")

    def seek(self, t):
        if self.playing:
            self.play(t)
        else:
            self._teardown()
            self.start_t = t
            if self.on_position:
                self.on_position(t)

    def splice_plan(self, plan, F):
        """Hot-swap to a plan that matches the current one before mix time F.
        Keeps the buffered audio, so there's no gap. False if F was already rendered."""
        if not self.stream or not self.stream.swap_plan(plan, F):
            return False
        self.plan = plan
        return True

    def frontier(self):
        return self.stream.frontier() if self.stream else None

    def audio_at(self, t, n=2048):
        return self.stream.audio_at(t, n) if self.stream else None

    def position(self):
        if self.sink is None:
            return self.start_t
        played = self.sink.processedUSecs() / 1e6
        return self.start_t + played

    # ------------------------------------------------------------ internals
    def _teardown(self):
        self.timer.stop()
        if self.stream:
            self.stream.stop()
            self.stream = None
        if self.sink:
            try:
                self.sink.stop()
            except Exception:
                pass
            self.sink.deleteLater()
            self.sink = None
            self.io = None

    def _state(self, s):
        if self.on_state:
            self.on_state(s)

    def _pump(self):
        if not (self.sink and self.io and self.stream):
            return
        if self.stream.error:
            err = self.stream.error
            self.stop()
            self._state("error: " + err)
            return
        free = self.sink.bytesFree()
        if free >= 4096:
            data = self.stream.take(free)
            if data:
                self.io.write(data)
                self.written += len(data)
                self._state("playing")
            elif self.stream.done and self.sink.bytesFree() >= self.sink.bufferSize():
                self.stop()
                return
            elif not self.stream.done:
                self._state("buffering")
        if self.on_position:
            self.on_position(self.position())
