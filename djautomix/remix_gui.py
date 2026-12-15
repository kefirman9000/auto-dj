"""Remix tab: layer new Studio Lab parts on a song, rebuild it in another genre, or mash two songs up."""
import os
import random
import traceback

import numpy as np
import soundfile as sf

from PySide6.QtCore import Qt, QThread, Signal, QTimer, QSettings
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton, QComboBox, QCheckBox, QSpinBox,
    QDoubleSpinBox, QGroupBox, QLineEdit, QFileDialog, QMessageBox, QProgressBar, QFrame, QCompleter,
    QSizePolicy, QToolButton,
)

from . import studiolab, stems as stem_mod, chords
from .analysis import analyze_cached
from .dsp import SR
from .remix import RemixEngine, RemixSettings, Cancelled, MODE_LABELS, plan_tempo

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif", ".opus", ".wma"}
SECTION_COLORS = {"Intro": "#3b82f6", "Build": "#f59e0b", "Drop": "#ef4444", "Chorus": "#ef4444",
                  "Breakdown": "#10b981", "Verse": "#8b8f98", "Outro": "#6366f1"}
DEFAULT_ADD = {"layer": ["drums", "pad"], "genre": ["drums", "bass", "chords", "pad"], "mashup": []}


def fmt(sec):
    sec = max(0, int(sec))
    return f"{sec // 60}:{sec % 60:02d}"


# ------------------------------------------------------------------ workers
class AnalyzeThread(QThread):
    done = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            t = analyze_cached(self.path)
            c = chords.detect(t)
            t = dict(t, _chords=c)
            self.done.emit(self.path, t)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(self.path, str(e))


class RemixWorker(QThread):
    progress = Signal(float, str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, settings, a, b, out, window=None, tracks=None):
        super().__init__()
        self.s, self.a, self.b, self.out, self.window = settings, a, b, out, window
        self.tracks = tracks or {}
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            eng = RemixEngine(log=print, progress=lambda f, m: self.progress.emit(f, m),
                              cancel=lambda: self._cancel)
            cached = self.tracks
            orig = eng.analyze
            eng.analyze = lambda p: cached.get(p) or orig(p)     # keeps the detected chords
            r = eng.render(self.s, self.a, self.b, self.out, self.window)
            self.done.emit(r)
        except Cancelled:
            self.failed.emit("Cancelled")
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e) or e.__class__.__name__)


# ------------------------------------------------------------------ player
class FilePlayer:
    """Plays a rendered file through Qt's audio sink (push mode, like the live mixer)."""

    def __init__(self, parent, on_position=None, on_state=None):
        from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
        fmt = QAudioFormat()
        fmt.setSampleRate(SR)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.Int16)
        self.fmt, self.QAudioSink, self.QMediaDevices = fmt, QAudioSink, QMediaDevices
        self.parent = parent
        self.data = None
        self.sink = self.io = None
        self.pos = 0
        self.start_t = 0.0
        self.playing = False
        self.on_position, self.on_state = on_position, on_state
        self.timer = QTimer(parent, interval=20, timeout=self._pump)

    def load(self, path):
        self.stop()
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        if sr != SR:
            import librosa
            x = librosa.resample(x.T, orig_sr=sr, target_sr=SR).T
        self.data = (np.clip(x[:, :2], -1, 1) * 32767).astype("<i2").tobytes()
        self.start_t = 0.0

    @property
    def duration(self):
        return len(self.data) / (4 * SR) if self.data else 0.0

    def play(self, t=None):
        if not self.data:
            return
        t = self.position() if t is None else t
        t = max(0.0, min(t, self.duration - 0.1))
        self._teardown()
        dev = self.QMediaDevices.defaultAudioOutput()
        if dev.isNull():
            if self.on_state:
                self.on_state("error: no audio output device found")
            return
        self.sink = self.QAudioSink(dev, self.fmt, self.parent)
        self.sink.setBufferSize(int(SR * 4 * 0.3))
        self.io = self.sink.start()
        self.start_t = t
        self.pos = int(t * SR) * 4
        self.playing = True
        self.timer.start()
        if self.on_state:
            self.on_state("playing")

    def pause(self):
        if self.playing:
            self.start_t = self.position()
            self._teardown()
            self.playing = False
            if self.on_state:
                self.on_state("paused")

    def stop(self):
        self._teardown()
        self.playing = False
        self.start_t = 0.0
        if self.on_state:
            self.on_state("stopped")

    def seek(self, t):
        if self.playing:
            self.play(t)
        else:
            self.start_t = t
            if self.on_position:
                self.on_position(t)

    def position(self):
        if self.sink is None:
            return self.start_t
        return self.start_t + self.sink.processedUSecs() / 1e6

    def _teardown(self):
        self.timer.stop()
        if self.sink:
            try:
                self.sink.stop()
            except Exception:
                pass
            self.sink.deleteLater()
        self.sink = self.io = None

    def _pump(self):
        if not (self.sink and self.io):
            return
        free = self.sink.bytesFree()
        if free >= 4096 and self.pos < len(self.data):
            n = (free // 4) * 4
            self.io.write(self.data[self.pos:self.pos + n])
            self.pos += n
        elif self.pos >= len(self.data) and self.sink.bytesFree() >= self.sink.bufferSize():
            self.stop()
            return
        if self.on_position:
            self.on_position(self.position())


# ------------------------------------------------------------------ widgets
class SongSlot(QFrame):
    """A drop target for one song: shows its tempo, key and the chords that were found."""
    changed = Signal(str)

    def __init__(self, title, hint):
        super().__init__()
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("SongSlot { border: 1px dashed #3a4150; border-radius: 6px; background:#1b1e24; }")
        self.path = None
        self.track = None
        lay = QHBoxLayout(self)
        self.title = QLabel(f"<b>{title}</b>")
        self.title.setMinimumWidth(64)
        self.info = QLabel(f"<span style='color:#7b8494'>{hint}</span>")
        self.info.setWordWrap(True)
        self.info.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        b = QPushButton("Browse…")
        b.clicked.connect(self.browse)
        lay.addWidget(self.title)
        lay.addWidget(self.info, 1)
        lay.addWidget(b)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.splitext(p)[1].lower() in AUDIO_EXT:
                self.set_path(p)
                break
        e.acceptProposedAction()

    def browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose a song", "",
                                           "Audio (" + " ".join("*" + x for x in sorted(AUDIO_EXT)) + ")")
        if p:
            self.set_path(p)

    def set_path(self, p):
        self.path = p
        self.track = None
        self.info.setText(f"<b>{os.path.basename(p)}</b><br><span style='color:#f59e0b'>analyzing…</span>")
        self.changed.emit(p)

    def set_track(self, t):
        self.track = t
        c = t.get("_chords") or {}
        secs = " · ".join(f"{s['label']}" for s in t["sections"][:8])
        self.info.setText(
            f"<b>{t['title']}</b><br>{t['bpm']:.1f} BPM · {t['key']} ({t['camelot']}) · {fmt(t['duration'])}"
            f" · chords <b>{c.get('roman', '?')}</b> ({c.get('chords', '')}"
            + (f", in {c['key']}" if c.get('key') and c.get('key') != t['key'] else "") + ")"
            f"<br><span style='color:#7b8494'>{secs}</span>")

    def set_error(self, msg):
        self.info.setText(f"<b>{os.path.basename(self.path or '')}</b><br><span style='color:#ef4444'>{msg}</span>")


class SectionBar(QWidget):
    """The rendered remix as coloured sections, with a playhead. Click to seek."""
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(150)
        self.sections, self.duration, self.playhead = [], 0.0, 0.0
        self.peaks = None

    def set_result(self, sections, duration, path=None):
        self.sections, self.duration, self.playhead = sections, duration, 0.0
        self.peaks = None
        if path:
            try:
                x, _ = sf.read(path, dtype="float32", always_2d=True)
                m = x.mean(axis=1) ** 2
                n = 1200
                k = max(1, len(m) // n)
                r = np.sqrt(m[:k * n].reshape(-1, k).mean(axis=1)) if len(m) >= n else np.sqrt(m)
                self.peaks = r / (r.max() + 1e-9) * 0.95
            except Exception:
                self.peaks = None
        self.update()

    def set_playhead(self, t):
        self.playhead = t
        self.update()

    def mousePressEvent(self, e):
        if self.duration > 0:
            self.seek.emit(max(0.0, e.position().x() / max(1, self.width()) * self.duration))

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1b1e24"))
        if self.duration <= 0:
            p.setPen(QColor("#7b8494"))
            p.drawText(self.rect(), Qt.AlignCenter, "Render a preview or the full remix to hear it here")
            return
        W, H = self.width(), self.height()
        strip = 20
        col = [QColor("#9aa4b2")] * W
        for a, b, lab in self.sections:
            x0, x1 = a / self.duration * W, b / self.duration * W
            if x1 < 0 or x0 > W:
                continue
            c = QColor(SECTION_COLORS.get(lab, "#555"))
            p.fillRect(int(x0), 2, max(1, int(x1 - x0) - 1), strip - 4, c)
            for px in range(max(0, int(x0)), min(W, int(x1))):
                col[px] = c
            if x1 - x0 > 40:
                p.setPen(QColor("#ffffff"))
                p.drawText(int(max(0, x0)) + 4, strip - 6, lab)
        if self.peaks is not None and len(self.peaks):
            mid = strip + (H - strip) / 2
            n = len(self.peaks)
            for px in range(W):
                v = float(self.peaks[min(n - 1, int(px / W * n))])
                h = v * ((H - strip) / 2 - 4)
                p.setPen(col[px])
                p.drawLine(px, int(mid - h), px, int(mid + h))
        x = self.playhead / self.duration * W
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(int(x), 0, int(x), H)


# ------------------------------------------------------------------ the tab
class RemixPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.cfg = QSettings("DJAutoMix", "Remix")
        self.tracks = {}
        self.threads = []
        self.worker = None
        self.last = None
        self.sl_ok = studiolab.available()
        self._build()
        self.player = None
        try:
            self.player = FilePlayer(self, on_position=self._pos, on_state=self._state)
        except Exception as e:
            print("Remix playback unavailable:", e)
        self._mode_changed()

    # ---------------------------------------------------------- layout
    def _build(self):
        lay = QVBoxLayout(self)
        head = QHBoxLayout()
        head.addWidget(QLabel("<b style='font-size:15px'>🎛 Remix maker</b>  <span style='color:#7b8494'>"
                              "new parts written by Studio Lab in your song's key, tempo and chords</span>"))
        head.addStretch()
        self.mode = QComboBox()
        for m, lab in MODE_LABELS.items():
            self.mode.addItem(lab, m)
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.cfg.value("mode", "layer"))))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        head.addWidget(QLabel("Mode:"))
        head.addWidget(self.mode)
        lay.addLayout(head)

        if not self.sl_ok:
            w = QLabel(f"⚠ Studio Lab's generator isn't available ({studiolab.error()}). Mashups still work; "
                       "new parts need it.")
            w.setStyleSheet("color:#f59e0b")
            w.setWordWrap(True)
            lay.addWidget(w)

        self.slot_a = SongSlot("Song", "Drop a song here (or anywhere in this tab)")
        self.slot_b = SongSlot("Song B", "Drop the song that goes underneath (its drums / bass / music)")
        self.slot_a.changed.connect(lambda p: self._analyze(p, self.slot_a))
        self.slot_b.changed.connect(lambda p: self._analyze(p, self.slot_b))
        lay.addWidget(self.slot_a)
        lay.addWidget(self.slot_b)

        row = QHBoxLayout()
        lay.addLayout(row)

        # ---- new parts
        gen = QGroupBox("New parts (Studio Lab)")
        gl = QGridLayout(gen)
        self.style = QComboBox()
        self.style.setEditable(True)
        self.style.setInsertPolicy(QComboBox.NoInsert)
        self.style.setMinimumWidth(260)
        if self.sl_ok:
            try:
                for sid, name, cat, (lo, hi) in studiolab.styles():
                    self.style.addItem(f"{name}  ·  {lo}-{hi} BPM", sid)
            except Exception as e:
                print("Could not list Studio Lab genres:", e)
        comp = self.style.completer()
        comp.setFilterMode(Qt.MatchContains)
        comp.setCompletionMode(QCompleter.PopupCompletion)
        i = self.style.findData(self.cfg.value("style", "liquid_dnb"))
        self.style.setCurrentIndex(max(0, i))
        self.style.currentIndexChanged.connect(self._update_tempo_note)
        gl.addWidget(QLabel("Genre"), 0, 0)
        gl.addWidget(self.style, 0, 1, 1, 3)
        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        self.seed.setValue(int(self.cfg.value("seed", 1)))
        dice = QToolButton()
        dice.setText("🎲")
        dice.setToolTip("New idea: different patterns and sounds, same key and chords")
        dice.clicked.connect(lambda: self.seed.setValue(random.randint(1, 999999)))
        gl.addWidget(QLabel("Idea #"), 1, 0)
        gl.addWidget(self.seed, 1, 1)
        gl.addWidget(dice, 1, 2)
        self.parts = {}
        pw = QWidget()
        pl = QGridLayout(pw)
        pl.setContentsMargins(0, 0, 0, 0)
        for k, (g, lab) in enumerate(studiolab.GROUP_LABELS.items()):
            cb = QCheckBox(lab)
            self.parts[g] = cb
            pl.addWidget(cb, k // 4, k % 4)
        gl.addWidget(QLabel("Add"), 2, 0, Qt.AlignTop)
        gl.addWidget(pw, 2, 1, 1, 3)
        self.prog = QLineEdit()
        self.prog.setPlaceholderText("detected")
        self.prog.setToolTip("Chord progression, one chord per bar, looping: e.g. i-VI-III-VII or 1-6-3-7.\n"
                             "Leave empty to use the chords found in the song.")
        gl.addWidget(QLabel("Chords"), 3, 0)
        gl.addWidget(self.prog, 3, 1, 1, 3)
        gen.setEnabled(self.sl_ok)
        row.addWidget(gen, 3)

        # ---- the original
        orig = QGroupBox("Original")
        ol = QGridLayout(orig)
        self.engine = QComboBox()
        self.engine.addItem("Built-in stems (fast)", "dsp")
        if stem_mod.demucs_available():
            self.engine.addItem("AI stems - Demucs (vocals)", "demucs")
            self.engine.setCurrentIndex(1)
        ol.addWidget(QLabel("Stems"), 0, 0)
        ol.addWidget(self.engine, 0, 1, 1, 3)
        self.keep_lbl = QLabel("Keep")
        ol.addWidget(self.keep_lbl, 1, 0)
        self.keep = {}
        self.b_keep = {}
        kw = QWidget()
        kl = QHBoxLayout(kw)
        kl.setContentsMargins(0, 0, 0, 0)
        for k in ("vocals", "music", "drums", "bass"):
            cb = QCheckBox(k.capitalize())
            self.keep[k] = cb
            kl.addWidget(cb)
        ol.addWidget(kw, 1, 1, 1, 3)
        self.bkeep_lbl = QLabel("From B")
        ol.addWidget(self.bkeep_lbl, 2, 0)
        bw = QWidget()
        bl = QHBoxLayout(bw)
        bl.setContentsMargins(0, 0, 0, 0)
        for k in ("drums", "bass", "music", "vocals"):
            cb = QCheckBox(k.capitalize())
            cb.setChecked(k != "vocals")
            self.b_keep[k] = cb
            bl.addWidget(cb)
        self.bkeep_w = bw
        ol.addWidget(bw, 2, 1, 1, 3)
        self.replace_low = QCheckBox("New bass takes over the low end")
        self.replace_low.setChecked(True)
        ol.addWidget(self.replace_low, 3, 0, 1, 4)
        self.offset_lbl = QLabel("Song A starts")
        self.offset = QSpinBox()
        self.offset.setRange(-256, 256)
        self.offset.setSuffix(" bars")
        self.offset.setToolTip("0 = song A's first drop lands on song B's first drop. Move it in whole bars.")
        self.key_match = QCheckBox("Match keys")
        self.key_match.setChecked(True)
        ol.addWidget(self.offset_lbl, 4, 0)
        ol.addWidget(self.offset, 4, 1)
        ol.addWidget(self.key_match, 4, 2, 1, 2)
        self.trim_a = QCheckBox("Trim to song A (start 16 bars before it, end 8 after)")
        self.trim_a.setChecked(True)
        ol.addWidget(self.trim_a, 5, 0, 1, 4)
        row.addWidget(orig, 3)

        # ---- tempo & levels
        mixb = QGroupBox("Tempo && levels")
        ml = QGridLayout(mixb)
        self.tempo = QComboBox()
        for lab, v in (("Auto", "auto"), ("Keep the song's tempo", "song"), ("Genre tempo", "genre"), ("Custom", "custom")):
            self.tempo.addItem(lab, v)
        self.tempo.currentIndexChanged.connect(self._update_tempo_note)
        self.bpm = QDoubleSpinBox()
        self.bpm.setRange(60, 200)
        self.bpm.setDecimals(1)
        self.bpm.setValue(174)
        self.bpm.setSuffix(" BPM")
        self.bpm.valueChanged.connect(self._update_tempo_note)
        ml.addWidget(QLabel("Tempo"), 0, 0)
        ml.addWidget(self.tempo, 0, 1)
        ml.addWidget(self.bpm, 0, 2)
        self.tempo_note = QLabel("")
        self.tempo_note.setStyleSheet("color:#7b8494")
        self.tempo_note.setWordWrap(True)
        ml.addWidget(self.tempo_note, 1, 0, 1, 3)
        self.gen_db = QDoubleSpinBox()
        self.gen_db.setRange(-24, 12)
        self.gen_db.setSuffix(" dB")
        self.orig_db = QDoubleSpinBox()
        self.orig_db.setRange(-24, 12)
        self.orig_db.setSuffix(" dB")
        ml.addWidget(QLabel("New parts"), 2, 0)
        ml.addWidget(self.gen_db, 2, 1)
        ml.addWidget(QLabel("Original"), 3, 0)
        ml.addWidget(self.orig_db, 3, 1)
        self.export_stems = QCheckBox("Also save every layer (for a DAW)")
        ml.addWidget(self.export_stems, 4, 0, 1, 3)
        row.addWidget(mixb, 2)

        # ---- result
        self.bar = SectionBar()
        self.bar.seek.connect(self._seek)
        lay.addWidget(QLabel("<b>Result</b> <span style='color:#7b8494'>(click to jump)</span>"))
        self.result_lbl = QLabel("")
        self.result_lbl.setStyleSheet("color:#9aa4b2")
        self.result_lbl.setWordWrap(True)
        lay.addWidget(self.bar, 1)
        lay.addWidget(self.result_lbl)

        bot = QHBoxLayout()
        self.btn_preview = QPushButton("⚡ Preview (40 s at the drop)")
        self.btn_preview.clicked.connect(lambda: self.start(preview=True))
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_stop = QPushButton("■ Stop")
        self.btn_stop.clicked.connect(lambda: self.player and self.player.stop())
        self.pos_lbl = QLabel("0:00 / 0:00")
        self.status = QLabel("Drop a song to start.")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(240)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(lambda: self.worker and self.worker.cancel())
        self.btn_render = QPushButton("💾 Render remix…")
        self.btn_render.setObjectName("primary")
        self.btn_render.clicked.connect(lambda: self.start(preview=False))
        for w in (self.btn_preview, self.btn_play, self.btn_stop, self.pos_lbl):
            bot.addWidget(w)
        bot.addStretch()
        bot.addWidget(self.status)
        bot.addWidget(self.progress)
        bot.addWidget(self.btn_cancel)
        bot.addWidget(self.btn_render)
        lay.addLayout(bot)

    # ---------------------------------------------------------- behaviour
    def m(self):
        return self.mode.currentData()

    def _mode_changed(self, *_):
        m = self.m()
        mash = m == "mashup"
        self.slot_a.title.setText("<b>Song A</b>" if mash else "<b>Song</b>")
        self.slot_a.info.setToolTip("On top: its vocals / music" if mash else "")
        self.slot_b.setVisible(mash)
        for w in (self.bkeep_lbl, self.bkeep_w, self.offset_lbl, self.offset, self.key_match, self.trim_a):
            w.setVisible(mash)
        self.engine.setEnabled(m != "layer")
        self.keep_lbl.setVisible(m != "layer")
        for cb in self.keep.values():
            cb.setVisible(m != "layer")
        self.keep_lbl.setText("From A" if mash else "Keep")
        ai = self.engine.currentData() == "demucs"
        for k, cb in self.keep.items():
            cb.setChecked(k == "vocals" if ai else k == "music")
        self.replace_low.setVisible(m == "layer")
        for g, cb in self.parts.items():
            cb.setChecked(g in DEFAULT_ADD[m])
        self.tempo.setEnabled(m != "layer")
        self.bpm.setEnabled(m != "layer" and self.tempo.currentData() == "custom")
        self._update_tempo_note()

    def _analyze(self, path, slot):
        if path in self.tracks:
            slot.set_track(self.tracks[path])
            self._update_tempo_note()
            return
        th = AnalyzeThread(path)
        th.done.connect(lambda p, t: self._analyzed(p, t, slot))
        th.failed.connect(lambda p, e: slot.set_error(f"Could not analyze: {e}"))
        th.finished.connect(lambda: self.threads.remove(th) if th in self.threads else None)
        self.threads.append(th)
        self.status.setText("Analyzing beat grid, sections, key and chords…")
        th.start()

    def _analyzed(self, path, t, slot):
        self.tracks[path] = t
        if slot.path == path:
            slot.set_track(t)
            if slot is (self.slot_b if self.m() == "mashup" else self.slot_a):
                self.prog.setPlaceholderText(f"detected: {(t.get('_chords') or {}).get('roman', '?')}  (type to change)")
            self.status.setText("Ready.")
        self._update_tempo_note()

    def handle_drop(self, paths):
        """Songs dropped on the window while this tab is showing."""
        paths = [p for p in paths if os.path.splitext(p)[1].lower() in AUDIO_EXT]
        if not paths:
            return
        if self.m() == "mashup":
            if len(paths) >= 2:
                self.slot_a.set_path(paths[0])
                self.slot_b.set_path(paths[1])
            elif not self.slot_a.path or self.slot_b.path:
                self.slot_a.set_path(paths[0])
            else:
                self.slot_b.set_path(paths[0])
        else:
            self.slot_a.set_path(paths[0])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.handle_drop([u.toLocalFile() for u in e.mimeData().urls()])

    def _tempo_value(self):
        v = self.tempo.currentData()
        return float(self.bpm.value()) if v == "custom" else v

    def _update_tempo_note(self, *_):
        self.bpm.setEnabled(self.m() != "layer" and self.tempo.currentData() == "custom")
        base = self.slot_b.track if self.m() == "mashup" else self.slot_a.track
        if not base or not self.sl_ok or self.style.currentData() is None:
            self.tempo_note.setText("")
            return
        try:
            if self.m() == "layer":
                out, mult = plan_tempo(base["bpm"], self.style.currentData(), "song")
            else:
                out, mult = plan_tempo(base["bpm"], self.style.currentData(), self._tempo_value(),
                                       max_stretch=0.25 if self.m() == "genre" else 0.15)
        except Exception:
            return
        txt = f"{base['bpm']:.1f} → {out:.1f} BPM"
        if mult != 1:
            txt += f", new parts in {'double' if mult == 2 else 'half'} time ({out * mult:.0f})"
        if abs(out / base["bpm"] - 1) > 0.12:
            txt += " · big tempo change: vocals may sound stretched"
        self.tempo_note.setText(txt)

    def settings(self):
        m = self.m()
        s = RemixSettings(
            mode=m, style=self.style.currentData() or "house", seed=self.seed.value(),
            add=[g for g, cb in self.parts.items() if cb.isChecked()] if self.sl_ok else [],
            keep=[k for k, cb in self.keep.items() if cb.isChecked()],
            stems_engine=self.engine.currentData() or "dsp", tempo=self._tempo_value(),
            gen_db=self.gen_db.value(), orig_db=self.orig_db.value(), replace_low=self.replace_low.isChecked(),
            progression=self.prog.text().strip(),
            a_keep=[k for k, cb in self.keep.items() if cb.isChecked()],
            b_keep=[k for k, cb in self.b_keep.items() if cb.isChecked()],
            offset_bars=self.offset.value(), key_match=self.key_match.isChecked(), trim_to_a=self.trim_a.isChecked(),
            export_stems=self.export_stems.isChecked())
        self.cfg.setValue("mode", m)
        self.cfg.setValue("style", s.style)
        self.cfg.setValue("seed", s.seed)
        return s

    def start(self, preview):
        if self.worker and self.worker.isRunning():
            return
        a = self.slot_a.path
        b = self.slot_b.path if self.m() == "mashup" else None
        if not a or (self.m() == "mashup" and not b):
            QMessageBox.information(self, "Remix", "Drop a song first." if self.m() != "mashup"
                                    else "A mashup needs song A (on top) and song B (underneath).")
            return
        s = self.settings()
        if s.progression:
            try:
                from .remix import parse_progression
                parse_progression(s.progression, "major")
            except ValueError as e:
                QMessageBox.warning(self, "Remix", str(e))
                return
        if s.mode != "mashup" and not s.add and s.mode == "layer":
            QMessageBox.information(self, "Remix", "Tick at least one new part to add.")
            return
        window = None
        if preview:
            from .cleanup import temp_dir
            out = os.path.join(temp_dir(), "remix_preview.wav")
            window = "drop"            # 8 bars before the first drop, 40 s (worked out after any tempo change)
            s.export_stems = False
        else:
            stem = os.path.splitext(os.path.basename(a))[0]
            if b:
                stem += " x " + os.path.splitext(os.path.basename(b))[0]
            name = f"{stem} ({s.style} remix).wav" if s.add else f"{stem} (mashup).wav"
            out, _ = QFileDialog.getSaveFileName(self, "Save remix", os.path.join(os.path.dirname(a), name),
                                                 "WAV (*.wav);;FLAC (*.flac);;MP3 (*.mp3)")
            if not out:
                return
        if self.player:
            self.player.stop()
        self.worker = RemixWorker(s, a, b, out, window, self.tracks)
        self.worker.progress.connect(lambda f, msg: (self.progress.setValue(int(f * 100)), self.status.setText(msg)))
        self.worker.done.connect(lambda r: self._done(r, preview))
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(lambda: self._busy(False))
        self._busy(True)
        self.worker.start()

    def _busy(self, b):
        self.btn_render.setEnabled(not b)
        self.btn_preview.setEnabled(not b)
        self.btn_cancel.setEnabled(b)

    def _failed(self, msg):
        self.status.setText("Cancelled." if msg == "Cancelled" else f"Failed: {msg}")
        if msg != "Cancelled":
            QMessageBox.warning(self, "Remix", f"The remix failed:\n{msg}")

    def _done(self, r, preview):
        self.last = r
        self.progress.setValue(100)
        self.status.setText("Preview ready." if preview else f"Saved {os.path.basename(r['path'])}")
        self.result_lbl.setText(f"{r['bpm']:.1f} BPM · {r['key']}" + (f" · chords {r['progression']}" if r['progression'] else "")
                                + " · " + " · ".join(r["notes"]))
        self.bar.set_result(r["sections"], r["duration"], r["path"])
        if self.player:
            try:
                self.player.load(r["path"])
                self.player.play(0.0)
            except Exception as e:
                self.status.setText(f"Saved, but can't play it here: {e}")

    def toggle_play(self):
        if not self.player or not self.player.data:
            return
        if self.player.playing:
            self.player.pause()
        else:
            self.player.play()

    def _seek(self, t):
        if self.player and self.player.data:
            self.player.seek(t)

    def _pos(self, t):
        self.bar.set_playhead(t)
        if self.player:
            self.pos_lbl.setText(f"{fmt(t)} / {fmt(self.player.duration)}")

    def _state(self, st):
        self.btn_play.setText("⏸ Pause" if st == "playing" else "▶ Play")
        if st.startswith("error"):
            self.status.setText(st[6:])

    def shutdown(self):
        if self.player:
            self.player.stop()
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(3000)
