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
    QSizePolicy, QToolButton, QListWidget, QListWidgetItem, QAbstractItemView, QTabWidget, QTableWidget,
    QHeaderView,
)

from . import studiolab, stems as stem_mod, chords
from .analysis import analyze_cached
from .dsp import SR
from .remix import RemixEngine, RemixSettings, Cancelled, MODE_LABELS, plan_tempo
from .mashmix import MashupMix, MashMixSettings
from . import remix_edits as ed

SWITCH_FIRST = ["switchup_808", "switchup_808_dj", "switchup_808_hard", "switchup_mallets", "switch_trap",
                "bass_warp_trap", "bass_warp_fast", "trap", "hard_trap", "cinematic_trap", "phonk", "house_phonk",
                "brazilian_phonk", "rally_phonk", "rage", "plugg", "uk_drill", "dark_drill", "jersey_club",
                "ethereal_wave", "latin_trap", "switchup_deathcore"]

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif", ".opus", ".wma"}
SECTION_COLORS = {"Intro": "#3b82f6", "Build": "#f59e0b", "Drop": "#ef4444", "Chorus": "#ef4444",
                  "Breakdown": "#10b981", "Verse": "#8b8f98", "Outro": "#6366f1"}
DEFAULT_ADD = {"layer": ["drums", "pad"], "genre": ["drums", "bass", "chords", "pad"], "mashup": [], "screw": []}


def fmt(sec):
    sec = max(0, int(sec))
    return f"{sec // 60}:{sec % 60:02d}"


# ------------------------------------------------------------------ workers
class AnalyzeThread(QThread):
    done = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, path, with_chords=True):
        super().__init__()
        self.path = path
        self.with_chords = with_chords

    def run(self):
        try:
            t = analyze_cached(self.path)
            if self.with_chords:
                t = dict(t, _chords=chords.detect(t))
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


class MashMixWorker(QThread):
    progress = Signal(float, str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, paths, settings, out, tracks):
        super().__init__()
        self.paths, self.s, self.out, self.tracks = paths, settings, out, tracks
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            mx = MashupMix(log=print, progress=lambda f, m: self.progress.emit(f, m), cancel=lambda: self._cancel)
            self.done.emit(mx.render(self.paths, self.s, self.out, self.tracks))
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
        for sec in self.sections:
            a, b, lab = sec[:3]
            x0, x1 = a / self.duration * W, b / self.duration * W
            if x1 < 0 or x0 > W:
                continue
            c = QColor(sec[3] if len(sec) > 3 else SECTION_COLORS.get(lab, "#555"))
            p.fillRect(int(x0), 2, max(1, int(x1 - x0) - 1), strip - 4, c)
            for px in range(max(0, int(x0)), min(W, int(x1))):
                col[px] = c
            if x1 - x0 > 40:
                p.setPen(QColor("#ffffff"))
                p.save()
                p.setClipRect(int(max(0, x0)), 0, int(x1 - max(0, x0)) - 2, strip)
                p.drawText(int(max(0, x0)) + 4, strip - 6, lab)
                p.restore()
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
        self.mode.addItem("Mashup mix (many songs, mashup transitions)", "mashmix")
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

        self.mm_box = self._mashmix_panel()
        lay.addWidget(self.mm_box)
        self.cs_box = self._screw_panel()
        lay.addWidget(self.cs_box)
        self.row_w = QTabWidget()
        sound = QWidget()
        row = QHBoxLayout(sound)
        row.setContentsMargins(0, 6, 0, 0)
        self.row_w.addTab(sound, "Sound")
        lay.addWidget(self.row_w)
        self.plan_edited = False
        self._plan_busy = False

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
            cb.toggled.connect(self._refresh_plan)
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
        self.kit = self._kit_combo("cfg_kit")
        gl.addWidget(QLabel("Drum kit"), 4, 0)
        gl.addWidget(self.kit, 4, 1, 1, 3)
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
        lw = QWidget()
        ll = QGridLayout(lw)
        ll.setContentsMargins(0, 0, 0, 0)
        self.part_db = {}
        for i, (g, lab) in enumerate(studiolab.GROUP_LABELS.items()):
            sp = QDoubleSpinBox()
            sp.setRange(-24, 12)
            sp.setSingleStep(1.0)
            sp.setDecimals(0)
            sp.setSuffix(" dB")
            sp.setToolTip(f"Level of the new {lab.lower()} (main genre and switch-up)")
            self.part_db[g] = sp
            ll.addWidget(QLabel(lab), i // 2, (i % 2) * 2)
            ll.addWidget(sp, i // 2, (i % 2) * 2 + 1)
        ml.addWidget(QLabel("<span style='color:#7b8494'>Each new part</span>"), 5, 0, 1, 3)
        ml.addWidget(lw, 6, 0, 1, 3)
        row.addWidget(mixb, 2)
        self.row_w.addTab(self._edits_tab(), "Switch-ups && edits")
        self.row_w.addTab(self._plan_tab(), "Section plan")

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

    def _kit_combo(self, key):
        cb = QComboBox()
        cb.addItem("Genre's own kit", "")
        if self.sl_ok:
            try:
                for kid, grp, lab in studiolab.kits():
                    cb.addItem(f"{grp}: {lab}", kid)
            except Exception as e:
                print("Could not list kits:", e)
        cb.setCurrentIndex(max(0, cb.findData(self.cfg.value(key, ""))))
        return cb

    def _edits_tab(self):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 6, 0, 0)
        sw = QGroupBox("Switch-up: a section flips to another genre")
        g = QGridLayout(sw)
        self.sw_style = QComboBox()
        self.sw_style.setEditable(True)
        self.sw_style.setInsertPolicy(QComboBox.NoInsert)
        if self.sl_ok:
            try:
                allst = studiolab.styles()
                by = {x[0]: x for x in allst}
                for sid in SWITCH_FIRST:
                    if sid in by:
                        _, name, _, (lo, hi) = by[sid]
                        self.sw_style.addItem(f"{name}  ·  {lo}-{hi} BPM", sid)
                self.sw_style.insertSeparator(self.sw_style.count())
                for sid, name, _, (lo, hi) in allst:
                    if sid not in SWITCH_FIRST:
                        self.sw_style.addItem(f"{name}  ·  {lo}-{hi} BPM", sid)
            except Exception as e:
                print("Could not list genres:", e)
        comp = self.sw_style.completer()
        comp.setFilterMode(Qt.MatchContains)
        comp.setCompletionMode(QCompleter.PopupCompletion)
        self.sw_style.setCurrentIndex(max(0, self.sw_style.findData(self.cfg.value("sw_style", "switchup_808"))))
        self.sw_where = QComboBox()
        for v, lab in ed.SWITCH_WHERE:
            self.sw_where.addItem(lab, v)
        self.sw_where.setCurrentIndex(max(0, self.sw_where.findData(self.cfg.value("sw_where", "2nd"))))
        self.sw_kit = self._kit_combo("cfg_sw_kit")
        self.sw_parts = {}
        pw = QWidget()
        pl = QGridLayout(pw)
        pl.setContentsMargins(0, 0, 0, 0)
        for k, (grp, lab) in enumerate(studiolab.GROUP_LABELS.items()):
            c = QCheckBox(lab)
            c.setChecked(grp in ("drums", "bass"))
            c.toggled.connect(self._refresh_plan)
            self.sw_parts[grp] = c
            pl.addWidget(c, k // 4, k % 4)
        for i, (lab, wd) in enumerate((("Genre", self.sw_style), ("Where", self.sw_where), ("Drum kit", self.sw_kit))):
            g.addWidget(QLabel(lab), i, 0)
            g.addWidget(wd, i, 1)
        g.addWidget(QLabel("Parts"), 3, 0, Qt.AlignTop)
        g.addWidget(pw, 3, 1)
        h.addWidget(sw, 3)
        eb = QGroupBox("Edits from the original song")
        e = QGridLayout(eb)
        def combo(choices, cfg_key, default, tip):
            c = QComboBox()
            for v, lab in choices:
                c.addItem(lab, v)
            c.setCurrentIndex(max(0, c.findData(self.cfg.value(cfg_key, default))))
            c.setToolTip(tip)
            c.currentIndexChanged.connect(self._refresh_plan)
            return c

        self.ed_into_drop = combo(ed.INTO_DROP, "ed_into_drop", "stutter",
                                  "The last beats before each drop: the drop's first beat repeated faster and faster, "
                                  "the hook's first word rolled (vocal stutter), a stutter that climbs in pitch, or a gap")
        self.ed_into_switch = combo(ed.INTO_SWITCH, "ed_into_switch", "tapestop", "How the song goes into a switch-up")
        self.ed_into_return = combo(ed.INTO_RETURN, "ed_into_return", "rewind",
                                    "How the song comes back from a switch-up to the main beat")
        self.ed_chops = combo(ed.CHOP_CHOICES[1:] + ed.CHOP_CHOICES[:1], "ed_chops", "call",
                              "The hook re-cut over switch-ups: chops (8ths, 16th rolls, octave-up), or call & response "
                              "(2 bars of the real hook, then 2 bars of chops answering it)")
        self.ed_tags = combo(ed.TAGS, "ed_tags", "off", "The hook's strongest word on the 1 of every 4 bars, with an echo")
        self.ed_callback = QCheckBox("Callbacks: the hook comes back (switch-ups, screwed on later ones, "
                                     "a reverse swell on the way back, an echo in the breakdown, washed out in the outro)")
        self.ed_callback.setChecked(self.cfg.value("ed_callback", "true") in ("true", True))
        self.ed_callback.toggled.connect(self._refresh_plan)
        self.ed_bars = QComboBox()
        for v, lab in ed.EDIT_DENSITY:
            self.ed_bars.addItem(lab, v)
        self.ed_bars.setCurrentIndex(1)
        self.hook_bar = QSpinBox()
        self.hook_bar.setRange(-1, 999)
        self.hook_bar.setValue(-1)
        self.hook_bar.setSpecialValueText("Auto (most repeated phrase)")
        self.hook_bar.setPrefix("bar ")
        self.hook_bar.setToolTip("Where the 2-bar hook for chops, callbacks, tags and vocal stutters is taken from "
                                 "(song bars, see Section plan). Auto finds the phrase that comes back most often.")
        for i, (lab, wd) in enumerate((("Into drops", self.ed_into_drop), ("Into switch-ups", self.ed_into_switch),
                                       ("Back from switch-ups", self.ed_into_return),
                                       ("Hook chops on switch-ups", self.ed_chops), ("Vocal tags", self.ed_tags))):
            e.addWidget(QLabel(lab), i, 0)
            e.addWidget(wd, i, 1)
        e.addWidget(self.ed_callback, 5, 0, 1, 2)
        e.addWidget(QLabel("Bar-end edits in drops (stutters, reverses, gates)"), 6, 0)
        e.addWidget(self.ed_bars, 6, 1)
        e.addWidget(QLabel("Hook from"), 7, 0)
        e.addWidget(self.hook_bar, 7, 1)
        h.addWidget(eb, 3)
        for wd in (self.sw_style, self.sw_where):
            wd.currentIndexChanged.connect(self._refresh_plan)
        return w

    PLAN_COLS = ["Section", "Beat", "Original", "Into", "Hook chops", "Callback", "Vocal tags"]

    def _plan_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 6, 0, 0)
        top = QHBoxLayout()
        self.plan_lbl = QLabel("Drop a song to see its sections.")
        self.plan_lbl.setStyleSheet("color:#9aa4b2")
        b = QPushButton("↺ Auto plan")
        b.setToolTip("Rebuild the plan from the Switch-ups & edits settings (drops your changes here)")
        b.clicked.connect(lambda: (setattr(self, "plan_edited", False), self._refresh_plan()))
        top.addWidget(self.plan_lbl, 1)
        top.addWidget(b)
        v.addLayout(top)
        self.plan_tbl = QTableWidget(0, len(self.PLAN_COLS))
        self.plan_tbl.setHorizontalHeaderLabels(self.PLAN_COLS)
        self.plan_tbl.verticalHeader().setVisible(False)
        self.plan_tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(self.PLAN_COLS)):
            self.plan_tbl.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.plan_tbl.setMinimumHeight(260)
        v.addWidget(self.plan_tbl)
        self.plan_rows = []
        return w

    def _plan_track(self):
        if self.m() not in ("layer", "genre"):
            return None
        return self.slot_a.track

    def _refresh_plan(self, *_):
        if not hasattr(self, "plan_tbl"):
            return
        t = self._plan_track()
        if t is None:
            self.plan_tbl.setRowCount(0)
            self.plan_rows = []
            self.plan_lbl.setText("Drop a song (Layer or Genre remix mode) to see its sections."
                                  if self.m() not in ("layer", "genre") else "Drop a song to see its sections.")
            return
        if self.plan_edited and self.plan_rows:
            return
        rows = ed.auto_plan(t, self.settings(save=False, with_plan=False))
        self._fill_plan(rows)
        self.plan_lbl.setText("Automatic plan from your settings - change any cell to make it yours.")

    def _fill_plan(self, rows):
        self._plan_busy = True
        self.plan_rows = [ed.norm_row(r) for r in rows]
        rows = self.plan_rows
        tb = self.plan_tbl
        tb.setRowCount(len(rows))
        from PySide6.QtWidgets import QTableWidgetItem
        for i, r in enumerate(rows):
            it = QTableWidgetItem(("🔀 " if r["beat"] == "switch" else "") + ed.plan_text(r))
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            tb.setItem(i, 0, it)
            for col, key, choices in ((1, "beat", ed.BEAT_CHOICES), (2, "orig", ed.ORIG_CHOICES),
                                      (3, "into", ed.INTO_CHOICES), (4, "chops", ed.CHOP_CHOICES),
                                      (5, "callback", ed.CALLBACK_CHOICES)):
                cb = QComboBox()
                for val, lab in choices:
                    cb.addItem(lab, val)
                cb.setCurrentIndex(max(0, cb.findData(r[key])))
                cb.currentIndexChanged.connect(lambda _x, i=i, key=key, cb=cb: self._plan_set(i, key, cb.currentData()))
                tb.setCellWidget(i, col, cb)
            for col, key in ((6, "tags"),):
                holder = QWidget()
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(0, 0, 0, 0)
                hl.setAlignment(Qt.AlignCenter)
                c = QCheckBox()
                c.setChecked(bool(r[key]))
                c.toggled.connect(lambda v, i=i, key=key: self._plan_set(i, key, bool(v)))
                hl.addWidget(c)
                tb.setCellWidget(i, col, holder)
        self._plan_busy = False

    def _plan_set(self, i, key, val):
        if self._plan_busy or i >= len(self.plan_rows):
            return
        self.plan_rows[i][key] = val
        if key == "beat":
            it = self.plan_tbl.item(i, 0)
            if it:
                it.setText(("🔀 " if val == "switch" else "") + ed.plan_text(self.plan_rows[i]))
        self.plan_edited = True
        self.plan_lbl.setText("✎ Your plan (↺ Auto plan to start over).")

    CS_KNOBS = [("chop", "Chopping", "How often it backs it up on the beat (more in hooks / drops, none in the intro)"),
                ("lowpass", "Low-pass", "How dark it gets (it closes further in breakdowns)"),
                ("vinyl", "Vinyl", "Crackle, hiss, wow & flutter"),
                ("reverb", "Reverb", "Space"),
                ("saturation", "Tape", "Tape saturation: warmth and grit"),
                ("sub", "Sub", "Low-end weight"),
                ("echo", "Echo throws", "Echoes at the ends of phrases going into breakdowns / builds"),
                ("width", "Width", "Stereo width (100 = as it is)")]

    def _screw_panel(self):
        from . import screw
        box = QGroupBox("Chopped && Screwed: a slowed-down 808 switch-up of the song, chopped in whole bars")
        g = QGridLayout(box)
        self.cs_preset = QComboBox()
        for k, p in screw.PRESETS.items():
            self.cs_preset.addItem(p["label"], k)
        self.cs_slow = QComboBox()
        for k, lab in screw.SLOW_MODES:
            self.cs_slow.addItem(lab, k)
        self.cs_rate = QSpinBox()
        self.cs_rate.setRange(50, 100)
        self.cs_rate.setSuffix(" % speed")
        self.cs_semis = QDoubleSpinBox()
        self.cs_semis.setRange(-12, 12)
        self.cs_semis.setSingleStep(0.5)
        self.cs_semis.setSuffix(" st extra pitch")
        self.cs_pitch_lbl = QLabel("")
        self.cs_pitch_lbl.setStyleSheet("color:#7b8494")
        self.cs_beat = QComboBox()
        self.cs_beat.addItem("No new beat (just the slowed song)", "")
        if self.sl_ok:
            try:
                by = {x[0]: x for x in studiolab.styles()}
                for sid in ["switchup_808", "switchup_808_hard", "switchup_808_dj", "screwed_slab", "memphis_phonk",
                            "ethereal_wave", "phonk", "trap", "dark_drill", "plugg"]:
                    if sid in by:
                        self.cs_beat.addItem(by[sid][1], sid)
            except Exception as e:
                print("Could not list genres:", e)
        self.cs_beat.setToolTip("The 808 beat that takes over the song's drums & bass after the intro "
                                "(written in the slowed song's key and chords)")
        self.cs_beat.insertItem(1, "808 on 1 and 3 under the song (keeps its drums)", "kick808")
        self.cs_rolls = QCheckBox("Rolled bars (the phrase's last beat in quarters, 8ths, 16ths)")
        self.cs_follow = QCheckBox("808 plays the song's own bassline")
        self.cs_follow.setChecked(True)
        self.cs_engine = QComboBox()
        self.cs_engine.addItem("Built-in stems (fast)", "dsp")
        if stem_mod.demucs_available():
            self.cs_engine.addItem("AI stems - Demucs (cleaner)", "demucs")
            self.cs_engine.setCurrentIndex(1)
        self.cs_engine.setToolTip("How the song's own drums & bass are taken out under the 808. Demucs is much "
                                  "cleaner (install it from the AI button at the top of the window).")
        self.cs_mute_song = QCheckBox("Mute song")
        self.cs_mute_beat = QCheckBox("Mute 808")
        for c in (self.cs_mute_song, self.cs_mute_beat):
            c.setToolTip("Listening aid: hear one part alone in the preview")
        self.cs_glide = QCheckBox("Intro slows down from full speed (no new beat only)")
        self.cs_brake = QCheckBox("Brake at the end")
        g.addWidget(QLabel("Preset"), 0, 0)
        g.addWidget(self.cs_preset, 0, 1)
        g.addWidget(QLabel("Slowdown"), 0, 2)
        g.addWidget(self.cs_slow, 0, 3)
        g.addWidget(self.cs_rate, 1, 1)
        g.addWidget(self.cs_semis, 1, 3)
        g.addWidget(self.cs_pitch_lbl, 1, 4, 1, 2)
        g.addWidget(QLabel("808 beat"), 2, 0)
        g.addWidget(self.cs_beat, 2, 1)
        g.addWidget(self.cs_rolls, 2, 2, 1, 2)
        g.addWidget(self.cs_follow, 2, 4, 1, 2)
        g.addWidget(QLabel("Stems"), 5, 0)
        g.addWidget(self.cs_engine, 5, 1)
        g.addWidget(self.cs_glide, 5, 2, 1, 2)
        g.addWidget(self.cs_brake, 5, 4)
        g.addWidget(self.cs_mute_song, 5, 5)
        g.addWidget(self.cs_mute_beat, 5, 6)
        self.cs_knobs = {}
        for i, (k, lab, tip) in enumerate(self.CS_KNOBS):
            sp = QSpinBox()
            sp.setRange(0, 200 if k == "width" else 100)
            sp.setSuffix(" %")
            sp.setToolTip(tip)
            l_ = QLabel(lab)
            l_.setToolTip(tip)
            r, c = 3 + i // 4, (i % 4) * 2
            g.addWidget(l_, r, c)
            g.addWidget(sp, r, c + 1)
            self.cs_knobs[k] = sp
        self._cs_loading = False

        def load(*_):
            p = screw.PRESETS[self.cs_preset.currentData()]
            self._cs_loading = True
            self.cs_slow.setCurrentIndex(max(0, self.cs_slow.findData(p["slow"])))
            self.cs_rate.setValue(int(round(p["rate"] * 100)))
            self.cs_semis.setValue(p["semis"])
            self.cs_glide.setChecked(p["glide"])
            self.cs_rolls.setChecked(p.get("rolls", False))
            self.cs_beat.setCurrentIndex(max(0, self.cs_beat.findData(p.get("beat", ""))))
            self.cs_brake.setChecked(p["brake"])
            for k, sp in self.cs_knobs.items():
                sp.setValue(int(round(p[k] * 100)))
            self._cs_loading = False
            pitch()

        def pitch(*_):
            import math
            m = self.cs_slow.currentData()
            self.cs_semis.setEnabled(m != "classic")
            st = (round(12 * math.log2(self.cs_rate.value() / 100)) if m != "modern" else 0) + \
                (self.cs_semis.value() if m != "classic" else 0)
            self.cs_pitch_lbl.setText(f"= {round(st):+d} semitones (kept in tune)")

        self.cs_preset.currentIndexChanged.connect(load)
        for w in (self.cs_slow, ):
            w.currentIndexChanged.connect(pitch)
        self.cs_rate.valueChanged.connect(pitch)
        self.cs_semis.valueChanged.connect(pitch)
        self.cs_preset.setCurrentIndex(max(0, self.cs_preset.findData(self.cfg.value("cs_preset", "classic"))))
        load()
        return box

    def _screw_settings(self):
        d = {"slow": self.cs_slow.currentData(), "rate": self.cs_rate.value() / 100, "semis": self.cs_semis.value(),
             "glide": self.cs_glide.isChecked(), "brake": self.cs_brake.isChecked(),
             "beat": self.cs_beat.currentData() or "", "rolls": self.cs_rolls.isChecked(),
             "follow_bass": self.cs_follow.isChecked(), "mute_song": self.cs_mute_song.isChecked(),
             "mute_beat": self.cs_mute_beat.isChecked()}
        d.update({k: sp.value() / 100 for k, sp in self.cs_knobs.items()})
        return d

    def _mashmix_panel(self):
        box = QGroupBox("Mashup mix: each song plays its drop, then the next song's vocals / music come in over its "
                        "drums && bass, and the next drop takes over")
        g = QGridLayout(box)
        self.mm_list = QListWidget()
        self.mm_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.mm_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.mm_list.setMinimumHeight(170)
        g.addWidget(self.mm_list, 0, 0, 6, 1)
        bl = QVBoxLayout()
        for text, fn in (("Add songs…", self._mm_add), ("▲ Up", lambda: self._mm_move(-1)),
                         ("▼ Down", lambda: self._mm_move(1)), ("Remove", self._mm_remove),
                         ("Clear", lambda: self.mm_list.clear())):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bl.addWidget(b)
        bl.addStretch()
        g.addLayout(bl, 0, 1, 6, 1)
        f = QGridLayout()
        self.mm_order = QComboBox()
        self.mm_order.addItem("Auto (key, tempo, energy)", "auto")
        self.mm_order.addItem("Keep my order", "keep")
        self.mm_drop = QComboBox()
        for b in (16, 32, 64):
            self.mm_drop.addItem(f"{b} bars", b)
        self.mm_drop.setCurrentIndex(1)
        self.mm_mash = QComboBox()
        for b in (8, 16, 32):
            self.mm_mash.addItem(f"{b} bars", b)
        self.mm_mash.setCurrentIndex(1)
        self.mm_glide = QSpinBox()
        self.mm_glide.setRange(1, 32)
        self.mm_glide.setValue(8)
        self.mm_glide.setSuffix(" bars")
        self.mm_engine = QComboBox()
        self.mm_engine.addItem("Built-in stems (fast)", "dsp")
        if stem_mod.demucs_available():
            self.mm_engine.addItem("AI stems - Demucs (clean vocals)", "demucs")
            self.mm_engine.setCurrentIndex(1)
        self.mm_key = QCheckBox("Match keys")
        self.mm_key.setChecked(True)
        self.mm_riser = QCheckBox("Riser into each drop")
        self.mm_riser.setChecked(True)
        rows = (("Order", self.mm_order), ("Each song's drop", self.mm_drop), ("Mashup length", self.mm_mash),
                ("Back to own tempo / key over", self.mm_glide), ("Stems", self.mm_engine))
        for i, (lab, w) in enumerate(rows):
            f.addWidget(QLabel(lab), i, 0)
            f.addWidget(w, i, 1)
        f.addWidget(self.mm_key, len(rows), 0)
        f.addWidget(self.mm_riser, len(rows), 1)
        g.addLayout(f, 0, 2, 6, 1)
        g.setColumnStretch(0, 3)
        self.mm_queue = []
        self.mm_busy = None
        return box

    def _mm_paths(self):
        return [self.mm_list.item(i).data(Qt.UserRole) for i in range(self.mm_list.count())]

    def _mm_add(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Add songs", "",
                                             "Audio (" + " ".join("*" + x for x in sorted(AUDIO_EXT)) + ")")
        self._mm_add_paths(ps)

    def _mm_add_paths(self, paths):
        have = set(self._mm_paths())
        for p in paths:
            if os.path.splitext(p)[1].lower() not in AUDIO_EXT or p in have:
                continue
            it = QListWidgetItem(os.path.basename(p) + "   · analyzing…")
            it.setData(Qt.UserRole, p)
            self.mm_list.addItem(it)
            have.add(p)
            if p in self.tracks:
                self._mm_label(p)
            else:
                self.mm_queue.append(p)
        self._mm_next()

    def _mm_next(self):
        if self.mm_busy or not self.mm_queue:
            return
        p = self.mm_queue.pop(0)
        th = AnalyzeThread(p, with_chords=False)
        self.mm_busy = th
        th.done.connect(lambda path, t: (self.tracks.__setitem__(path, t), self._mm_label(path)))
        th.failed.connect(lambda path, e: self._mm_label(path, f"can't analyze: {e}"))
        th.finished.connect(self._mm_finished)
        self.status.setText(f"Analyzing {os.path.basename(p)}…")
        th.start()

    def _mm_finished(self):
        self.mm_busy = None
        if not self.mm_queue:
            self.status.setText("Ready.")
        self._mm_next()

    def _mm_label(self, path, err=None):
        for i in range(self.mm_list.count()):
            it = self.mm_list.item(i)
            if it.data(Qt.UserRole) == path:
                t = self.tracks.get(path)
                if err or not t:
                    it.setText(f"{os.path.basename(path)}   · {err or '?'}")
                else:
                    it.setText(f"{t['title']}   · {t['bpm']:.0f} BPM · {t['key']} ({t['camelot']}) · {fmt(t['duration'])}")

    def _mm_move(self, d):
        r = self.mm_list.currentRow()
        if r < 0 or not (0 <= r + d < self.mm_list.count()):
            return
        it = self.mm_list.takeItem(r)
        self.mm_list.insertItem(r + d, it)
        self.mm_list.setCurrentRow(r + d)
        self.mm_order.setCurrentIndex(1)

    def _mm_remove(self):
        for it in self.mm_list.selectedItems():
            self.mm_list.takeItem(self.mm_list.row(it))

    def mm_settings(self):
        return MashMixSettings(order=self.mm_order.currentData(), drop_bars=self.mm_drop.currentData(),
                               mash_bars=self.mm_mash.currentData(), glide_bars=self.mm_glide.value(),
                               stems_engine=self.mm_engine.currentData(), key_match=self.mm_key.isChecked(),
                               risers=self.mm_riser.isChecked())

    # ---------------------------------------------------------- behaviour
    def m(self):
        return self.mode.currentData()

    def _mode_changed(self, *_):
        m = self.m()
        mm = m == "mashmix"
        cs = m == "screw"
        self.mm_box.setVisible(mm)
        self.cs_box.setVisible(cs)
        self.row_w.setVisible(not mm and not cs)
        self.slot_a.setVisible(not mm)
        self.btn_preview.setText("⚡ Preview the first mashup" if mm else "⚡ Preview (40 s at the drop)")
        self.btn_render.setText("💾 Render mix…" if mm else "💾 Render remix…")
        if mm:
            self.slot_b.setVisible(False)
            return
        if cs:
            self.slot_b.setVisible(False)
            self.slot_a.title.setText("<b>Song</b>")
            return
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
        for i in (1, 2):
            self.row_w.setTabEnabled(i, m in ("layer", "genre"))
        if m not in ("layer", "genre") and self.row_w.currentIndex() > 0:
            self.row_w.setCurrentIndex(0)
        self.plan_edited = False
        self._refresh_plan()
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
            if slot is self.slot_a:
                self.plan_edited = False
                self._refresh_plan()
        self._update_tempo_note()

    def handle_drop(self, paths):
        """Songs dropped on the window while this tab is showing."""
        if self.m() == "mashmix":
            files = []
            for p in paths:
                if os.path.isdir(p):
                    for root, _d, fs in os.walk(p):
                        files += [os.path.join(root, f) for f in sorted(fs)]
                else:
                    files.append(p)
            self._mm_add_paths(files)
            return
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

    def settings(self, save=True, with_plan=True):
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
            export_stems=self.export_stems.isChecked(),
            kit=self.kit.currentData() or "",
            levels={g: sp.value() for g, sp in self.part_db.items() if sp.value()},
            switch_style=self.sw_style.currentData() or "", switch_where=self.sw_where.currentData() or "off",
            switch_add=[g for g, c in self.sw_parts.items() if c.isChecked()],
            switch_kit=self.sw_kit.currentData() or "",
            into_drop=self.ed_into_drop.currentData() or "none", into_switch=self.ed_into_switch.currentData() or "none",
            into_return=self.ed_into_return.currentData() or "none", chops=self.ed_chops.currentData() or "off",
            tags=self.ed_tags.currentData() or "off", callbacks=self.ed_callback.isChecked(),
            bar_edits=self.ed_bars.currentData() or "off", hook_bar=self.hook_bar.value())
        if m == "screw":
            s.screw = self._screw_settings()
            s.stems_engine = self.cs_engine.currentData() or "dsp"
            if save:
                self.cfg.setValue("cs_preset", self.cs_preset.currentData())
        if with_plan and self.plan_edited and self.plan_rows and m in ("layer", "genre"):
            s.plan = [dict(r) for r in self.plan_rows]
        if save:
            for k, v in (("mode", m), ("style", s.style), ("seed", s.seed), ("cfg_kit", s.kit),
                         ("cfg_sw_kit", s.switch_kit), ("sw_style", s.switch_style), ("sw_where", s.switch_where),
                         ("ed_into_drop", s.into_drop), ("ed_into_switch", s.into_switch),
                         ("ed_into_return", s.into_return), ("ed_chops", s.chops), ("ed_tags", s.tags),
                         ("ed_callback", "true" if s.callbacks else "false")):
                self.cfg.setValue(k, v)
        return s

    def start(self, preview):
        if self.worker and self.worker.isRunning():
            return
        if self.m() == "mashmix":
            return self._start_mashmix(preview)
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
        if not s.add and s.mode == "layer":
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
            if s.mode == "screw":
                name = f"{stem} (chopped and screwed).wav"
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

    def _start_mashmix(self, preview):
        paths = self._mm_paths()
        if len(paths) < 2:
            QMessageBox.information(self, "Mashup mix", "Add at least two songs.")
            return
        if self.mm_queue or self.mm_busy:
            QMessageBox.information(self, "Mashup mix", "Still analyzing songs, one moment.")
            return
        s = self.mm_settings()
        if preview:
            from .cleanup import temp_dir
            out = os.path.join(temp_dir(), "mashmix_preview.wav")
            if s.order == "auto":
                from .planner import Settings as PS, order_tracks
                T = [self.tracks.get(p) or analyze_cached(p) for p in paths]
                paths = [paths[i] for i in order_tracks(T, PS(order_mode="auto"))]
                s.order = "keep"
            paths = paths[:2]
            s.drop_bars, s.intro_bars, s.outro_bars = 16, 4, 8
        else:
            d = os.path.dirname(paths[0])
            out, _ = QFileDialog.getSaveFileName(self, "Save mashup mix", os.path.join(d, "Mashup mix.mp3"),
                                                 "MP3 (*.mp3);;WAV (*.wav);;FLAC (*.flac)")
            if not out:
                return
        if self.player:
            self.player.stop()
        self.worker = MashMixWorker(paths, s, out, self.tracks)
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
        self.status.setText("Preview ready." if preview else f"Saved {os.path.basename(r['path'])}"
                            + (" (+ tracklist)" if "order" in r and not preview else ""))
        if "bpm" in r:
            self.result_lbl.setText(f"{r['bpm']:.1f} BPM · {r['key']}" + (f" · chords {r['progression']}" if r['progression'] else "")
                                    + " · " + " · ".join(r["notes"]))
        else:
            self.result_lbl.setText(f"{len(r['order'])} songs · {fmt(r['duration'])}<br>" + "<br>".join(r["notes"]))
        self.result_lbl.setMinimumHeight(self.result_lbl.heightForWidth(max(200, self.result_lbl.width())))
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
