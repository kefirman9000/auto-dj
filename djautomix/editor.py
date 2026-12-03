"""Track editor: fix BPM / downbeat / sections and approve or pick the drop."""
import os
import tempfile

import numpy as np
import librosa
import soundfile as sf

from PySide6.QtCore import Qt, QPointF, QRectF, Signal, QTimer, QUrl
from PySide6.QtGui import QColor, QPainter, QPen, QFont, QAction
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QDoubleSpinBox, QCheckBox,
    QScrollArea, QWidget, QMenu, QMessageBox, QFrame, QSizePolicy,
)

from . import analysis as an
from . import editlog

SECTION_COLORS = {
    "Intro": "#3b82f6", "Build": "#f59e0b", "Drop": "#ef4444", "Chorus": "#ef4444",
    "Breakdown": "#10b981", "Verse": "#8b8f98", "Outro": "#6366f1",
}
WAVE_SR = 11025
STRIP_H = 30


def fmt(t):
    t = max(0, t)
    return f"{int(t // 60)}:{int(t % 60):02d}.{int((t % 1) * 10)}"


class WaveCanvas(QWidget):
    seek = Signal(float)
    pick = Signal(float)                     # click while in "pick drop" mode
    hover = Signal(float)
    boundary_moved = Signal(int, int)        # section index, new start bar
    context = Signal(float, QPointF)         # time, global pos

    def __init__(self, peaks, duration):
        super().__init__()
        self.peaks = peaks          # (n, 2) min/max per column at base resolution
        self.duration = duration
        self.pps = 12.0             # pixels per second
        self.res = None
        self.playhead = 0.0
        self.candidates = []
        self.drag = None
        self.pick_mode = False
        self.ghost = None                    # (time, label) preview of where a pick will snap
        self.setMouseTracking(True)
        self.setMinimumHeight(260)
        self._resize()

    def _resize(self):
        w = int(self.duration * self.pps) + 20
        self.setMinimumWidth(w)
        self.resize(w, max(self.height(), 260))

    def set_result(self, res):
        self.res = res
        self.update()

    def x(self, t):
        return 10 + t * self.pps

    def t(self, x):
        return max(0.0, min(self.duration, (x - 10) / self.pps))

    def bar_at(self, t):
        bt = self.res["bar_times"]
        return int(np.clip(round((t - bt[0]) / (4 * self.res["period"])), 0, self.res["nbars"] - 1))

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            f = 1.25 if e.angleDelta().y() > 0 else 0.8
            self.pps = float(np.clip(self.pps * f, 2, 400))
            self._resize()
            self.update()
        else:
            super().wheelEvent(e)

    def _boundary_near(self, x):
        if not self.res:
            return None
        for i, s in enumerate(self.res["sections"]):
            if i == 0:
                continue
            if abs(self.x(s["start"]) - x) <= 6:
                return i
        return None

    def mousePressEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if e.button() == Qt.RightButton:
            self.context.emit(self.t(x), e.globalPosition())
            return
        if self.pick_mode:
            self.pick.emit(self.t(x))
            return
        if y <= STRIP_H:
            b = self._boundary_near(x)
            if b is not None:
                self.drag = b
                return
        self.seek.emit(self.t(x))

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self.drag is not None:
            self.drag_x = x
            self.update()
            return
        if self.pick_mode:
            self.setCursor(Qt.CrossCursor)
            self.hover.emit(self.t(x))
            return
        self.setCursor(Qt.SizeHorCursor if y <= STRIP_H and self._boundary_near(x) is not None else Qt.ArrowCursor)

    def leaveEvent(self, e):
        if self.ghost is not None:
            self.ghost = None
            self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is not None:
            self.boundary_moved.emit(self.drag, self.bar_at(self.t(e.position().x())))
            self.drag = None
            self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101216"))
        if not self.res:
            return
        r = self.res
        h = self.height()
        vis = ev.rect()
        wave_top, wave_h = STRIP_H + 18, h - STRIP_H - 30
        mid = wave_top + wave_h / 2
        # sections strip + tinted background
        for s in r["sections"]:
            x0, x1 = self.x(s["start"]), self.x(s["end"])
            c = QColor(SECTION_COLORS.get(s["label"], "#888"))
            c.setAlpha(200)
            p.fillRect(QRectF(x0, 0, x1 - x0, STRIP_H), c)
            c.setAlpha(28)
            p.fillRect(QRectF(x0, STRIP_H, x1 - x0, h - STRIP_H), c)
            p.setPen(QColor("white"))
            p.drawText(QRectF(x0 + 4, 0, max(10, x1 - x0 - 6), STRIP_H), Qt.AlignVCenter | Qt.AlignLeft,
                       f"{s['label']}  ·  bar {s['start_bar'] + 1}")
            p.setPen(QPen(QColor("white"), 2))
            p.drawLine(QPointF(x0, 0), QPointF(x0, STRIP_H))
        # beat / bar grid
        bt = r["bar_times"]
        period = r["period"]
        f = QFont()
        f.setPointSize(7)
        p.setFont(f)
        for k, t0 in enumerate(bt):
            x = self.x(t0)
            if x < vis.left() - 50 or x > vis.right() + 50:
                continue
            strong = k % 4 == 0
            p.setPen(QPen(QColor(255, 255, 255, 110 if strong else 55), 1))
            p.drawLine(QPointF(x, STRIP_H), QPointF(x, h - 12))
            if strong or self.pps > 25:
                p.setPen(QColor("#9aa4b2"))
                p.drawText(QPointF(x + 2, STRIP_H + 13), str(k + 1))
            if self.pps > 18:
                p.setPen(QPen(QColor(255, 255, 255, 25), 1))
                for b in range(1, 4):
                    xb = self.x(t0 + b * period)
                    p.drawLine(QPointF(xb, wave_top), QPointF(xb, wave_top + wave_h))
        # waveform
        n = len(self.peaks)
        cols_per_sec = n / self.duration
        p.setPen(QPen(QColor("#93c5fd"), 1))
        x_start, x_end = max(10, vis.left()), min(self.x(self.duration), vis.right())
        xi = x_start
        while xi < x_end:
            t0, t1 = self.t(xi), self.t(xi + 1)
            a, b = int(t0 * cols_per_sec), max(int(t0 * cols_per_sec) + 1, int(t1 * cols_per_sec))
            seg = self.peaks[a:b]
            if len(seg):
                lo, hi = seg[:, 0].min(), seg[:, 1].max()
                p.drawLine(QPointF(xi, mid - hi * wave_h / 2), QPointF(xi, mid - lo * wave_h / 2))
            xi += 1
        # energy curve
        E = r["bar_energy"]
        p.setPen(QPen(QColor("#fde68a"), 1.5))
        prev = None
        for k, e in enumerate(E):
            if k + 1 >= len(bt):
                break
            pt = QPointF(self.x((bt[k] + bt[k + 1]) / 2), wave_top + wave_h - e * wave_h)
            if prev:
                p.drawLine(prev, pt)
            prev = pt
        # drop candidates
        for c in self.candidates:
            x = self.x(c["time"])
            p.setPen(QPen(QColor("#f472b6"), 1, Qt.DashLine))
            p.drawLine(QPointF(x, STRIP_H), QPointF(x, h))
            p.drawText(QPointF(x + 3, h - 4), f"? bar {c['bar'] + 1}")
        fd = r.get("first_drop_bar")
        if fd is not None and fd < len(bt):
            x = self.x(bt[fd])
            p.setPen(QPen(QColor("#ef4444"), 2))
            p.drawLine(QPointF(x, STRIP_H), QPointF(x, h))
            p.drawText(QPointF(x + 3, h - 16), "DROP" + (" ✓" if r.get("drop_approved") else ""))
        if self.ghost is not None:
            gt, glabel = self.ghost
            gx = self.x(gt)
            p.setPen(QPen(QColor("#22c55e"), 2, Qt.DashLine))
            p.drawLine(QPointF(gx, 0), QPointF(gx, h))
            p.fillRect(QRectF(gx + 4, STRIP_H + 20, 9 + 7 * len(glabel), 18), QColor(20, 83, 45, 220))
            p.setPen(QColor("#bbf7d0"))
            p.drawText(QPointF(gx + 8, STRIP_H + 33), glabel)
        if self.drag is not None and hasattr(self, "drag_x"):
            p.setPen(QPen(QColor("white"), 2, Qt.DashLine))
            p.drawLine(QPointF(self.drag_x, 0), QPointF(self.drag_x, h))
        x = self.x(self.playhead)
        p.setPen(QPen(QColor("#f43f5e"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, h))


class TrackEditor(QDialog):
    saved = Signal(str, dict)   # path, new analysis

    def __init__(self, path, parent=None, review=None):
        super().__init__(parent)
        self.path = path
        self.raw = an.analyze_cached(path, with_edits=False)
        cur = an.analyze_cached(path)
        self.state = {
            "bpm": cur["bpm"],
            "downbeat": cur["bar_times"][0],
            "sections": [[s["start_bar"], s["label"]] for s in cur["sections"]],
            "approved": bool(cur.get("drop_approved")),
        }
        self.dirty = False
        self._review = review
        title = f"Edit sections - {cur['title']}"
        if review:
            title = f"Review drop ({review[0]}/{review[1]}) - {cur['title']}"
        self.setWindowTitle(title)
        self.resize(1300, 560)
        self._load_wave()
        self._build_ui(review)
        self._init_player()
        self._recompute()
        if review and self.res.get("first_drop_bar") is not None:
            QTimer.singleShot(200, lambda: self._center(self.res["bar_times"][self.res["first_drop_bar"]]))

    # ------------------------------------------------------------ data
    def _load_wave(self):
        y, _ = librosa.load(self.path, sr=WAVE_SR, mono=True)
        self.wave_y = y
        self._levels = None
        self.duration = len(y) / WAVE_SR
        hop = 64
        n = len(y) // hop
        blocks = y[: n * hop].reshape(n, hop)
        pk = np.stack([blocks.min(axis=1), blocks.max(axis=1)], axis=1)
        self.peaks = pk / (np.abs(pk).max() + 1e-9)

    def _edits(self):
        e = {"sections": self.state["sections"], "approved": self.state["approved"]}
        if abs(self.state["bpm"] - self.raw["bpm"]) > 1e-6:
            e["bpm"] = self.state["bpm"]
        if abs(self.state["downbeat"] - self.raw["bar_times"][0]) > 1e-4 or "bpm" in e:
            e["downbeat"] = self.state["downbeat"]
        return e

    def _recompute(self):
        self.res = an.apply_edits(self.raw, self._edits())
        # keep state's section bars consistent with what was rebuilt
        self.state["sections"] = [[s["start_bar"], s["label"]] for s in self.res["sections"]]
        self.canvas.candidates = [] if self.res.get("drop_approved") else self.res["drop_candidates"]
        self.canvas.set_result(self.res)
        self._update_drop_panel()

    # ------------------------------------------------------------ UI
    def _build_ui(self, review):
        lay = QVBoxLayout(self)
        tb = QHBoxLayout()
        tb.addWidget(QLabel("BPM"))
        self.s_bpm = QDoubleSpinBox()
        self.s_bpm.setRange(40, 250)
        self.s_bpm.setDecimals(2)
        self.s_bpm.setValue(self.state["bpm"])
        self.s_bpm.editingFinished.connect(lambda: self._set_bpm(self.s_bpm.value()))
        tb.addWidget(self.s_bpm)
        for txt, f in (("×2", 2), ("÷2", 0.5), ("×1.5", 1.5), ("×⅔", 2 / 3)):
            b = QPushButton(txt)
            b.setFixedWidth(48)
            b.clicked.connect(lambda _=False, f=f: self._set_bpm(self.state["bpm"] * f))
            tb.addWidget(b)
        tb.addSpacing(16)
        b = QPushButton("Bar 1 starts at playhead")
        b.setToolTip("Move the bar grid so a bar line falls exactly on the playhead (fixes the downbeat).")
        b.clicked.connect(self._downbeat_here)
        tb.addWidget(b)
        for txt, d in (("◀ beat", -1), ("◀ 10ms", -0.01), ("10ms ▶", 0.01), ("beat ▶", 1)):
            bb = QPushButton(txt)
            bb.clicked.connect(lambda _=False, d=d: self._nudge(d))
            tb.addWidget(bb)
        tb.addStretch()
        self.k_click = QCheckBox("Click track")
        self.k_click.setToolTip("Play with a metronome on the grid to check the beat and downbeat")
        tb.addWidget(self.k_click)
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.clicked.connect(self.toggle_play)
        tb.addWidget(self.btn_play)
        self.pos = QLabel("0:00.0")
        tb.addWidget(self.pos)
        lay.addLayout(tb)

        # drop panel
        self.drop_box = QFrame()
        self.drop_box.setStyleSheet("QFrame { background:#1d2230; border-radius:6px; }")
        dl = QHBoxLayout(self.drop_box)
        self.drop_label = QLabel()
        dl.addWidget(self.drop_label)
        self.cand_box = QHBoxLayout()
        dl.addLayout(self.cand_box)
        dl.addStretch()
        self.btn_pick = QPushButton("🎯 Pick drop")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip("Click roughly where the drop hits - it snaps to the beat where the music actually drops")
        self.btn_pick.toggled.connect(self._pick_mode)
        dl.addWidget(self.btn_pick)
        b = QPushButton("Drop near playhead")
        b.setToolTip("Find the drop within ~2 bars of the playhead")
        b.clicked.connect(lambda: self._smart_drop(self.canvas.playhead))
        dl.addWidget(b)
        self.btn_approve = QPushButton("✓ Approve drop")
        self.btn_approve.setObjectName("primary")
        self.btn_approve.clicked.connect(self._approve)
        dl.addWidget(self.btn_approve)
        lay.addWidget(self.drop_box)

        self.canvas = WaveCanvas(self.peaks, self.duration)
        self.canvas.seek.connect(self.seek)
        self.canvas.pick.connect(self._smart_drop)
        self.canvas.hover.connect(self._hover_pick)
        self.canvas.boundary_moved.connect(self._move_boundary)
        self.canvas.context.connect(self._context_menu)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.canvas)
        self.scroll.setWidgetResizable(False)
        lay.addWidget(self.scroll, 1)
        lay.addWidget(QLabel("<span style='color:#7b8494'>Drag section edges in the coloured strip · right-click for labels / split / merge / "
                             "set drop · click to move the playhead · Ctrl+wheel to zoom</span>"))

        bot = QHBoxLayout()
        b = QPushButton("↺ Reset to detected")
        b.clicked.connect(self._reset)
        bot.addWidget(b)
        bot.addStretch()
        b = QPushButton("Cancel" if not review else "Stop reviewing")
        b.clicked.connect(self.reject)
        bot.addWidget(b)
        if review:
            b = QPushButton("Skip")
            b.clicked.connect(lambda: self.done(2))
            bot.addWidget(b)
        b = QPushButton("Save" if not review else "Save && next")
        b.setObjectName("primary")
        b.clicked.connect(self._save)
        bot.addWidget(b)
        lay.addLayout(bot)
        self.canvas.resize(self.canvas.width(), 300)

    def _update_drop_panel(self):
        r = self.res
        fd = r.get("first_drop_bar")
        conf = r.get("drop_confidence", 0)
        if fd is None:
            txt = "<b>No drop found.</b> Pick one below or set it at the playhead."
        else:
            t = r["bar_times"][fd] if fd < len(r["bar_times"]) else 0
            state = "<span style='color:#22c55e'>approved ✓</span>" if r.get("drop_approved") else \
                ("<span style='color:#f59e0b'>not sure ⚠</span>" if r.get("drop_uncertain") else "looks right")
            txt = f"<b>Drop:</b> bar {fd + 1} at {fmt(t)} · confidence {int(conf * 100)}% · {state}"
        if r.get("downbeat_confidence", 1) < 0.2 and not r.get("edited"):
            txt += "<br><span style='color:#f59e0b'>Bar 1 is uncertain: turn on Click track and use ◀ beat / beat ▶ until the accent lands on the 1.</span>"
        self.drop_label.setText(txt)
        while self.cand_box.count():
            w = self.cand_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        if not r.get("drop_approved"):
            self.cand_box.addWidget(QLabel("  Candidates:"))
            for c in r["drop_candidates"][:4]:
                b = QPushButton(f"bar {c['bar'] + 1} · {fmt(c['time'])}")
                b.setToolTip("Left-click: listen from 2 bars before · Right-click: use as the drop")
                b.clicked.connect(lambda _=False, c=c: self._audition(c["time"]))
                b.setContextMenuPolicy(Qt.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda _p, c=c: self._set_drop(c["bar"]))
                use = QPushButton("Use")
                use.setMinimumWidth(52)
                use.clicked.connect(lambda _=False, c=c: self._set_drop(c["bar"]))
                self.cand_box.addWidget(b)
                self.cand_box.addWidget(use)

    # ------------------------------------------------------------ edits
    def _changed(self):
        self.dirty = True
        self._recompute()

    def _set_bpm(self, bpm):
        bpm = float(np.clip(bpm, 40, 250))
        # keep the current first bar line fixed in time
        self.state["downbeat"] = self.res["bar_times"][0]
        old_bar = 4 * 60.0 / self.state["bpm"]
        new_bar = 4 * 60.0 / bpm
        self.state["sections"] = [[int(round(a * old_bar / new_bar)), l] for a, l in self.state["sections"]]
        self.state["bpm"] = bpm
        self.s_bpm.setValue(bpm)
        self._changed()

    def _downbeat_here(self):
        self._shift_grid_to(self.canvas.playhead)

    def _shift_grid_to(self, t_new):
        old0 = self.res["bar_times"][0]
        bar_p = 4 * 60.0 / self.state["bpm"]
        b0 = t_new - np.floor(t_new / bar_p) * bar_p
        shift_bars = int(round((old0 - b0) / bar_p))
        self.state["downbeat"] = float(b0)
        self.state["sections"] = [[max(0, a + shift_bars), l] for a, l in self.state["sections"]]
        self._changed()

    def _nudge(self, d):
        beat = 60.0 / self.state["bpm"]
        dt = d * beat if abs(d) >= 1 else d
        self._shift_grid_to(self.res["bar_times"][0] + dt if self.res["bar_times"][0] + dt >= 0
                            else self.res["bar_times"][0] + dt + 4 * beat)

    def _move_boundary(self, idx, bar):
        secs = self.state["sections"]
        lo = secs[idx - 1][0] + 1
        hi = secs[idx + 1][0] - 1 if idx + 1 < len(secs) else self.res["nbars"] - 1
        secs[idx][0] = int(np.clip(bar, lo, hi))
        self._changed()

    def _section_index(self, t):
        for i, s in enumerate(self.res["sections"]):
            if s["start"] <= t < s["end"]:
                return i
        return len(self.res["sections"]) - 1

    def _context_menu(self, t, gpos):
        i = self._section_index(t)
        bar = self.canvas.bar_at(t)
        m = QMenu(self)
        lab = m.addMenu("Label this section")
        for l in an.LABELS:
            a = lab.addAction(l)
            a.triggered.connect(lambda _=False, l=l: self._relabel(i, l))
        a = m.addAction(f"Split here (bar {bar + 1})")
        a.triggered.connect(lambda: self._split(bar))
        if i + 1 < len(self.res["sections"]):
            a = m.addAction("Merge with next section")
            a.triggered.connect(lambda: self._merge(i))
        if i > 0:
            a = m.addAction("Remove this section's start (merge into previous)")
            a.triggered.connect(lambda: self._merge(i - 1))
        m.addSeparator()
        a = m.addAction("★ The drop is around here (snap to it)")
        a.triggered.connect(lambda: self._smart_drop(t))
        a = m.addAction(f"Drop starts exactly at bar {bar + 1}")
        a.triggered.connect(lambda: self._set_drop(bar))
        m.exec(gpos.toPoint())

    def _relabel(self, i, l):
        self.state["sections"][i][1] = l
        self._changed()

    def _split(self, bar):
        secs = self.state["sections"]
        if any(a == bar for a, _ in secs):
            return
        i = max(k for k, (a, _) in enumerate(secs) if a < bar)
        secs.insert(i + 1, [bar, secs[i][1]])
        self._changed()

    def _merge(self, i):
        secs = self.state["sections"]
        if i + 1 < len(secs):
            del secs[i + 1]
            self._changed()

    def _set_drop(self, bar):
        r = an.set_drop(dict(self.res), int(bar))
        self.state["sections"] = [[s["start_bar"], s["label"]] for s in r["sections"]]
        self.state["approved"] = True
        self._changed()

    # ---- smart drop picking
    def _beat_levels(self):
        key = (round(self.res["beat0"], 5) if "beat0" in self.res else None, round(self.res["period"], 6),
               round(self.res["bar_times"][0], 5))
        if self._levels is None or self._levels[0] != key:
            b0 = self.res["bar_times"][0] % self.res["period"]
            self._levels = (key, an.BeatLevels(self.wave_y, WAVE_SR, b0, self.res["period"]))
        return self._levels[1]

    def _pick_mode(self, on):
        self.canvas.pick_mode = on
        if not on:
            self.canvas.ghost = None
            self.canvas.setCursor(Qt.ArrowCursor)
        self.canvas.update()
        self.pick_hint(on)

    def pick_hint(self, on):
        if on:
            self.drop_label.setText("<b>🎯 Click near the drop</b> - anywhere within ~2 bars is fine; "
                                    "it snaps to where the music actually drops.")
        else:
            self._update_drop_panel()

    def _hover_pick(self, t):
        pk = an.smart_drop_pick(self._beat_levels(), t, self.res["bar_times"][0])
        label = f"drop → bar {pk['bar'] + 1}" if pk["on_bar"] else f"drop → beat {pk['shift_beats']:+d} (fix grid?)"
        self.canvas.ghost = (pk["time"], label)
        self.canvas.update()

    def _smart_drop(self, t):
        pk = an.smart_drop_pick(self._beat_levels(), t, self.res["bar_times"][0])
        if self.btn_pick.isChecked():
            self.btn_pick.setChecked(False)
        self.canvas.ghost = None
        if not pk["on_bar"]:
            beats = pk["shift_beats"]
            msg = (f"The drop near there starts {abs(beats)} beat{'s' if abs(beats) != 1 else ''} "
                   f"{'after' if beats > 0 else 'before'} a bar line - the bar grid is probably shifted.\n\n"
                   "Shift the grid so the drop lands on beat 1? (Recommended - keeps mixes on the beat.)")
            ans = QMessageBox.question(self, "Drop", msg, QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if ans == QMessageBox.Cancel:
                return
            if ans == QMessageBox.Yes:
                self._log_pick(t, pk, True)
                self._shift_grid_to(pk["time"])
                bar = self.canvas.bar_at(pk["time"])
                self._set_drop(bar)
                self._after_pick(bar, "grid shifted so the drop is on beat 1")
                return
            bar = pk.get("bar_alt", pk["bar"])
        else:
            bar = pk["bar"]
        self._log_pick(t, pk, False)
        self._set_drop(bar)
        self._after_pick(bar, pk["reason"])

    def _log_pick(self, t_click, pk, grid_fixed):
        try:
            editlog.log("drop_pick", self.raw,
                        before={"auto_drop_bar": None if self.raw.get("first_drop_bar") is None
                                else self.raw["first_drop_bar"] + 1},
                        after={"click_offset_beats": round((t_click - pk["time"]) / self.res["period"], 2),
                               "snapped_bar": pk["bar"] + 1, "on_bar": pk["on_bar"], "grid_fixed": grid_fixed,
                               "reason": pk["reason"]})
        except Exception as e:
            print("edit log:", e)

    def _after_pick(self, bar, reason):
        t = self.res["bar_times"][bar] if bar < len(self.res["bar_times"]) else 0
        self._update_drop_panel()
        self.drop_label.setText(self.drop_label.text() + f"<br><span style='color:#22c55e'>Snapped to bar {bar + 1} "
                                f"({reason}). Playing from 2 bars before…</span>")
        self._audition(t)

    def _approve(self):
        if self.res.get("first_drop_bar") is None:
            QMessageBox.information(self, "Drop", "Pick a drop first (candidate, playhead or right-click).")
            return
        self.state["approved"] = True
        self._changed()

    def _reset(self):
        self.state = {"bpm": self.raw["bpm"], "downbeat": self.raw["bar_times"][0],
                      "sections": [[s["start_bar"], s["label"]] for s in self.raw["sections"]], "approved": False}
        self.s_bpm.setValue(self.raw["bpm"])
        self._reset_all = True
        self._changed()

    def _save(self):
        if getattr(self, "_reset_all", False) and self._edits() == {"sections": [[s["start_bar"], s["label"]] for s in self.raw["sections"]], "approved": False}:
            an.clear_edits(self.path)
        else:
            an.save_edits(self.path, self._edits())
        self.stop()
        final = an.analyze_cached(self.path)
        try:
            diff = editlog.editor_diff(self.raw, final)
            if diff:
                fd = self.raw.get("first_drop_bar")
                editlog.log("editor_save", self.raw,
                            before={"bpm": self.raw["bpm"], "drop_bar": None if fd is None else fd + 1,
                                    "sections": " › ".join(f"{x['label']}@{x['start_bar'] + 1}" for x in self.raw["sections"])},
                            after=diff, review=bool(getattr(self, "_review", None)))
        except Exception as e:
            print("edit log:", e)
        self.saved.emit(self.path, final)
        self.accept()

    # ------------------------------------------------------------ playback
    def _init_player(self):
        self.player = None
        self.clip_offset = 0.0
        try:
            from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.player.setAudioOutput(self.audio)
            self.player.positionChanged.connect(self._pos)
        except Exception:
            pass

    def _pos(self, ms):
        t = self.clip_offset + ms / 1000
        self.canvas.playhead = t
        self.canvas.update()
        self.pos.setText(fmt(t))
        x = self.canvas.x(t)
        sb = self.scroll.horizontalScrollBar()
        vw = self.scroll.viewport().width()
        if x < sb.value() or x > sb.value() + vw - 30:
            sb.setValue(int(x - vw * 0.2))

    def _center(self, t):
        sb = self.scroll.horizontalScrollBar()
        sb.setValue(int(self.canvas.x(t) - self.scroll.viewport().width() / 2))
        self.canvas.playhead = t
        self.canvas.update()

    def seek(self, t):
        self.canvas.playhead = t
        self.canvas.update()
        self.pos.setText(fmt(t))
        if self.player and self._playing():
            self.play_from(t)

    def _playing(self):
        from PySide6.QtMultimedia import QMediaPlayer
        return self.player.playbackState() == QMediaPlayer.PlayingState

    def toggle_play(self):
        if not self.player:
            return
        if self._playing():
            self.stop()
        else:
            self.play_from(self.canvas.playhead)

    def stop(self):
        if self.player:
            self.player.stop()
        self.btn_play.setText("▶ Play")

    def _audition(self, t):
        start = max(0.0, t - 2 * 4 * self.res["period"])
        self.canvas.playhead = start
        self._center(t)
        self.play_from(start)

    def play_from(self, t):
        if not self.player:
            return
        self.player.stop()
        if self.k_click.isChecked():
            path = self._click_clip(t, 30.0)
            self.clip_offset = t
            self.player.setSource(QUrl.fromLocalFile(path))
            self.player.play()
        else:
            self.clip_offset = 0.0
            self.player.setSource(QUrl.fromLocalFile(self.path))
            self.player.setPosition(int(t * 1000))
            self.player.play()
        self.btn_play.setText("■ Stop")

    def _click_clip(self, t, dur):
        sr = 44100
        y, _ = librosa.load(self.path, sr=sr, mono=False, offset=t, duration=dur)
        if y.ndim == 1:
            y = np.stack([y, y])
        y = y.T * 0.7
        tt = np.arange(int(0.03 * sr)) / sr
        hi = np.sin(2 * np.pi * 1760 * tt) * np.exp(-tt * 120)
        lo = np.sin(2 * np.pi * 1100 * tt) * np.exp(-tt * 120)
        period = self.res["period"]
        b0 = self.res["bar_times"][0]
        k0 = int(np.ceil((t - b0) / period))
        k = k0
        while True:
            bt = b0 + k * period
            if bt >= t + dur:
                break
            i = int((bt - t) * sr)
            c = hi if k % 4 == 0 else lo
            e = min(len(y), i + len(c))
            if 0 <= i < len(y):
                y[i:e] += (c[:e - i] * (0.6 if k % 4 == 0 else 0.35))[:, None]
            k += 1
        from .cleanup import temp_dir
        path = os.path.join(temp_dir(), f"click_{os.getpid()}_{id(self)}.wav")
        self._click_files = getattr(self, "_click_files", set()) | {path}
        if self.player:
            self.player.setSource(QUrl())
        sf.write(path, np.clip(y, -1, 1).astype(np.float32), sr)
        return path

    def _cleanup_clips(self):
        if self.player:
            self.player.setSource(QUrl())
        for f in getattr(self, "_click_files", ()):
            try:
                os.remove(f)
            except OSError:
                pass

    def done(self, r):
        self.stop()
        self._cleanup_clips()
        super().done(r)

    def closeEvent(self, e):
        self.stop()
        super().closeEvent(e)

    def reject(self):
        self.stop()
        super().reject()
