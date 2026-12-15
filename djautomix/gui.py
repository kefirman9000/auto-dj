"""DJ AutoMix - drag-and-drop automatic DJ mixing GUI (PySide6)."""
import os
import sys
import tempfile
import traceback
import webbrowser
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QFont, QAction, QPainterPath
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QPushButton, QLabel, QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QGroupBox, QFormLayout,
    QSlider, QProgressBar, QFileDialog, QMessageBox, QSplitter, QScrollArea, QHeaderView,
    QAbstractItemView, QGridLayout, QSizePolicy, QToolButton, QMenu, QDialog, QTabWidget,
)

from . import __version__, APP_NAME
from .analysis import analyze_cached
from .planner import Settings, STYLES, STYLE_HELP, FX, FEELS, KEY_MODES, build_plan, snap_targets, time_to_bar
from . import splice
from .visualizer import Visualizer
from . import renderer, updater, stems as stem_mod
from . import analysis as an
from . import editlog

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif", ".opus", ".wma"}
SECTION_COLORS = {
    "Intro": "#3b82f6", "Build": "#f59e0b", "Drop": "#ef4444", "Chorus": "#ef4444",
    "Breakdown": "#10b981", "Verse": "#8b8f98", "Outro": "#6366f1",
}
FX_COLORS = {"riser": "#e879f9", "snare_roll": "#fbbf24", "stutter": "#22d3ee", "rewind": "#f472b6",
             "brake": "#fb923c", "gap": "#a3a3a3", "echo": "#60a5fa"}

DARK_QSS = """
QWidget { background: #15171c; color: #e6e6e6; font-size: 12px; }
QGroupBox { border: 1px solid #2c313a; border-radius: 6px; margin-top: 14px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; color: #9aa4b2; }
QTableWidget { background: #1b1e24; gridline-color: #2a2e36; selection-background-color: #2d4a7a; }
QTabBar::tab { background: #1b1e24; color: #9aa4b2; padding: 7px 18px; border: 1px solid #2c313a; border-bottom: none; }
QTabBar::tab:selected { background: #262b33; color: #e6e6e6; }
QHeaderView::section { background: #20242b; color: #9aa4b2; border: none; padding: 4px; }
QPushButton { background: #262b33; border: 1px solid #343a44; border-radius: 5px; padding: 6px 12px; }
QPushButton:hover { background: #2f3540; }
QPushButton:disabled { color: #666; }
QPushButton:checked { background: #15803d; border-color: #22c55e; }
QCheckBox:disabled, QLabel:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: #555b66; }
QSlider:disabled { opacity: 0.4; }
QPushButton#primary { background: #2563eb; border-color: #2563eb; font-weight: bold; }
QPushButton#primary:hover { background: #3b74f0; }
QComboBox, QSpinBox, QDoubleSpinBox { background: #20242b; border: 1px solid #343a44; border-radius: 4px; padding: 2px 6px; }
QProgressBar { background: #20242b; border: 1px solid #343a44; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #2563eb; border-radius: 3px; }
QScrollArea { border: none; }
QToolTip { background: #20242b; color: #e6e6e6; border: 1px solid #343a44; }
"""


def fmt(sec):
    return renderer.fmt_time(sec)


# =============================================================== workers
class AnalyzeWorker(QThread):
    result = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, paths, workers):
        super().__init__()
        self.paths = paths
        self.workers = workers
        self._stop = False

    def run(self):
        try:
            with ProcessPoolExecutor(max_workers=self.workers) as ex:
                futs = {ex.submit(analyze_cached, p): p for p in self.paths}
                for f in as_completed(futs):
                    if self._stop:
                        break
                    p = futs[f]
                    try:
                        self.result.emit(p, f.result())
                    except Exception as e:
                        self.failed.emit(p, str(e))
        except Exception as e:
            for p in self.paths:
                self.failed.emit(p, f"analysis engine error: {e}")

    def stop(self):
        self._stop = True


class RenderWorker(QThread):
    progress = Signal(float, str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, plan, path, keylock):
        super().__init__()
        self.plan, self.path, self.keylock = plan, path, keylock
        self._cancel = False

    def run(self):
        try:
            renderer.render(self.plan, self.path, keylock=self.keylock,
                            progress=lambda f, m: self.progress.emit(f, m),
                            cancel=lambda: self._cancel)
            self.done.emit(self.path)
        except renderer.Cancelled:
            self.failed.emit("Cancelled")
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))

    def cancel(self):
        self._cancel = True


class UpdateWorker(QThread):
    checked = Signal(dict)
    progress = Signal(float)
    downloaded = Signal(str)
    failed = Signal(str)

    def __init__(self, info=None, dl_name="DJAutoMix_update.zip"):
        super().__init__()
        self.info = info
        self.dl_name = dl_name

    def run(self):
        try:
            if self.info is None:
                self.checked.emit(updater.check())
            else:
                self.downloaded.emit(updater.download(self.info, lambda f: self.progress.emit(f), self.dl_name))
        except Exception as e:
            self.failed.emit(str(e))


# =============================================================== timeline
class Timeline(QWidget):
    seek = Signal(float)
    moved = Signal(int, int)          # transition index, A bar where B's anchor should land
    reset_position = Signal(int)
    fades_changed = Signal(int, dict)  # track index, {"fade_in_bars"|"fade_out_bars"|"end_bar": value}
    reset_fades = Signal(int)

    LANE_H = 58
    TOP = 22

    def __init__(self):
        super().__init__()
        self.plan = None
        self.pps = 2.0
        self.playhead = None
        self.setMinimumHeight(self.TOP + 2 * self.LANE_H + 40)
        self.setMouseTracking(True)
        self.block_rects = []         # (track index, QRectF)
        self.drag = None
        self.ghost = None
        self.snap_fn = None
        self.fdrag = None             # fade / trim drag in progress
        self.hover_i = None
        self.HS = 7                   # handle size (px)

    def set_plan(self, plan):
        self.plan = plan
        self._resize()
        self.update()

    def fit(self, width):
        if self.plan:
            self.pps = max(0.2, (width - 20) / max(1, self.plan["duration"]))
            self._resize()

    def _resize(self):
        w = int((self.plan["duration"] if self.plan else 60) * self.pps) + 20
        self.setMinimumWidth(w)
        self.resize(w, self.height())

    def x(self, t):
        return 10 + t * self.pps

    def set_playhead(self, t):
        self.playhead = t
        self.update()

    def _block_at(self, pos):
        for i, r in reversed(self.block_rects):
            if r.contains(pos):
                return i
        return None

    # ---- fade handles / trim edge geometry
    def _handles(self, i):
        r = dict(self.block_rects).get(i)
        if r is None:
            return None
        P = self.plan["tracks"][i]
        uf = P.get("user_fade") or {}
        fi = uf.get("fade_in_s", 0.0) * self.pps
        fo = uf.get("fade_out_s", 0.0) * self.pps
        return {"in": QPointF(r.left() + fi, r.top() + 6), "out": QPointF(r.right() - fo, r.top() + 6),
                "edge_x": r.right(), "rect": r}

    def _hit_fade(self, pos):
        if not self.plan:
            return None
        for i, r in reversed(self.block_rects):
            if not r.adjusted(-8, -4, 8, 4).contains(pos):
                continue
            h = self._handles(i)
            for kind in ("out", "in"):
                c = h[kind]
                if abs(pos.x() - c.x()) <= self.HS + 2 and abs(pos.y() - c.y()) <= self.HS + 3:
                    return i, kind
            if abs(pos.x() - h["edge_x"]) <= 6 and pos.y() > r.top() + 14:
                return i, "trim"
        return None

    def _fade_value(self, i, kind, x, free):
        P = self.plan["tracks"][i]
        tr = P["track"]
        bar_s = P.get("bar_mix_s") or 4 * tr["period"]
        start, end = P["mix_start_play"], P["mix_end"]
        t = (x - 10) / self.pps
        if kind == "trim":
            t = min(max(t, start + 2 * bar_s), P.get("auto_mix_end", end))
            nat = float(P["tmap"].mix_to_nat(t))
            fbar = (nat - tr["bar_times"][0]) / (4 * tr["period"])
            bar = int(round(fbar)) if not free else int(np.floor(fbar))
            tb = float(P["tmap"].nat_to_mix(tr["bar_times"][0] + bar * 4 * tr["period"]))
            return {"end_bar": bar}, tb
        length = (end - t) if kind == "out" else (t - start)
        length = max(0.0, min(length, 0.9 * (end - start)))
        bars = length / bar_s
        bars = round(bars) if not free else round(bars * 4) / 4
        key = "fade_out_bars" if kind == "out" else "fade_in_bars"
        return {key: bars}, (end - bars * bar_s) if kind == "out" else (start + bars * bar_s)

    def mousePressEvent(self, e):
        if not self.plan:
            return
        hit = self._hit_fade(e.position()) if e.button() == Qt.LeftButton else None
        if hit:
            self.fdrag = {"i": hit[0], "kind": hit[1], "val": None, "t": None}
            return
        i = self._block_at(e.position())
        if e.button() == Qt.RightButton and i is not None:
            m = QMenu(self)
            if i > 0:
                tr = self.plan["transitions"][i - 1]
                a = m.addAction("Reset position (automatic)")
                a.setEnabled(bool(tr.get("user_placed")))
                a.triggered.connect(lambda: self.reset_position.emit(i - 1))
            uf = self.plan["tracks"][i].get("user_fade") or {}
            a2 = m.addAction("Reset fades && trim")
            a2.setEnabled(bool(uf.get("fade_in_s") or uf.get("fade_out_s") or uf.get("trimmed")))
            a2.triggered.connect(lambda: self.reset_fades.emit(i))
            m.exec(e.globalPosition().toPoint())
            return
        if e.button() == Qt.LeftButton and i and self.snap_fn:
            self.drag = {"i": i, "x0": e.position().x(), "anchor0": self.plan["transitions"][i - 1]["mix_anchor"],
                         "moved": False}
            self.setCursor(Qt.ClosedHandCursor)
            return
        self.seek.emit(max(0.0, (e.position().x() - 10) / self.pps))

    def mouseMoveEvent(self, e):
        if self.fdrag:
            d = self.fdrag
            d["val"], d["t"] = self._fade_value(d["i"], d["kind"], e.position().x(),
                                                bool(e.modifiers() & Qt.ShiftModifier))
            self.update()
            return
        if self.plan and not self.drag:
            hi = self._block_at(e.position())
            if hi != self.hover_i:
                self.hover_i = hi
                self.update()
            hit = self._hit_fade(e.position())
            if hit:
                self.setCursor(Qt.SplitHCursor if hit[1] == "trim" else Qt.SizeHorCursor)
                return
        if self.drag:
            dx = e.position().x() - self.drag["x0"]
            if abs(dx) > 3:
                self.drag["moved"] = True
            if self.drag["moved"]:
                d = self.drag
                free = bool(e.modifiers() & Qt.ShiftModifier)
                snap = self.snap_fn(d["i"] - 1, d["anchor0"] + dx / self.pps, free)
                self.ghost = (d["i"], snap["mix_time"] - d["anchor0"], snap)
                self.update()
            return
        if self.plan and self._block_at(e.position()):
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def leaveEvent(self, e):
        if self.hover_i is not None:
            self.hover_i = None
            self.update()

    def mouseReleaseEvent(self, e):
        if self.fdrag:
            d, self.fdrag = self.fdrag, None
            if d["val"] is not None:
                self.fades_changed.emit(d["i"], d["val"])
            self.update()
            return
        if not self.drag:
            return
        d, g = self.drag, self.ghost
        self.drag, self.ghost = None, None
        self.setCursor(Qt.OpenHandCursor)
        if d["moved"] and g:
            self.moved.emit(d["i"] - 1, g[2]["a_bar"])
        elif not d["moved"]:
            self.seek.emit(max(0.0, (e.position().x() - 10) / self.pps))
        self.update()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier and self.plan:
            f = 1.25 if e.angleDelta().y() > 0 else 0.8
            self.pps = min(60, max(0.2, self.pps * f))
            self._resize()
            self.update()
        else:
            super().wheelEvent(e)

    def _gain_curve(self, P, ts):
        def env(pts):
            if not pts:
                return np.ones_like(ts)
            pts = sorted(pts)
            return np.interp(ts, [q[0] for q in pts], [q[1] for q in pts])
        e = P["env"]
        g = env(e["vol"]) * env(e.get("fade")) * np.maximum(env(e["hi"]) * env(e.get("music")),
                                                           0.6 * env(e["lo"]) * env(e.get("bass")))
        return np.clip(g, 0, 1)

    def _paint_fades(self, p, i, P, x0, x1, y0, h):
        """Volume overlay (auto transition fades + user fades) and DAW-style handles."""
        if x1 - x0 < 6:
            return
        n = int(max(8, min(400, (x1 - x0) / 3)))
        xs = np.linspace(x0, x1, n)
        ts = (xs - 10) / self.pps
        g = self._gain_curve(P, ts)
        d = self.fdrag if self.fdrag and self.fdrag["i"] == i and self.fdrag["t"] is not None else None
        if d:
            tt = d["t"]
            if d["kind"] == "out" and tt < P["mix_end"]:
                k = np.clip((P["mix_end"] - ts) / max(1e-6, P["mix_end"] - tt), 0, 1)
                g = np.minimum(g, np.sin(k * np.pi / 2))
            elif d["kind"] == "in" and tt > P["mix_start_play"]:
                k = np.clip((ts - P["mix_start_play"]) / max(1e-6, tt - P["mix_start_play"]), 0, 1)
                g = np.minimum(g, np.sin(k * np.pi / 2))
            elif d["kind"] == "trim":
                g = np.where(ts > tt, 0.0, g)
        if g.min() < 0.98:
            top = QPainterPath()
            top.moveTo(QPointF(x0, y0))
            for x, v in zip(xs, g):
                top.lineTo(QPointF(x, y0 + (1 - v) * h))
            top.lineTo(QPointF(x1, y0))
            top.closeSubpath()
            p.fillPath(top, QColor(0, 0, 0, 110))
            line = QPainterPath()
            line.moveTo(QPointF(xs[0], y0 + (1 - g[0]) * h))
            for x, v in zip(xs[1:], g[1:]):
                line.lineTo(QPointF(x, y0 + (1 - v) * h))
            p.setPen(QPen(QColor(253, 230, 138, 200), 1.4))
            p.drawPath(line)
        if d and d["kind"] == "trim":
            xt = self.x(d["t"])
            p.fillRect(QRectF(xt, y0, x1 - xt, h), QColor(0, 0, 0, 150))
            p.setPen(QPen(QColor("#f43f5e"), 2))
            p.drawLine(QPointF(xt, y0), QPointF(xt, y0 + h))
        uf = P.get("user_fade") or {}
        show = self.hover_i == i or (self.fdrag and self.fdrag["i"] == i) or \
            uf.get("fade_in_s") or uf.get("fade_out_s")
        if not show:
            return
        hd = self._handles(i)
        for kind in ("in", "out"):
            c = QPointF(hd[kind])
            if d and d["kind"] == kind:
                c.setX(self.x(d["t"]))
            p.setPen(QPen(QColor("#111318"), 1))
            p.setBrush(QColor("#ffffff"))
            p.drawRect(QRectF(c.x() - self.HS / 2 - 1, c.y() - self.HS / 2 - 1, self.HS + 2, self.HS + 2))
        p.setBrush(Qt.NoBrush)
        if d and d["val"]:
            k, v = next(iter(d["val"].items()))
            lab = {"fade_in_bars": f"fade in {v:g} bars", "fade_out_bars": f"fade out {v:g} bars",
                   "end_bar": f"end at bar {v + 1}"}[k]
            bx = min(self.x(d["t"]) + 8, self.width() - 130)
            p.fillRect(QRectF(bx, y0 + 14, 9 + 7 * len(lab), 18), QColor(20, 20, 20, 220))
            p.setPen(QColor("#fde68a"))
            p.drawText(QPointF(bx + 5, y0 + 27), lab)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#111318"))
        if not self.plan:
            p.setPen(QColor("#6b7280"))
            p.drawText(self.rect(), Qt.AlignCenter, "The mix timeline appears here once tracks are analyzed")
            return
        plan = self.plan
        # ruler
        p.setPen(QColor("#3a3f4a"))
        step = 30 if self.pps > 3 else 60 if self.pps > 1 else 120 if self.pps > 0.5 else 300
        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        t = 0
        while t <= plan["duration"]:
            x = self.x(t)
            p.setPen(QColor("#2a2e36"))
            p.drawLine(QPointF(x, self.TOP - 4), QPointF(x, self.height()))
            p.setPen(QColor("#7b8494"))
            p.drawText(QPointF(x + 2, 12), fmt(t))
            t += step
        # transitions shading
        for tr in plan["transitions"]:
            x0, x1 = self.x(tr["mix_start"]), self.x(tr["mix_end"])
            p.fillRect(QRectF(x0, self.TOP, max(2, x1 - x0), 2 * self.LANE_H), QColor(255, 255, 255, 18))
        # tracks
        for i, P in enumerate(plan["tracks"]):
            lane = i % 2
            y0 = self.TOP + lane * self.LANE_H + 4
            h = self.LANE_H - 8
            tm = P["tmap"]
            tr = P["track"]
            x0, x1 = self.x(P["mix_start_play"]), self.x(P["mix_end"])
            if i == 0:
                self.block_rects = []
            self.block_rects.append((i, QRectF(x0, y0, x1 - x0, h)))
            p.fillRect(QRectF(x0, y0, x1 - x0, h), QColor("#1f2430"))
            for s in tr["sections"]:
                a, b = max(s["start"], P["play_from"]), min(s["end"], P["play_to"])
                if b <= a:
                    continue
                sx0, sx1 = self.x(tm.nat_to_mix(a)), self.x(tm.nat_to_mix(b))
                c = QColor(SECTION_COLORS.get(s["label"], "#888"))
                c.setAlpha(150)
                p.fillRect(QRectF(sx0, y0, sx1 - sx0, h), c)
                if sx1 - sx0 > 34:
                    p.setPen(QColor(255, 255, 255, 200))
                    p.drawText(QRectF(sx0 + 3, y0 + h - 14, sx1 - sx0 - 4, 12), Qt.AlignLeft, s["label"])
            # energy curve
            path = QPainterPath()
            first = True
            bt = tr["bar_times"]
            for k, e in enumerate(tr["bar_energy"]):
                tb = (bt[k] + bt[k + 1]) / 2 if k + 1 < len(bt) else bt[k]
                if tb < P["play_from"] or tb > P["play_to"]:
                    continue
                pt = QPointF(self.x(tm.nat_to_mix(tb)), y0 + h - 16 - e * (h - 30))
                if first:
                    path.moveTo(pt)
                    first = False
                else:
                    path.lineTo(pt)
            p.setPen(QPen(QColor(255, 255, 255, 170), 1.2))
            p.drawPath(path)
            p.setPen(QColor("#ffffff"))
            p.drawText(QRectF(x0 + 4, y0 + 2, max(10, x1 - x0 - 8), 14), Qt.AlignLeft,
                       f"{i + 1}. {tr['title']}  ·  {tr['bpm']:.0f}→{P['eff_bpm'] * P['speed_pts'][-1][1]:.1f} BPM · {tr['camelot']}")
            p.setPen(QPen(QColor("#4b5563"), 1))
            p.drawRect(QRectF(x0, y0, x1 - x0, h))
            self._paint_fades(p, i, P, x0, x1, y0, h)
        # intro loops (drawn in the lane of the track they belong to)
        lane_of = {P["track"]["path"]: i % 2 for i, P in enumerate(plan["tracks"])}
        for ax in plan.get("aux", []):
            lane = lane_of.get(ax["track"]["path"], 0)
            y0 = self.TOP + lane * self.LANE_H + 4
            x0, x1 = self.x(ax["mix_start_play"]), self.x(ax["mix_end"])
            p.fillRect(QRectF(x0, y0, x1 - x0, self.LANE_H - 8), QColor(59, 130, 246, 90))
            p.setPen(QPen(QColor("#93c5fd"), 1, Qt.DotLine))
            p.drawRect(QRectF(x0, y0, x1 - x0, self.LANE_H - 8))
            p.drawText(QRectF(x0 + 3, y0 + 2, x1 - x0, 14), Qt.AlignLeft, "↻ loop")
        # fx lane
        fy = self.TOP + 2 * self.LANE_H + 4
        for e in plan["fx"]:
            x0, x1 = self.x(e["mix_start"]), self.x(e["mix_end"])
            p.fillRect(QRectF(x0, fy, max(3, x1 - x0), 12), QColor(FX_COLORS.get(e["type"], "#999")))
        for tr in plan["transitions"]:
            x = self.x(tr["mix_anchor"])
            p.setPen(QPen(QColor("#fbbf24"), 1.5, Qt.DashLine))
            p.drawLine(QPointF(x, self.TOP), QPointF(x, fy + 14))
            p.setPen(QColor("#fbbf24"))
            p.drawText(QPointF(x + 3, fy + 28), tr["label"])
        # drag ghost: where the song will sit, and what lines up
        if self.ghost:
            gi, off, snap = self.ghost
            P = plan["tracks"][gi]
            lane = gi % 2
            y0 = self.TOP + lane * self.LANE_H + 4
            x0, x1 = self.x(P["mix_start_play"] + off), self.x(P["mix_end"] + off)
            p.fillRect(QRectF(x0, y0, x1 - x0, self.LANE_H - 8), QColor(34, 197, 94, 45))
            p.setPen(QPen(QColor("#22c55e"), 2, Qt.DashLine))
            p.drawRect(QRectF(x0, y0, x1 - x0, self.LANE_H - 8))
            ax = self.x(snap["mix_time"])
            p.drawLine(QPointF(ax, self.TOP), QPointF(ax, self.TOP + 2 * self.LANE_H))
            lab = snap["label"]
            fm = p.fontMetrics()
            w = fm.horizontalAdvance(lab) + 12
            bx = min(ax + 6, self.width() - w - 4)
            p.fillRect(QRectF(bx, self.TOP + 2, w, 18), QColor(20, 83, 45, 235))
            p.setPen(QColor("#bbf7d0"))
            p.drawText(QPointF(bx + 6, self.TOP + 15), lab)
        if self.playhead is not None:
            x = self.x(self.playhead)
            p.setPen(QPen(QColor("#f43f5e"), 2))
            p.drawLine(QPointF(x, 0), QPointF(x, self.height()))


# =============================================================== edit report
class ReportDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit report - what you adjust by hand")
        self.resize(1100, 720)
        lay = QVBoxLayout(self)
        self.entries = editlog.read_all()
        rows, sug, self.md = editlog.summarize(self.entries)
        lay.addWidget(QLabel(f"<b>{len(self.entries)}</b> manual adjustments logged. Patterns that repeat are "
                             "good candidates for automating."))
        lay.addWidget(QLabel("<b>Could be automated</b>"))
        sl = QLabel("<br>".join(f"• {x}" for x in sug) or "<span style='color:#7b8494'>Not enough repeats yet - "
                    "keep using the editor, drags and overrides and check back.</span>")
        sl.setWordWrap(True)
        sl.setStyleSheet("QLabel { background:#1d2230; border-radius:6px; padding:8px; }")
        lay.addWidget(sl)
        lay.addWidget(QLabel("<b>Repeated adjustments</b>"))
        t1 = QTableWidget(len(rows), 3)
        t1.setHorizontalHeaderLabels(["Area", "Pattern", "Times"])
        for r, (a, p, n) in enumerate(rows):
            for c, v in enumerate((a, p, str(n))):
                t1.setItem(r, c, QTableWidgetItem(v))
        t1.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        t1.verticalHeader().setVisible(False)
        t1.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(t1, 1)
        lay.addWidget(QLabel("<b>Log</b> (before = what the app chose, after = your change)"))
        ent = list(reversed(self.entries[-500:]))
        t2 = QTableWidget(len(ent), 5)
        t2.setHorizontalHeaderLabels(["When", "What", "Song", "Before", "After"])
        for r, e in enumerate(ent):
            vals = (e["ts"], e["kind"].replace("_", " "), e["track"].get("title", ""),
                    editlog._short(e.get("before")), editlog._short(e.get("after")))
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                t2.setItem(r, c, it)
        t2.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        t2.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        t2.verticalHeader().setVisible(False)
        t2.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(t2, 2)
        bot = QHBoxLayout()
        b = QPushButton("Copy report")
        b.setToolTip("Copies a Markdown summary you can paste anywhere (e.g. to Claude)")
        b.clicked.connect(lambda: (QApplication.clipboard().setText(self.md), b.setText("Copied ✓")))
        bot.addWidget(b)
        b2 = QPushButton("Export…")
        b2.clicked.connect(self.export)
        bot.addWidget(b2)
        bot.addStretch()
        b3 = QPushButton("Clear log")
        b3.clicked.connect(self.clear)
        bot.addWidget(b3)
        b4 = QPushButton("Close")
        b4.setObjectName("primary")
        b4.clicked.connect(self.accept)
        bot.addWidget(b4)
        lay.addLayout(bot)

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export edit report",
                                              os.path.join(os.path.expanduser("~"), "DJ AutoMix edit report.md"),
                                              "Markdown (*.md)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.md)
        import json
        with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=1, default=float)
        QMessageBox.information(self, APP_NAME, f"Saved:\n{path}\n(and the raw log as .json next to it)")

    def clear(self):
        if QMessageBox.question(self, APP_NAME, "Clear the edit log? The report starts over.") == QMessageBox.Yes:
            editlog.clear()
            self.accept()


# =============================================================== main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self.items = []          # [{path, analysis, status}]
        self.plan = None
        self.overrides = {}
        self.track_overrides = {}
        self.analyzer = None
        self.render_worker = None
        self.pending = []
        self.player = None
        self.live_queue = []     # dropped while the mix plays, still analyzing -> go in next
        self.live_added = set()  # songs added live that haven't started yet (later drops queue behind them)
        self._replan_timer = QTimer(self, singleShot=True, interval=250, timeout=self.replan)
        self._build_ui()
        self._init_player()
        QTimer.singleShot(1500, lambda: self.check_updates(silent=True))

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        root = QWidget()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(root, "🎧 Mix")
        try:
            from .remix_gui import RemixPanel
            self.remix = RemixPanel(self)
        except Exception as e:
            traceback.print_exc()
            self.remix = QLabel(f"Remix maker unavailable: {e}")
            self.remix.setAlignment(Qt.AlignCenter)
        self.tabs.addTab(self.remix, "🎛 Remix")
        self.tabs.currentChanged.connect(self._tab_changed)
        lay = QVBoxLayout(root)

        # toolbar row
        top = QHBoxLayout()
        title = QLabel(f"<b style='font-size:16px'>🎧 {APP_NAME}</b>  <span style='color:#7b8494'>drop songs anywhere in this window</span>")
        top.addWidget(title)
        top.addStretch()
        self.btn_add = QPushButton("Add Songs…")
        self.btn_add.clicked.connect(self.add_dialog)
        self.btn_update = QPushButton("⟳ Check for Updates")
        self.btn_update.clicked.connect(lambda: self.check_updates(False))
        self.btn_reset = QPushButton("↺ Reset")
        rm = QMenu(self)
        rm.addAction("Reset settings to defaults", self.reset_settings)
        rm.addAction("Clear transition overrides, moves && fades", self.reset_overrides)
        rm.addAction("Clear all my section / drop corrections", self.reset_edits)
        rm.addSeparator()
        rm.addAction("Clean up temporary files", self.clean_temp)
        rm.addAction("Clear analysis cache (songs get re-analyzed)", self.clear_analysis_cache)
        rm.addSeparator()
        rm.addAction("Reset everything", lambda: (self.reset_settings(), self.reset_overrides(), self.reset_edits()))
        self.btn_reset.setMenu(rm)
        self.btn_report = QPushButton("📊 Edit report")
        self.btn_report.setToolTip("See what you change by hand most often (before → after), so it can be automated")
        self.btn_report.clicked.connect(self.show_report)
        top.addWidget(self.btn_add)
        top.addWidget(self.btn_report)
        top.addWidget(self.btn_reset)
        top.addWidget(self.btn_update)
        lay.addLayout(top)

        split = QSplitter(Qt.Vertical)
        lay.addWidget(split, 1)

        upper = QWidget()
        ul = QHBoxLayout(upper)
        ul.setContentsMargins(0, 0, 0, 0)

        # track table
        left = QVBoxLayout()
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Mix #", "Title", "BPM", "Key", "Energy", "Length", "Sections", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.doubleClicked.connect(lambda _i: self.edit_selected())
        self.table.setToolTip("Double-click a song to fix its beat grid, sections or drop")
        left.addWidget(self.table, 1)
        tb = QHBoxLayout()
        for text, fn in (("▲ Up", lambda: self.move(-1)), ("▼ Down", lambda: self.move(1)),
                         ("Remove", self.remove_selected), ("Clear", self.clear_all),
                         ("✎ Edit sections / drop…", self.edit_selected)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            tb.addWidget(b)
        tb.addStretch()
        self.btn_review = QPushButton("⚠ Review drops")
        self.btn_review.setStyleSheet("QPushButton { background:#78350f; border-color:#b45309; }")
        self.btn_review.clicked.connect(self.review_drops)
        self.btn_review.hide()
        tb.addWidget(self.btn_review)
        left.addLayout(tb)
        lw = QWidget()
        lw.setLayout(left)
        ul.addWidget(lw, 3)

        # settings
        ul.addWidget(self._settings_panel(), 2)
        split.addWidget(upper)

        # timeline
        tlw = QWidget()
        tll = QVBoxLayout(tlw)
        tll.setContentsMargins(0, 0, 0, 0)
        legend = QHBoxLayout()
        legend.addWidget(QLabel("<b>Mix timeline</b> <span style='color:#7b8494'>(click to seek · drag a song to re-align · "
                                "drag corner handles to fade, right edge to trim · Shift = no snapping · Ctrl+wheel zoom)</span>"))
        legend.addStretch()
        for k in ("Intro", "Build", "Drop", "Breakdown", "Verse", "Outro"):
            legend.addWidget(QLabel(f"<span style='color:{SECTION_COLORS[k]}'>■</span> {k}"))
        tll.addLayout(legend)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek_to)
        self.timeline.snap_fn = lambda i, t, free: snap_targets(self.plan, i, t, free)
        self.timeline.moved.connect(self._song_moved)
        self.timeline.reset_position.connect(self._reset_position)
        self.timeline.fades_changed.connect(self._fades_changed)
        self.timeline.reset_fades.connect(self._reset_fades)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.timeline)
        self.scroll.setWidgetResizable(False)
        self.scroll.setMinimumHeight(self.timeline.minimumHeight() + 20)
        tll.addWidget(self.scroll)

        # transitions table
        self.ttable = QTableWidget(0, 6)
        self.ttable.setHorizontalHeaderLabels(["Time", "From → To", "Mix style", "Build-up / drop FX", "Tempo", "Notes"])
        self.ttable.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.ttable.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.ttable.verticalHeader().setVisible(False)
        self.ttable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tll.addWidget(self.ttable)
        split.addWidget(tlw)
        split.setSizes([380, 480])

        # visualizer
        self.vis = Visualizer()
        lay.addWidget(self.vis)
        self.vis_timer = QTimer(self, interval=33, timeout=self._vis_tick)
        self.vis_timer.start()

        # transport
        bot = QHBoxLayout()
        self.btn_preview = QPushButton("▶ Play mix")
        self.btn_preview.setObjectName("primary")
        self.btn_preview.setToolTip("Live playback: mixed on the fly from the playhead, no rendering wait. "
                                    "Click the timeline to jump; settings changes apply right away.")
        self.btn_preview.clicked.connect(self.toggle_play)
        self.btn_play = QPushButton("⏮ Prev transition")
        self.btn_play.clicked.connect(lambda: self.jump_transition(-1))
        self.btn_next = QPushButton("Next transition ⏭")
        self.btn_next.clicked.connect(lambda: self.jump_transition(1))
        self.btn_stop = QPushButton("■ Stop")
        self.btn_stop.clicked.connect(self.stop_play)
        self.live_state = QLabel("")
        self.live_state.setStyleSheet("color:#7b8494")
        self.btn_export = QPushButton("💾 Export Mix…")
        self.btn_export.setObjectName("primary")
        self.btn_export.clicked.connect(self.export)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel_render)
        self.btn_cancel.setEnabled(False)
        self.pos_label = QLabel("0:00 / 0:00")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(260)
        self.status = QLabel("Drop audio files or folders to begin.")
        for w in (self.btn_preview, self.btn_stop, self.btn_play, self.btn_next, self.pos_label, self.live_state):
            bot.addWidget(w)
        bot.addStretch()
        bot.addWidget(self.status)
        bot.addWidget(self.progress)
        bot.addWidget(self.btn_cancel)
        bot.addWidget(self.btn_export)
        lay.addLayout(bot)

    def _settings_panel(self):
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(0, 0, 0, 0)

        gb1 = QGroupBox("Order && Tempo")
        f1 = QFormLayout(gb1)
        self.c_order = QComboBox()
        self.c_order.addItem("Auto (harmonic + BPM + energy)", "auto")
        self.c_order.addItem("Keep my order", "keep")
        self.c_tempo = QComboBox()
        self.c_tempo.addItem("Follow the music", "follow")
        self.c_tempo.addItem("Lock to fixed BPM", "fixed")
        self.s_bpm = QDoubleSpinBox()
        self.s_bpm.setRange(60, 200)
        self.s_bpm.setValue(126)
        self.s_bpm.setDecimals(1)
        self.k_slide = QCheckBox("BPM sliding (glide into the next song's tempo)")
        self.k_slide.setChecked(True)
        self.c_slide = QComboBox()
        for lbl, v in (("over 8 bars", 8), ("over 16 bars", 16), ("over 32 bars", 32), ("over the whole track", 0)):
            self.c_slide.addItem(lbl, v)
        self.c_slide.setCurrentIndex(1)
        self.s_stretch = QSpinBox()
        self.s_stretch.setRange(1, 25)
        self.s_stretch.setValue(8)
        self.s_stretch.setSuffix(" %")
        self.k_keylock = QCheckBox("Keylock (keep pitch when tempo changes)")
        self.k_keylock.setChecked(True)
        self.c_key = QComboBox()
        for k, v in KEY_MODES.items():
            self.c_key.addItem(v, k)
        self.c_key.setCurrentIndex(self.c_key.findData("shift"))
        self.s_keymax = QSpinBox()
        self.s_keymax.setRange(1, 4)
        self.s_keymax.setValue(2)
        self.s_keymax.setSuffix(" semitones max")
        f1.addRow("Track order", self.c_order)
        f1.addRow("Tempo", self.c_tempo)
        f1.addRow("Fixed BPM", self.s_bpm)
        f1.addRow(self.k_slide)
        f1.addRow("Slide", self.c_slide)
        f1.addRow("Max tempo change", self.s_stretch)
        self.k_settle = QCheckBox("Back to each song's own tempo && key after the blend")
        self.k_settle.setChecked(True)
        self.k_settle.setToolTip("Songs are beat- and key-matched only while they overlap, then glide back to\n"
                                 "their native BPM and key (and from there slide toward the next song).")
        f1.addRow(self.k_settle)
        f1.addRow(self.k_keylock)
        self.k_level = QCheckBox("Level matching (even out song volumes)")
        self.k_level.setChecked(True)
        self.k_level.setToolTip("Sets each song to the same perceived loudness (LUFS) based on the part that's "
                                "actually played, with a limiter on the output")
        f1.addRow(self.k_level)
        f1.addRow("Key matching", self.c_key)
        f1.addRow("", self.s_keymax)

        gb2 = QGroupBox("Transitions")
        v2 = QVBoxLayout(gb2)
        ff = QFormLayout()
        self.c_feel = QComboBox()
        for k, v in FEELS.items():
            self.c_feel.addItem(v, k)
        self.c_feel.setCurrentIndex(self.c_feel.findData(Settings().transition_feel))
        self.c_drops = QComboBox()
        self.c_drops.addItem("One drop per song (short mix)", "one")
        self.c_drops.addItem("Full songs (every drop)", "all")
        self.c_droplen = QComboBox()
        for lbl, v in (("Whole drop (up to 64 bars)", 64), ("Up to 32 bars", 32), ("Up to 16 bars", 16),
                       ("Whole drop, however long", 0)):
            self.c_droplen.addItem(lbl, v)
        self.c_stems = QComboBox()
        for k in ("off", "dsp", "demucs"):
            self.c_stems.addItem(stem_mod.ENGINE_LABELS[k], k)
        self.c_stems.setCurrentIndex(1)
        self._stems_prev = 1
        self.btn_ai = QToolButton()
        self.btn_ai.setPopupMode(QToolButton.InstantPopup)
        self.btn_ai.setToolTip("AI stem separation add-on (Demucs)")
        self._refresh_ai_button()
        sh = QHBoxLayout()
        sh.setContentsMargins(0, 0, 0, 0)
        sh.addWidget(self.c_stems, 1)
        sh.addWidget(self.btn_ai)
        shw = QWidget()
        shw.setLayout(sh)
        ff.addRow("Feel", self.c_feel)
        ff.addRow("Songs", self.c_drops)
        ff.addRow("Drop length", self.c_droplen)
        ff.addRow("Stems", shw)
        v2.addLayout(ff)
        v2.addWidget(QLabel("<span style='color:#7b8494'>Mix styles auto picks from:</span>"))
        self.k_styles = {}
        for k, name in STYLES.items():
            cb = QCheckBox(name)
            cb.setChecked(True)
            cb.setToolTip(STYLE_HELP[k])
            self.k_styles[k] = cb
            v2.addWidget(cb)
        h = QHBoxLayout()
        h.addWidget(QLabel("Blend length"))
        self.c_len = QComboBox()
        for lbl, v in (("Auto (from intros, ≥30 s)", "auto"), ("16 bars", "16"), ("32 bars", "32"), ("64 bars", "64")):
            self.c_len.addItem(lbl, v)
        h.addWidget(self.c_len)
        v2.addLayout(h)

        gb3 = QGroupBox("Build-up && drop FX")
        v3 = QGridLayout(gb3)
        self.k_effects = QCheckBox("Use build-up && drop effects (risers, snare rolls, rewinds…)")
        self.k_effects.setChecked(True)
        v3.addWidget(self.k_effects, 0, 0, 1, 2)
        self.k_fx = {}
        for i, (k, name) in enumerate([(k, n) for k, n in FX.items() if k != "none"]):
            cb = QCheckBox(name)
            cb.setChecked(True)
            self.k_fx[k] = cb
            v3.addWidget(cb, 1 + i // 2, i % 2)
        r = 1 + (len(self.k_fx) + 1) // 2
        v3.addWidget(QLabel("How often"), r, 0)
        self.sl_fx = QSlider(Qt.Horizontal)
        self.sl_fx.setRange(0, 100)
        self.sl_fx.setValue(30)
        v3.addWidget(self.sl_fx, r, 1)
        v3.addWidget(QLabel("Variation seed"), r + 1, 0)
        sh = QHBoxLayout()
        self.s_seed = QSpinBox()
        self.s_seed.setRange(0, 99999)
        self.s_seed.setValue(7)
        dice = QToolButton()
        dice.setText("🎲 Reshuffle")
        dice.clicked.connect(lambda: self.s_seed.setValue((self.s_seed.value() * 7919 + 13) % 99999))
        sh.addWidget(self.s_seed)
        sh.addWidget(dice)
        w = QWidget()
        w.setLayout(sh)
        v3.addWidget(w, r + 1, 1)

        g.addWidget(gb1, 0, 0, 2, 1)
        g.addWidget(gb2, 0, 1)
        g.addWidget(gb3, 1, 1)

        self.c_stems.currentIndexChanged.connect(self._stems_changed)
        for wdg in [self.c_order, self.c_tempo, self.c_slide, self.c_len, self.c_key, self.c_feel,
                    self.c_drops, self.c_droplen]:
            wdg.currentIndexChanged.connect(self.settings_changed)
        for wdg in [self.s_bpm, self.s_stretch, self.s_seed, self.s_keymax]:
            wdg.valueChanged.connect(self.settings_changed)
        for wdg in [self.k_slide, self.k_settle, self.k_keylock, self.k_effects, self.k_level, *self.k_styles.values(), *self.k_fx.values()]:
            wdg.toggled.connect(self.settings_changed)
        self.sl_fx.valueChanged.connect(self.settings_changed)
        return box

    def settings(self):
        return Settings(
            order_mode=self.c_order.currentData(),
            tempo_mode=self.c_tempo.currentData(),
            fixed_bpm=self.s_bpm.value(),
            slide=self.k_slide.isChecked(),
            settle_native=self.k_settle.isChecked(),
            slide_bars=self.c_slide.currentData(),
            max_stretch=self.s_stretch.value() / 100.0,
            keylock=self.k_keylock.isChecked(),
            transition_bars=self.c_len.currentData(),
            styles={k for k, cb in self.k_styles.items() if cb.isChecked()} or {"blend"},
            fx={k for k, cb in self.k_fx.items() if cb.isChecked()},
            fx_chance=self.sl_fx.value() / 100.0,
            seed=self.s_seed.value(),
            transition_feel=self.c_feel.currentData(),
            effects=self.k_effects.isChecked(),
            drops_per_song=self.c_drops.currentData(),
            max_drop_bars=self.c_droplen.currentData(),
            level_match=self.k_level.isChecked(),
            stems=self.c_stems.currentData(),
            key_mode=self.c_key.currentData(),
            max_key_shift=self.s_keymax.value(),
            overrides=dict(self.overrides),
            track_overrides={k: dict(v) for k, v in self.track_overrides.items()},
        )

    def settings_changed(self, *_):
        self.s_bpm.setEnabled(self.c_tempo.currentData() == "fixed")
        self.c_slide.setEnabled(self.k_slide.isChecked())
        self.c_key.setEnabled(self.k_keylock.isChecked())
        self.c_droplen.setEnabled(self.c_drops.currentData() == "one")
        classic = self.c_feel.currentData() == "classic"
        self.k_effects.setEnabled(not classic)
        fx_on = self.k_effects.isChecked() and not classic
        for cb in self.k_fx.values():
            cb.setEnabled(fx_on)
        self.sl_fx.setEnabled(fx_on)
        for k, cb in self.k_styles.items():
            cb.setEnabled(not classic or k in ("blend", "build_blend", "fade"))
        self.s_keymax.setEnabled(self.k_keylock.isChecked() and self.c_key.currentData() != "off")
        self.k_settle.setEnabled(self.c_tempo.currentData() != "fixed")
        self._replan_timer.start()

    # ------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if self.tabs.currentWidget() is self.remix and hasattr(self.remix, "handle_drop"):
            self.remix.handle_drop(paths)
            return
        self.add_paths(paths)

    def add_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add songs", "",
                                                "Audio (" + " ".join("*" + x for x in sorted(AUDIO_EXT)) + ")")
        self.add_paths(files)

    def add_paths(self, paths):
        found = []
        for p in paths:
            if os.path.isdir(p):
                for r, _, fs in os.walk(p):
                    found += [os.path.join(r, f) for f in sorted(fs) if os.path.splitext(f)[1].lower() in AUDIO_EXT]
            elif os.path.splitext(p)[1].lower() in AUDIO_EXT:
                found.append(p)
        have = {os.path.abspath(it["path"]) for it in self.items}
        new = [os.path.abspath(p) for p in found if os.path.abspath(p) not in have]
        if not new:
            return
        live = self._live_active()
        for p in new:
            self.items.append({"path": p, "analysis": None, "status": "Queued → plays next" if live else "Queued"})
            if live:
                self.live_queue.append(p)
        if live:
            self.status.setText(f"Analyzing {len(new)} song(s); they'll mix in next without stopping the music.")
        self.refresh_table()
        self.pending += new
        self._start_analysis()

    def _start_analysis(self):
        if self.analyzer and self.analyzer.isRunning():
            return
        if not self.pending:
            return
        batch, self.pending = self.pending, []
        for it in self.items:
            if it["path"] in batch:
                it["status"] = "Analyzing… (plays next)" if it["path"] in self.live_queue else "Analyzing…"
        self.refresh_table()
        workers = max(1, min(len(batch), (os.cpu_count() or 2) - 1))
        if self._live_active():
            workers = 1          # leave CPU for the live mix so playback doesn't stutter
        self.analyzer = AnalyzeWorker(batch, workers)
        self.analyzer.result.connect(self._analyzed)
        self.analyzer.failed.connect(self._analysis_failed)
        self.analyzer.finished.connect(self._start_analysis)
        self.analyzer.start()
        self.status.setText(f"Analyzing {len(batch)} song(s): tempo, beat grid, key, sections…")

    def _item(self, path):
        return next((it for it in self.items if it["path"] == path), None)

    def _analyzed(self, path, res):
        it = self._item(path)
        if it:
            it["analysis"] = res
            it["status"] = "Ready"
        self.refresh_table()
        if path in self.live_queue:
            self.live_queue.remove(path)
            self._live_insert(path)
            return
        self._replan_timer.start()

    def _analysis_failed(self, path, err):
        if path in self.live_queue:
            self.live_queue.remove(path)
        it = self._item(path)
        if it:
            it["status"] = "Error: " + err[:80]
        self.refresh_table()

    # ------------------------------------------------------------ table
    def refresh_table(self):
        pos = {}
        if self.plan:
            for i, P in enumerate(self.plan["tracks"]):
                pos[P["track"]["path"]] = i + 1
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            a = it["analysis"]
            secs = ""
            if a:
                secs = " › ".join(f"{s['label']}({s['end_bar'] - s['start_bar']})" for s in a["sections"])
            status = it["status"]
            if a and status == "Ready":
                if a.get("drop_uncertain"):
                    status = "⚠ Check drop"
                elif a.get("drop_approved"):
                    status = "✓ Drop approved"
                elif a.get("edited"):
                    status = "✎ Edited"
            vals = [str(pos.get(it["path"], "")), a["title"] if a else os.path.basename(it["path"]),
                    f"{a['bpm']:.1f}" if a else "", f"{a['camelot']} ({a['key']})" if a else "",
                    f"{a['avg_energy'] * 10:.1f}" if a else "", fmt(a["duration"]) if a else "", secs, status]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 6:
                    item.setToolTip(secs)
                if c == 7 and status.startswith("⚠"):
                    item.setForeground(QColor("#f59e0b"))
                    item.setToolTip("Not sure where the drop is - double-click to approve or pick it")
                self.table.setItem(r, c, item)
        n_unsure = sum(1 for it in self.items if it["analysis"] and it["analysis"].get("drop_uncertain"))
        self.btn_review.setText(f"⚠ Review drops ({n_unsure})")
        self.btn_review.setVisible(n_unsure > 0)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)

    def move(self, d):
        r = self.table.currentRow()
        if r < 0 or not (0 <= r + d < len(self.items)):
            return
        self.items[r], self.items[r + d] = self.items[r + d], self.items[r]
        self.refresh_table()
        self.table.selectRow(r + d)
        if self.c_order.currentData() == "auto":
            self.c_order.setCurrentIndex(1)  # moving tracks implies manual order
        self._replan_timer.start()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.items[r]
        self.refresh_table()
        self._replan_timer.start()

    def clear_all(self):
        self.items = []
        self.live_queue = []
        self.live_added = set()
        self.plan = None
        self.overrides = {}
        self.track_overrides = {}
        self.refresh_table()
        self.timeline.set_plan(None)
        self.ttable.setRowCount(0)

    # ------------------------------------------------------------ edit report
    def show_report(self):
        ReportDialog(self).exec()

    # ------------------------------------------------------------ AI add-on
    def _refresh_ai_button(self):
        m = QMenu(self)
        if stem_mod.demucs_available():
            self.btn_ai.setText("AI ✓")
            m.addAction("AI add-on installed (Demucs)").setEnabled(False)
            m.addAction("Remove AI add-on…", self.remove_ai_addon)
        else:
            self.btn_ai.setText("AI ⬇")
            m.addAction("Download AI add-on (Demucs)…", lambda: self.install_ai_addon())
        self.btn_ai.setMenu(m)

    def _stems_changed(self, idx):
        if self.c_stems.currentData() == "demucs" and not stem_mod.demucs_available():
            self.c_stems.blockSignals(True)
            self.c_stems.setCurrentIndex(self._stems_prev)
            self.c_stems.blockSignals(False)
            self.install_ai_addon(then_select=True)
            return
        self._stems_prev = idx
        self.settings_changed()

    def install_ai_addon(self, then_select=False):
        if not updater.is_frozen():
            QMessageBox.information(self, APP_NAME, "Running from source: install it with\n\n"
                                    "pip install torch torchaudio demucs")
            return
        self.status.setText("Looking for the AI add-on…")
        QApplication.processEvents()
        try:
            info = updater.find_addon()
        except Exception as e:
            info = None
        if not info:
            QMessageBox.warning(self, APP_NAME, "Couldn't find the AI add-on for this version online.\n"
                                "Check your connection, or update DJ AutoMix first.")
            return
        mb = info["asset_size"] / 1e6
        if QMessageBox.question(
                self, APP_NAME,
                f"Download the AI stems add-on (Demucs, about {mb:.0f} MB)?\n\n"
                "It separates drums, bass, VOCALS and the rest much more cleanly, so vocals never "
                "clash in Stem Swaps and Build Blends. Rendering transitions takes longer.\n\n"
                "The AI model itself (~80 MB) downloads the first time it's used.") != QMessageBox.Yes:
            self.status.setText("")
            return
        self._ai_select = then_select
        self._ai = UpdateWorker(dict(info), dl_name="DJAutoMix_ai_addon.zip")
        self._ai.progress.connect(lambda f: (self.progress.setValue(int(f * 100)),
                                             self.status.setText(f"Downloading AI add-on… {int(f * 100)}%")))
        self._ai.downloaded.connect(self._ai_downloaded)
        self._ai.failed.connect(lambda e: QMessageBox.warning(self, APP_NAME, f"Download failed:\n{e}"))
        self._ai.start()

    def _ai_downloaded(self, zip_path):
        self.status.setText("Installing AI add-on…")
        QApplication.processEvents()
        try:
            stem_mod.install_addon(zip_path)
            os.remove(zip_path)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Couldn't install the AI add-on:\n{e}")
            return
        self._refresh_ai_button()
        if stem_mod.demucs_available():
            self.status.setText("AI add-on installed.")
            if getattr(self, "_ai_select", False):
                self.c_stems.setCurrentIndex(self.c_stems.findData("demucs"))
        else:
            QMessageBox.warning(self, APP_NAME, "The add-on installed but couldn't be loaded. Restart DJ AutoMix and try again.")

    def remove_ai_addon(self):
        if QMessageBox.question(self, APP_NAME, "Remove the AI add-on? Stems will use the normal built-in engine.") != QMessageBox.Yes:
            return
        if self.c_stems.currentData() == "demucs":
            self.c_stems.setCurrentIndex(self.c_stems.findData("dsp"))
        done = stem_mod.remove_addon()
        self._refresh_ai_button()
        self.status.setText("AI add-on removed." if done else "AI add-on will be fully removed after a restart.")

    # ------------------------------------------------------------ editing / review / reset
    def edit_selected(self):
        r = self.table.currentRow()
        if r < 0 or r >= len(self.items) or not self.items[r]["analysis"]:
            QMessageBox.information(self, APP_NAME, "Select an analyzed song first.")
            return
        self._open_editor(self.items[r]["path"])

    def _open_editor(self, path, review=None):
        from .editor import TrackEditor
        self.stop_play()
        dlg = TrackEditor(path, self, review=review)
        dlg.saved.connect(self._edited)
        return dlg.exec()

    def _edited(self, path, res):
        it = self._item(path)
        if it:
            it["analysis"] = res
        self.refresh_table()
        self._replan_timer.start()

    def review_drops(self):
        todo = [it["path"] for it in self.items if it["analysis"] and it["analysis"].get("drop_uncertain")]
        for k, p in enumerate(todo):
            res = self._open_editor(p, review=(k + 1, len(todo)))
            if res == QDialog.Rejected:
                break

    def reset_settings(self):
        widgets = [self.c_order, self.c_tempo, self.s_bpm, self.k_slide, self.k_settle, self.c_slide, self.s_stretch,
                   self.k_keylock, self.k_level, self.c_droplen, self.c_key, self.s_keymax, self.c_feel, self.c_drops, self.c_stems,
                   self.c_len, self.sl_fx, self.s_seed, self.k_effects, *self.k_styles.values(), *self.k_fx.values()]
        for w in widgets:
            w.blockSignals(True)
        d = Settings()
        self.c_order.setCurrentIndex(self.c_order.findData(d.order_mode))
        self.c_tempo.setCurrentIndex(self.c_tempo.findData(d.tempo_mode))
        self.s_bpm.setValue(d.fixed_bpm)
        self.k_slide.setChecked(d.slide)
        self.k_settle.setChecked(d.settle_native)
        self.c_slide.setCurrentIndex(self.c_slide.findData(d.slide_bars))
        self.s_stretch.setValue(int(round(d.max_stretch * 100)))
        self.k_keylock.setChecked(d.keylock)
        self.c_key.setCurrentIndex(self.c_key.findData(d.key_mode))
        self.s_keymax.setValue(d.max_key_shift)
        self.c_feel.setCurrentIndex(self.c_feel.findData(d.transition_feel))
        self.k_effects.setChecked(d.effects)
        self.c_drops.setCurrentIndex(self.c_drops.findData(d.drops_per_song))
        self.c_droplen.setCurrentIndex(self.c_droplen.findData(d.max_drop_bars))
        self.k_level.setChecked(d.level_match)
        self.c_stems.setCurrentIndex(self.c_stems.findData(d.stems))
        self.c_len.setCurrentIndex(self.c_len.findData(d.transition_bars))
        self.sl_fx.setValue(int(d.fx_chance * 100))
        self.s_seed.setValue(d.seed)
        for cb in [*self.k_styles.values(), *self.k_fx.values()]:
            cb.setChecked(True)
        for w in widgets:
            w.blockSignals(False)
        self.settings_changed()
        self.status.setText("Settings reset to defaults.")

    def clean_temp(self):
        from . import cleanup
        if self.render_worker and self.render_worker.isRunning():
            QMessageBox.information(self, APP_NAME, "Wait for the export to finish first.")
            return
        freed = cleanup.clean()
        self.status.setText(f"Cleaned up {freed / 1e6:.1f} MB of temporary files.")

    def clear_analysis_cache(self):
        from . import cleanup
        if QMessageBox.question(self, APP_NAME, "Clear the analysis cache? Songs are re-analyzed the next "
                                "time they're added (your corrections are kept).") != QMessageBox.Yes:
            return
        freed = cleanup.clean(analysis_cache=True)
        self.status.setText(f"Analysis cache cleared ({freed / 1e6:.1f} MB).")

    def reset_overrides(self):
        self.overrides = {}
        self.track_overrides = {}
        self._replan_timer.start()
        self.status.setText("Per-transition overrides cleared.")

    def reset_edits(self):
        if QMessageBox.question(self, APP_NAME, "Remove all your saved beat-grid, section and drop corrections?") != QMessageBox.Yes:
            return
        an.clear_edits(None)
        for it in self.items:
            if it["analysis"]:
                it["analysis"] = an.analyze_cached(it["path"])
        self.refresh_table()
        self._replan_timer.start()
        self.status.setText("All corrections cleared.")

    # ------------------------------------------------------------ planning
    def replan(self):
        ready = [it["analysis"] for it in self.items if it["analysis"]]
        if len(ready) < 2:
            self.plan = None
            self.timeline.set_plan(None)
            self.ttable.setRowCount(0)
            if ready:
                self.status.setText("Add at least one more song to build a mix.")
            return
        try:
            self.plan = build_plan(ready, self.settings())
        except Exception as e:
            traceback.print_exc()
            self.status.setText(f"Planning error: {e}")
            return
        self.timeline.set_plan(self.plan)
        if self.player:
            self.player.set_plan(self.plan, self.k_keylock.isChecked())
        self.timeline.fit(self.scroll.viewport().width())
        self.refresh_table()
        self.fill_transitions()
        n = len(self.plan["tracks"])
        self.status.setText(f"Mix plan: {n} songs, {fmt(self.plan['duration'])}. Press Play to listen live, Export when ready.")

    def fill_transitions(self):
        trs = self.plan["transitions"]
        self.ttable.setRowCount(len(trs))
        for r, t in enumerate(trs):
            key = (t["from_path"], t["to_path"])
            ov = self.overrides.get(key, {})
            self.ttable.setItem(r, 0, QTableWidgetItem(fmt(t["mix_anchor"])))
            self.ttable.setItem(r, 1, QTableWidgetItem(f"{t['from']}  →  {t['to']}"))
            cs = QComboBox()
            cs.addItem(f"Auto ({STYLES[t['style']]})", "auto")
            for k in t["allowed_styles"]:
                cs.addItem(STYLES[k], k)
            cs.setCurrentIndex(max(0, cs.findData(ov.get("style", "auto"))))
            cs.setToolTip(STYLE_HELP[t["style"]])
            cs.currentIndexChanged.connect(lambda _i, k=key, c=cs: self.set_override(k, "style", c.currentData()))
            self.ttable.setCellWidget(r, 2, cs)
            cf = QComboBox()
            cf.addItem(f"Auto ({FX[t['fx']]})", "auto")
            for k in t["allowed_fx"]:
                cf.addItem(FX[k], k)
            cf.setCurrentIndex(max(0, cf.findData(ov.get("fx", "auto"))))
            cf.currentIndexChanged.connect(lambda _i, k=key, c=cf: self.set_override(k, "fx", c.currentData()))
            self.ttable.setCellWidget(r, 3, cf)
            self.ttable.setItem(r, 4, QTableWidgetItem(f"{t['tempo']:.1f}" + (" (slide)" if t["slide"] else "")))
            note = "beatmatched" if t["beatmatched"] else "tempo jump (not beatmatched)"
            note += f" · A bar {t['a_bar'] + 1} → B bar {t['b_bar'] + 1}"
            if t.get("loop"):
                note += f" · intro looped {t['loop'][1]}×{t['loop'][0]} bars"
            if t.get("key_note"):
                note += f" · key: {t['key_note']}"
            if t.get("user_placed"):
                note = "📌 placed by you · " + note
            elif t.get("live_placed"):
                note = "➕ pushed later so it could join live · " + note
            self.ttable.setItem(r, 5, QTableWidgetItem(note))
        self.ttable.resizeColumnsToContents()
        self.ttable.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)

    def _track_of(self, path):
        it = self._item(path)
        return it["analysis"] if it else None

    def _song_moved(self, i, a_bar):
        t = self.plan["transitions"][i]
        try:
            A = self.plan["tracks"][i]["track"]
            editlog.log("timeline_drag", self.plan["tracks"][i + 1]["track"],
                        before={"a_bar": t["a_bar"], "where": editlog.describe_bar(A, t["a_bar"]),
                                "placed_by": "you" if t.get("user_placed") else "app"},
                        after={"a_bar": int(a_bar), "where": editlog.describe_bar(A, int(a_bar))},
                        style=STYLES.get(t["style"]), anchor=t.get("b_anchor_label"),
                        prev_track=editlog._track_ctx(A))
        except Exception as e:
            print("edit log:", e)
        key = (t["from_path"], t["to_path"])
        self.overrides.setdefault(key, {})["a_bar"] = int(a_bar)
        self.status.setText(f"Moved: {t['to']} now lines up at {t['from']} bar {a_bar + 1}. "
                            "Right-click it to go back to automatic.")
        self.replan()

    def _fades_changed(self, i, upd):
        P = self.plan["tracks"][i]
        path = P["track"]["path"]
        before = dict(self.track_overrides.get(path, {}))
        o = self.track_overrides.setdefault(path, {})
        for k, v in upd.items():
            if k != "end_bar" and not v:
                o.pop(k, None)
            else:
                o[k] = v
        try:
            tr = P["track"]
            auto_end = int(round((P.get("auto_play_to", P["play_to"]) - tr["bar_times"][0]) / (4 * tr["period"])))
            editlog.log("fade_edit", tr,
                        before={"fade_in_bars": before.get("fade_in_bars", 0), "fade_out_bars": before.get("fade_out_bars", 0),
                                "end_bar": before.get("end_bar"), "auto_end_bar": auto_end},
                        after=dict(upd),
                        position=("first" if i == 0 else "last" if i == len(self.plan["tracks"]) - 1 else "middle"))
        except Exception as e:
            print("edit log:", e)
        self.replan()

    def _reset_fades(self, i):
        self.track_overrides.pop(self.plan["tracks"][i]["track"]["path"], None)
        self.replan()

    def _reset_position(self, i):
        t = self.plan["transitions"][i]
        ov = self.overrides.get((t["from_path"], t["to_path"]), {})
        ov.pop("a_bar", None)
        self.replan()

    def set_override(self, key, field, value):
        try:
            t = next((x for x in (self.plan or {}).get("transitions", []) if (x["from_path"], x["to_path"]) == key), None)
            if t is not None and value != "auto" and value != t[field]:
                names = STYLES if field == "style" else FX
                editlog.log("override", t and self._track_of(t["to_path"]), field=field,
                            before=names.get(t[field], t[field]), after=names.get(value, value),
                            transition=f"{t['from']} → {t['to']}")
        except Exception as e:
            print("edit log:", e)
        ov = self.overrides.setdefault(key, {})
        if value == "auto":
            ov.pop(field, None)
        else:
            ov[field] = value
        if field == "style":
            ov.pop("fx", None)
        self._replan_timer.start()

    # ------------------------------------------------------------ live add (drop while playing)
    def _live_active(self):
        return bool(self.player and self.player.stream is not None and self.plan)

    def _live_insert(self, path):
        """A song dropped during playback finished analyzing: put it in as the next
        song without re-generating or interrupting what's playing."""
        it = self._item(path)
        if not (it and it["analysis"]):
            return
        if not self._live_active() or path in [P["track"]["path"] for P in self.plan["tracks"]]:
            self._replan_timer.start()
            return
        new = it["analysis"]
        for _ in range(3):
            old = self.plan
            F = self.player.frontier() + 0.25
            tracks = [P["track"] for P in old["tracks"]]
            try:
                res = splice.plan_insert(old, tracks, new, self.settings(), F,
                                         queued={p for p in self.live_added})
            except Exception as e:
                traceback.print_exc()
                res = None
            if res is None:
                break
            plan, j, added = res
            if self.player.splice_plan(plan, F):
                self.overrides.update({k: dict(v) for k, v in added.items()})
                self._adopt_live_plan(plan, path, j)
                return
            # playback rendered past F while we were planning: try again from the new frontier
        # no room left (the mix is ending): add it at the end and restart from the playhead
        self.items = [x for x in self.items if x["path"] != path] + [it]
        self._keep_order(self.plan)
        self.replan()
        self.status.setText(f"Added {new['title']} at the end of the mix (too close to the end to slide it in seamlessly).")

    def _keep_order(self, plan):
        """Make the song list follow the mix order and switch ordering to 'keep',
        so a later re-plan can't reshuffle what's already playing."""
        if plan:
            order = [P["track"]["path"] for P in plan["tracks"]]
            rank = {p: i for i, p in enumerate(order)}
            self.items.sort(key=lambda x: rank.get(x["path"], len(order)))
        if self.c_order.currentData() != "keep":
            self.c_order.blockSignals(True)
            self.c_order.setCurrentIndex(self.c_order.findData("keep"))
            self.c_order.blockSignals(False)

    def _adopt_live_plan(self, plan, path, j):
        self.plan = plan
        self._keep_order(plan)
        self.live_added.add(path)
        it = self._item(path)
        if it:
            it["status"] = "Ready"
        self.timeline.set_plan(plan)
        self.refresh_table()
        self.fill_transitions()
        A = plan["tracks"][j]["track"]["title"]
        t = plan["transitions"][j]
        self.status.setText(f"➕ {plan['tracks'][j + 1]['track']['title']} joins after {A} "
                            f"({STYLES[t['style']]}, starts mixing in at {fmt(t['mix_start'])}). "
                            f"Mix is now {fmt(plan['duration'])}.")

    # ------------------------------------------------------------ visualizer
    def _vis_tick(self):
        if not (self.player and self.player.stream is not None and self.plan):
            self.vis.feed(None, {"queued": len(self.live_queue)} if self.live_queue else None)
            return
        t = self.player.position()
        samples = self.player.audio_at(t) if self.player.playing else None
        plan = self.plan
        trs = plan["transitions"]
        i = sum(1 for x in trs if x["mix_anchor"] <= t)
        i = min(i, len(plan["tracks"]) - 1)
        P = plan["tracks"][i]
        tr = P["track"]
        info = {"now": tr["title"], "queued": len(self.live_queue)}
        for p in list(self.live_added):
            q = next((Q for Q in plan["tracks"] if Q["track"]["path"] == p), None)
            if q is None or splice.track_start(q) <= t:
                self.live_added.discard(p)        # it has started: later drops may go after it
        try:
            nat = float(P["tmap"].mix_to_nat(t))
            per = tr["period"]
            beats = (nat - tr["bar_times"][0]) / per
            info["beat_phase"] = beats % 1.0
            info["beat_in_bar"] = int(np.floor(beats)) % 4
            bar = time_to_bar(tr, nat)
            sec = next((x for x in tr["sections"] if x["start_bar"] <= bar < x["end_bar"]), None)
            if sec:
                info["section"] = sec["label"]
                info["color"] = SECTION_COLORS.get(sec["label"], "#3b82f6")
            info["bpm"] = P["eff_bpm"] * P["tmap"].speed_at(nat)
            info["key"] = tr.get("camelot")
        except Exception:
            pass
        if i < len(trs):
            info["next"] = trs[i]["to"]
            info["next_in"] = trs[i]["mix_start"] - t
        self.vis.feed(samples, info)

    # ------------------------------------------------------------ render / play
    def _init_player(self):
        try:
            from .live import LivePlayer
            self.player = LivePlayer(self, on_position=self._pos_changed, on_state=self._live_state)
        except Exception as e:
            self.player = None
            print("Audio playback unavailable:", e)

    def _live_state(self, st):
        if st == "playing":
            self.btn_preview.setText("⏸ Pause")
            txt = "▶ live"
            if self.plan and self.plan.get("stems") == "demucs":
                txt += " (fast stems while previewing; Export uses AI)"
            self.live_state.setText(txt)
        elif st == "buffering":
            self.live_state.setText("⏳ mixing…")
        elif st in ("paused", "stopped"):
            self.btn_preview.setText("▶ Play mix")
            self.live_state.setText("")
        elif st.startswith("error"):
            self.btn_preview.setText("▶ Play mix")
            self.live_state.setText("")
            QMessageBox.warning(self, APP_NAME, f"Live playback stopped:\n{st[6:]}")

    def _pos_changed(self, t):
        self.timeline.set_playhead(t)
        dur = self.plan["duration"] if self.plan else 0
        self.pos_label.setText(f"{fmt(t)} / {fmt(dur)}")
        x = self.timeline.x(t)
        sb = self.scroll.horizontalScrollBar()
        vw = self.scroll.viewport().width()
        if x < sb.value() or x > sb.value() + vw - 40:
            sb.setValue(int(x - vw * 0.2))

    def _start_render(self, path, on_done):
        if not self.plan:
            QMessageBox.information(self, APP_NAME, "Add at least two songs first.")
            return
        if self.render_worker and self.render_worker.isRunning():
            return
        self.render_worker = RenderWorker(self.plan, path, self.k_keylock.isChecked())
        self.render_worker.progress.connect(lambda f, m: (self.progress.setValue(int(f * 100)), self.status.setText(m)))
        self.render_worker.done.connect(on_done)
        self.render_worker.failed.connect(self._render_failed)
        self.render_worker.finished.connect(lambda: (self.btn_cancel.setEnabled(False), self._busy(False)))
        self._busy(True)
        self.btn_cancel.setEnabled(True)
        self.render_worker.start()

    def _busy(self, b):
        self.btn_export.setEnabled(not b)

    def _render_failed(self, msg):
        self.status.setText(f"Render failed: {msg}")
        if msg != "Cancelled":
            QMessageBox.warning(self, APP_NAME, f"Rendering failed:\n{msg}")

    def cancel_render(self):
        if self.render_worker:
            self.render_worker.cancel()

    def toggle_play(self):
        if not self.player:
            QMessageBox.information(self, APP_NAME, "No audio output device was found.")
            return
        if not self.plan:
            QMessageBox.information(self, APP_NAME, "Add at least two songs first.")
            return
        if self.player.playing:
            self.player.pause()
        elif self.player.sink is not None:
            self.player.resume()
        else:
            self.player.set_plan(self.plan, self.k_keylock.isChecked())
            self.player.play(self.timeline.playhead or 0.0)

    def stop_play(self):
        if self.player:
            self.player.stop()

    def seek_to(self, t):
        self.timeline.set_playhead(t)
        if self.plan:
            self.pos_label.setText(f"{fmt(t)} / {fmt(self.plan['duration'])}")
        if self.player:
            self.player.seek(t)

    def jump_transition(self, d):
        if not self.plan or not self.plan["transitions"]:
            return
        now = self.player.position() if (self.player and self.player.sink) else (self.timeline.playhead or 0.0)
        starts = [max(0.0, t["mix_start"] - 8.0) for t in self.plan["transitions"]]
        if d > 0:
            nxt = [x for x in starts if x > now + 1.0]
            t = nxt[0] if nxt else starts[-1]
        else:
            prv = [x for x in starts if x < now - 3.0]
            t = prv[-1] if prv else 0.0
        if self.player and not self.player.playing:
            self.seek_to(t)
            self.toggle_play()
        else:
            self.seek_to(t)

    def export(self):
        if not self.plan:
            QMessageBox.information(self, APP_NAME, "Add at least two songs first.")
            return
        filters = "MP3 (*.mp3);;WAV (*.wav);;FLAC (*.flac)" if renderer.mp3_supported() else "WAV (*.wav);;FLAC (*.flac)"
        path, flt = QFileDialog.getSaveFileName(self, "Export mix", os.path.join(os.path.expanduser("~"), "DJ AutoMix.mp3"), filters)
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += "." + flt.split("*.")[1].rstrip(")")
        self._start_render(path, self._exported)

    def _log_export(self):
        try:
            cur, d = self.settings(), Settings()
            diff = {}
            for k in vars(d):
                if k == "overrides":
                    continue
                a, b = getattr(cur, k), getattr(d, k)
                if a != b:
                    diff[k] = sorted(a) if isinstance(a, set) else a
            editlog.log("export", None, before=None, after=diff,
                        songs=len(self.plan["tracks"]), minutes=round(self.plan["duration"] / 60, 1),
                        overrides=sum(len(v) for v in self.overrides.values()),
                        styles=[t["label"] for t in self.plan["transitions"]])
        except Exception as e:
            print("edit log:", e)

    def _exported(self, path):
        self._log_export()
        self.status.setText(f"Exported {os.path.basename(path)} (+ tracklist and .cue)")
        QMessageBox.information(self, APP_NAME, f"Mix exported:\n{path}\n\nA tracklist (.txt) and CUE sheet were saved next to it.")

    # ------------------------------------------------------------ updates
    def check_updates(self, silent=False):
        self.btn_update.setEnabled(False)
        self._upd = UpdateWorker()
        self._upd.checked.connect(lambda info: self._update_info(info, silent))
        self._upd.failed.connect(lambda e: (None if silent else QMessageBox.warning(self, APP_NAME, f"Update check failed:\n{e}")))
        self._upd.finished.connect(lambda: self.btn_update.setEnabled(True))
        self._upd.start()

    def _update_info(self, info, silent):
        if not info["available"]:
            self.btn_update.setText("⟳ Check for Updates")
            if not silent:
                QMessageBox.information(self, APP_NAME, f"You're up to date (version {info['current']}).")
            return
        self.btn_update.setText(f"⬆ Update to {info['latest']}")
        if silent:
            return
        notes = info["notes"][:800]
        if not updater.is_frozen() or os.name != "nt" or not info["asset_url"]:
            if QMessageBox.question(self, APP_NAME, f"Version {info['latest']} is available (you have {info['current']}).\n\n{notes}\n\nOpen the download page?") == QMessageBox.Yes:
                webbrowser.open(info["url"])
            return
        if QMessageBox.question(self, APP_NAME, f"Version {info['latest']} is available (you have {info['current']}).\n\n{notes}\n\nDownload and install now? The app will restart.") != QMessageBox.Yes:
            return
        self._dl = UpdateWorker(info)
        self._dl.progress.connect(lambda f: (self.progress.setValue(int(f * 100)), self.status.setText("Downloading update…")))
        self._dl.downloaded.connect(self._install_update)
        self._dl.failed.connect(lambda e: QMessageBox.warning(self, APP_NAME, f"Download failed:\n{e}"))
        self._dl.start()

    def _install_update(self, zip_path):
        self.status.setText("Installing update - DJ AutoMix will restart…")
        try:
            updater.install_and_restart(zip_path)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Install failed:\n{e}")
            return
        # leave immediately: background threads / worker processes must not keep us alive
        if self.analyzer:
            self.analyzer.stop()
        if self.render_worker:
            self.render_worker.cancel()
        if self.player:
            self.player.stop()
        QApplication.processEvents()
        os._exit(0)

    def _tab_changed(self, _i):
        # one thing plays at a time
        if self.player and self.player.playing:
            self.player.pause()
        rp = getattr(self.remix, "player", None)
        if rp and rp.playing:
            rp.pause()

    def closeEvent(self, e):
        if hasattr(self.remix, "shutdown"):
            self.remix.shutdown()
        if self.player:
            self.player.stop()
        if self.analyzer:
            self.analyzer.stop()
        if self.render_worker:
            self.render_worker.cancel()
        super().closeEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.plan:
            self.timeline.fit(self.scroll.viewport().width())


def setup_ffmpeg():
    """Make a bundled ffmpeg visible to audioread (m4a/aac decoding) if none is installed."""
    import shutil
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        d = os.path.join(os.path.expanduser("~"), ".djautomix_cache", "bin")
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not os.path.exists(dst):
            shutil.copy2(exe, dst)
            os.chmod(dst, 0o755)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def main():
    setup_ffmpeg()
    try:  # silently remove stale temp files left by earlier runs / older versions
        from . import cleanup
        cleanup.clean(min_age_s=600)
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_QSS)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.add_paths(sys.argv[1:])
    sys.exit(app.exec())
