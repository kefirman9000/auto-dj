"""
Live visualizer strip: spectrum bars that follow the mix, tinted by the
section that's playing (Drop = red, Build = amber, ...), a glow that pulses
on the beat, and now / next song readouts.
"""
import math
import time

import numpy as np
from PySide6.QtCore import Qt, QRectF, QTimer
from PySide6.QtGui import QColor, QPainter, QLinearGradient, QRadialGradient, QFont, QBrush, QPen
from PySide6.QtWidgets import QWidget

from .dsp import SR

N_FFT = 2048
N_BANDS = 56


def _band_edges():
    f = np.geomspace(35.0, 16000.0, N_BANDS + 1)
    b = np.clip(np.round(f / (SR / N_FFT)).astype(int), 1, N_FFT // 2)
    for i in range(1, len(b)):            # every band gets at least one bin
        b[i] = max(b[i], b[i - 1] + 1)
    return b


class Visualizer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(96)
        self.setMaximumHeight(130)
        self.edges = _band_edges()
        self.win = np.hanning(N_FFT).astype(np.float32)
        self.level = np.zeros(N_BANDS, np.float32)
        self.peak = np.zeros(N_BANDS, np.float32)
        self.rms = 0.0
        self.color = QColor("#3b82f6")
        self._target = QColor("#3b82f6")
        self.info = None              # dict(now, section, bpm, next, next_in, beat_phase, bar_in_phrase)
        self.active = False
        self.t0 = time.time()
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.update)
        self.timer.start()

    # ------------------------------------------------------------ feeding
    def feed(self, samples, info):
        """samples: mono float array (or None); info: dict or None."""
        self.info = info
        self.active = samples is not None
        if info and info.get("color"):
            self._target = QColor(info["color"])
        if samples is None or len(samples) < N_FFT:
            self.level *= 0.85
            self.rms *= 0.85
            return
        x = samples[:N_FFT] * self.win
        mag = np.abs(np.fft.rfft(x))
        e = self.edges
        bands = np.array([mag[e[i]:e[i + 1]].mean() for i in range(N_BANDS)], np.float32)
        # tilt so highs aren't always tiny, then to 0..1 over a 54 dB range
        tilt = np.linspace(0, 9, N_BANDS)
        db = 20 * np.log10(bands + 1e-7) + tilt
        v = np.clip((db + 6) / 54.0, 0, 1)
        self.level = np.where(v > self.level, 0.55 * v + 0.45 * self.level, self.level * 0.86)
        self.peak = np.maximum(self.peak - 0.012, self.level)
        self.rms = 0.7 * self.rms + 0.3 * float(np.sqrt(np.mean(samples ** 2)))

    def clear(self):
        self.info = None
        self.active = False

    # ------------------------------------------------------------ painting
    def _mix_color(self):
        c, t = self.color, self._target
        k = 0.12
        self.color = QColor(int(c.red() + (t.red() - c.red()) * k), int(c.green() + (t.green() - c.green()) * k),
                            int(c.blue() + (t.blue() - c.blue()) * k))
        return self.color

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        col = self._mix_color()
        info = self.info or {}
        if not self.active:
            self.level *= 0.9
            self.peak = np.maximum(self.peak - 0.01, 0)

        # background + beat glow
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0, QColor("#101217"))
        bg.setColorAt(1, QColor("#191c23"))
        p.fillRect(self.rect(), bg)
        phase = info.get("beat_phase")
        if self.active and phase is not None:
            pulse = (1 - phase) ** 3
            down = info.get("beat_in_bar", 1) == 0
            g = QRadialGradient(w * 0.5, h * 1.05, w * 0.55)
            gc = QColor(col)
            gc.setAlpha(int((70 if down else 40) * pulse + 10 * min(1.0, self.rms * 4)))
            g.setColorAt(0, gc)
            gc2 = QColor(col)
            gc2.setAlpha(0)
            g.setColorAt(1, gc2)
            p.fillRect(self.rect(), QBrush(g))

        # bars (centre area), mirrored reflection below a baseline
        left_pad, right_pad = 230, 230
        if w < 760:
            left_pad = right_pad = 12
        bx0, bx1 = left_pad, w - right_pad
        base = h * 0.74
        span = base - 10
        n = N_BANDS
        bw = (bx1 - bx0) / n
        idle = not self.active and not self.level.any()
        tt = time.time() - self.t0
        light = QColor(col).lighter(160)
        for i in range(n):
            v = float(self.level[i])
            if idle:
                v = 0.04 + 0.03 * (1 + math.sin(tt * 1.6 + i * 0.35)) * 0.5
            bh = max(2.0, v * span)
            x = bx0 + i * bw + 1
            r = QRectF(x, base - bh, max(1.0, bw - 2), bh)
            gr = QLinearGradient(0, base - span, 0, base)
            gr.setColorAt(0, light)
            gr.setColorAt(1, col)
            p.fillRect(r, QBrush(gr))
            refl = QColor(col)
            refl.setAlpha(55)
            p.fillRect(QRectF(x, base + 2, max(1.0, bw - 2), bh * 0.28), refl)
            pk = float(self.peak[i])
            if pk > 0.03 and not idle:
                pc = QColor("#ffffff")
                pc.setAlpha(170)
                p.fillRect(QRectF(x, base - pk * span - 3, max(1.0, bw - 2), 2), pc)

        # beat dots (4 per bar) along the bottom
        if self.active and phase is not None:
            bib = info.get("beat_in_bar", 0)
            for k in range(4):
                c = QColor(col) if k == bib else QColor("#2b3039")
                if k == bib:
                    c = c.lighter(130)
                p.setBrush(c)
                p.setPen(Qt.NoPen)
                p.drawEllipse(QRectF(w / 2 - 30 + k * 16, h - 12, 8, 8))

        # text readouts
        if w >= 760:
            p.setPen(QColor("#7b8494"))
            f = QFont(self.font())
            f.setPointSizeF(8.5)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(14, 10, left_pad - 20, 16), Qt.AlignLeft, "NOW PLAYING" if self.active else "DJ AUTOMIX")
            p.drawText(QRectF(w - right_pad + 6, 10, right_pad - 20, 16), Qt.AlignRight, "UP NEXT")
            f2 = QFont(self.font())
            f2.setPointSizeF(11.5)
            f2.setBold(True)
            p.setFont(f2)
            p.setPen(QColor("#e6e6e6"))
            now = info.get("now") or ("Drop songs to start the mix" if not self.active else "")
            fm = p.fontMetrics()
            p.drawText(QRectF(14, 28, left_pad - 20, 22), Qt.AlignLeft, fm.elidedText(now, Qt.ElideRight, left_pad - 24))
            nxt = info.get("next") or "—"
            p.drawText(QRectF(w - right_pad + 6, 28, right_pad - 20, 22), Qt.AlignRight,
                       fm.elidedText(nxt, Qt.ElideRight, right_pad - 24))
            f3 = QFont(self.font())
            f3.setPointSizeF(9.5)
            p.setFont(f3)
            sub = []
            if info.get("section"):
                sub.append(info["section"])
            if info.get("bpm"):
                sub.append(f"{info['bpm']:.1f} BPM")
            if info.get("key"):
                sub.append(info["key"])
            if sub:
                p.setPen(QColor(col).lighter(140))
                p.drawText(QRectF(14, 52, left_pad - 20, 18), Qt.AlignLeft, "  ·  ".join(sub))
            if info.get("next_in") is not None and info.get("next"):
                s = max(0, int(info["next_in"]))
                p.setPen(QColor("#9aa4b2"))
                p.drawText(QRectF(w - right_pad + 6, 52, right_pad - 20, 18), Qt.AlignRight,
                           f"mixing in {s // 60}:{s % 60:02d}" if s > 0 else "mixing in now")
            if info.get("queued"):
                p.setPen(QColor("#22c55e"))
                p.drawText(QRectF(w - right_pad + 6, 72, right_pad - 20, 18), Qt.AlignRight,
                           f"+ {info['queued']} queued (analyzing)")
        p.end()
