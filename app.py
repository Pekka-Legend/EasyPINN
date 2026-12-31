import re
import sys
import json
import csv
import os
import tempfile
import time
from pathlib import Path
import hashlib

from PySide6.QtCore import QProcess, Qt, QTimer, QObject, QSizeF, QRectF, QPointF, QUrl
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest, QNetworkReply
from PySide6.QtGui import (QAction, QKeySequence, QPainter, QFont, QColor, QTextCharFormat, QTextCursor, QTextFormat, QPyTextObject, QFontMetricsF, QPen, QIcon)
from PySide6.QtWidgets import (
    QMainWindow, QApplication, QWidget, QPushButton, QVBoxLayout, QLabel,
    QStackedWidget, QHBoxLayout, QComboBox, QCheckBox, QSlider, QFileDialog,
    QTextEdit, QMessageBox, QScrollArea, QGroupBox, QSizePolicy,
    QTableWidget, QTableWidgetItem, QHeaderView, QSplitter,
    QAbstractItemView, QLineEdit, QDialog, QDialogButtonBox, QSpinBox,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from help_drawer import HelpDrawer
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

APP_VERSION = "1.0.3"

def get_engine_path():
    if getattr(sys, "frozen", False):
        app_dir = Path(sys.executable).resolve().parent
    else:
        app_dir = Path(__file__).resolve().parent

    exe_name = "engine.exe" if sys.platform == "win32" else "engine"

    return app_dir / exe_name

def get_resource_path(filename):
    if getattr(sys, "frozen", False):
        base_path = Path(sys._MEIPASS)
    else:
        base_path = Path(__file__).resolve().parent

    return base_path / filename

PHYSICS_SECTIONS = [
    ("CONSTANTS:", 75, "g = 9.81"),
    ("INPUTS:", 55, "t : [0, 3]"),
    ("OUTPUTS:", 55, "x(t)\ny(t)"),
    ("VECTOR_FIELDS:", 55, "u(x, y)"),
    ("DIFFERENTIAL_EQUATIONS:", 140, "d2x/dt2 = x"),
    ("BOUNDARY_CONDITIONS:", 95, "theta(0) = 2.0\ndtheta/dt(0) = 0"),
    ("DATA:", 95, "theta(0) = 2.0\ndtheta/dt(0) = 0"),
    ("SUBNETWORKS:", 65, "D(u) : [0, 1]"),
    ("NETWORK_VARIABLES:", 135, "Points_Per_Batch = 2048\nEpochs = 5000\nNeurons_Per_Layer = 64\nHidden_Layers = 3\nomega0 = 3\nActivation_Mode = 2\n# Subnetwork_Hidden_Layers = 2\n# Subnetwork_Neurons_Per_Layer = 32\n# Subnetwork_Activation_Mode = 2"),
]

class Matrix():
    def __init__(self, data, rows, cols):
        self.data = data
        self.rows = rows
        self.cols = cols
    def getRow(self, index):
        list = []
        for i in range(self.cols):
            list.append(self.data[i + index * self.cols])
        return list
    def getCol(self, index):
        list = []
        for i in range(self.rows):
            list.append(self.data[index + i * self.cols])
        return list
    def print(self):
        index = 0
        for i in range(self.rows):
            rowStr = ""
            for j in range(self.cols):
                rowStr += str(self.data[index])
                index += 1
            print(rowStr)
    def size(self):
        return len(self.data)
    def getCols(self):
        return self.cols
    def getRows(self):
        return self.rows

class MathText():
    def __init__(self):
        self.replacements = {

            #math symbols
            "gradient": "∇",
            "nabla": "∇",
            "del": "∇",
            "laplacian": "∇²",
            "lap": "∇²",
            "divergence": "∇·",
            "div": "∇·",
            "curl": "∇×",
            "partial": "∂",

            #Greek Letters
            "alpha": "α",
            "beta": "β",
            "gamma": "γ",
            "delta": "δ",
            "epsilon": "ε",
            "theta": "θ",
            "lambda": "λ",
            "mu": "μ",
            "pi": "π",
            "rho": "ρ",
            "sigma": "σ",
            "phi": "φ",
            "omega": "ω",

            "Delta": "Δ",
            "Gamma": "Γ",
            "Lambda": "Λ",
            "Sigma": "Σ",
            "Phi": "Φ",
            "Omega": "Ω",

            #Conditionals
            "!=": "≠",
            "<=": "≤",
            ">=": "≥",
        }
        self.operator_replacements = {
            "*": "⋅",
        }
        self.delimiters = set(" \n()[]:,+-*/=^") | set(self.operator_replacements.values())
        self.numbers = {
            "0": 0,
            "1": 1,
            "2": 2,
            "3": 3,
            "4": 4,
            "5": 5,
            "6": 6,
            "7": 7,
            "8": 8,
            "9": 9,
        }

        self.reverse_replacements = {v: k for k, v in self.replacements.items()}
        self.reverse_replacements.update({v: k for k, v in self.operator_replacements.items()})
        self.reverse_replacements["∇"] = "gradient"
        self.reverse_replacements["∇²"] = "laplacian"
        self.reverse_replacements["∇·"] = "divergence"
        self.reverse_replacements["∂"] = "d"

    def convertToMath(self, text):
        token = ""
        output = ""
        prevChar = ""

        for char in text:
            is_deriv_d = char == "d" and prevChar in (" ", "/", "\n")
            if char in self.delimiters or is_deriv_d or char in self.numbers:
                output += self.replacements.get(token, token)
                output += self.operator_replacements.get(char, char)
                token = ""
            else:
                token += char
            prevChar = char

        output += self.replacements.get(token, token)
        return output
    def convertToPlain(self, text):
        output = text
        # Sort by symbol length descending so multi-char symbols (∇², ∇·, ∇×) replace before ∇
        for symbol, keyword in sorted(self.reverse_replacements.items(), key=lambda x: len(x[0]), reverse=True):
            output = output.replace(symbol, keyword)
        return output


SUP_TAG_PROP = QTextFormat.UserProperty + 1
DERIV_RAW_PROP = QTextFormat.UserProperty + 2
DERIV_PARTIAL_PROP = QTextFormat.UserProperty + 3
DERIV_OBJECT_TYPE = QTextFormat.UserObject + 1

_IDENT_RE = r"(?:[^\W\d_]|_)\w*"
_IDENT_NG_RE = r"(?:[^\W\d_]|_)\w*?"
_DERIV_RE = re.compile(rf"d(\d*)({_IDENT_RE})/(d\w+)")

def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "(":
            depth += 1
        elif text[idx] == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_denominator(den_raw: str, expected_order: str = ""):
    """Parses 'dt2' -> [('t', '2')], 'dxdy' -> [('x', ''), ('y', '')], 'dx1' -> [('x1', '')]."""
    if not expected_order:
        chunks = re.findall(rf"d({_IDENT_RE})(?=d|$)", den_raw)
        if chunks and "".join(f"d{v}" for v in chunks) == den_raw:
            return [(v, "") for v in chunks]
        return [(den_raw.lstrip("d"), "")]

    # Single-variable higher-order derivative (also handles digit-suffixed vars like d2u/dx12)
    if (
        den_raw.startswith("d")
        and den_raw.count("d") == 1
        and den_raw.endswith(expected_order)
        and len(den_raw) > 1 + len(expected_order)
    ):
        return [(den_raw[1 : -len(expected_order)], expected_order)]

    chunks = re.findall(rf"d({_IDENT_NG_RE})(\d*)(?=d|$)", den_raw)
    if chunks and "".join(f"d{v}{o}" for v, o in chunks) == den_raw:
        return [(f"{v}{o}", "") if o == "1" else (v, o) for v, o in chunks]

    m = re.match(rf"^d({_IDENT_NG_RE})(\d*)$", den_raw)
    if m:
        var, var_order = m.group(1), m.group(2)
        return [(f"{var}{var_order}", "")] if var_order == "1" else [(var, var_order)]
    return [(den_raw.lstrip("d"), "")]


class DerivativeTextObject(QPyTextObject):
    def __init__(self, math_converter, editor):
        super().__init__(editor)
        self.mathText = math_converter
        self.editor = editor

    def _build_runs(self, raw_deriv: str, is_partial: bool):
        """Returns (num_runs, den_runs) where each run is (text, is_sup)."""
        m = _DERIV_RE.match(raw_deriv)
        if not m:
            return [(raw_deriv, False)], []

        order, dep_raw, den_raw = m.group(1), m.group(2), m.group(3)
        sym = "∂" if is_partial else "d"
        dep_disp = self.mathText.convertToMath(dep_raw)

        num_runs = [(sym, False)]
        if order:
            num_runs.append((order, True))
        num_runs.append((dep_disp, False))

        den_runs = []
        for var_raw, var_order in _split_denominator(den_raw, order):
            den_runs.append((sym, False))
            den_runs.append((self.mathText.convertToMath(var_raw), False))
            if var_order:
                den_runs.append((var_order, True))

        return num_runs, den_runs

    def _fonts(self, fmt: QTextFormat):
        base_font = fmt.toCharFormat().font()
        frac_font = QFont(base_font)
        frac_font.setPointSizeF(max(7.0, base_font.pointSizeF() * 0.82))
        sup_font = QFont(base_font)
        sup_font.setPointSizeF(max(5.5, base_font.pointSizeF() * 0.62))
        return frac_font, sup_font

    def _measure_runs(self, runs, fm_main: QFontMetricsF, fm_sup: QFontMetricsF) -> float:
        return sum(
            (fm_sup if is_sup else fm_main).horizontalAdvance(txt)
            for txt, is_sup in runs
        )

    def intrinsicSize(self, doc, posInDocument: int, fmt: QTextFormat) -> QSizeF:
        char_fmt = fmt.toCharFormat()
        raw_deriv = char_fmt.property(DERIV_RAW_PROP) or ""
        is_partial = bool(char_fmt.property(DERIV_PARTIAL_PROP))

        num_runs, den_runs = self._build_runs(raw_deriv, is_partial)
        frac_font, sup_font = self._fonts(fmt)
        fm_main = QFontMetricsF(frac_font)
        fm_sup = QFontMetricsF(sup_font)

        width = max(
            self._measure_runs(num_runs, fm_main, fm_sup),
            self._measure_runs(den_runs, fm_main, fm_sup),
        ) + 6.0
        row_h = fm_main.height() + 2.0
        height = (row_h * 2.0) + 3.0
        return QSizeF(width, height)

    def drawObject(self, painter: QPainter, rect: QRectF, doc, posInDocument: int, fmt: QTextFormat):
        char_fmt = fmt.toCharFormat()
        raw_deriv = char_fmt.property(DERIV_RAW_PROP) or ""
        is_partial = bool(char_fmt.property(DERIV_PARTIAL_PROP))

        num_runs, den_runs = self._build_runs(raw_deriv, is_partial)
        frac_font, sup_font = self._fonts(fmt)
        fm_main = QFontMetricsF(frac_font)
        fm_sup = QFontMetricsF(sup_font)

        if char_fmt.hasProperty(QTextFormat.ForegroundBrush):
            text_color = char_fmt.foreground().color()
        else:
            text_color = self.editor.palette().text().color()

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        pen = QPen(text_color)
        pen.setWidthF(1.1)
        painter.setPen(pen)

        mid_y = rect.center().y()

        # Draw horizontal fraction bar
        painter.drawLine(
            QPointF(rect.left() + 2.0, mid_y),
            QPointF(rect.right() - 2.0, mid_y),
        )

        # Draw centered numerator above bar
        num_w = self._measure_runs(num_runs, fm_main, fm_sup)
        x = rect.left() + (rect.width() - num_w) / 2.0
        num_baseline = mid_y - 2.0 - fm_main.descent()
        for txt, is_sup in num_runs:
            painter.setFont(sup_font if is_sup else frac_font)
            y = num_baseline - (fm_main.ascent() * 0.32 if is_sup else 0.0)
            painter.drawText(QPointF(x, y), txt)
            x += (fm_sup if is_sup else fm_main).horizontalAdvance(txt)

        # Draw centered denominator below bar
        den_w = self._measure_runs(den_runs, fm_main, fm_sup)
        x = rect.left() + (rect.width() - den_w) / 2.0
        den_baseline = mid_y + 2.0 + fm_main.ascent()
        for txt, is_sup in den_runs:
            painter.setFont(sup_font if is_sup else frac_font)
            y = den_baseline - (fm_main.ascent() * 0.32 if is_sup else 0.0)
            painter.drawText(QPointF(x, y), txt)
            x += (fm_sup if is_sup else fm_main).horizontalAdvance(txt)

        painter.restore()


class MathTextEdit(QTextEdit):
    def __init__(self, mathConverter, minHeight=70, placeholder="", fontSize=12, parent=None):
        super().__init__(parent)
        self.mathText = mathConverter
        self.setAcceptRichText(False)
        self._in_undo_redo = False
        self._last_redo_steps = 0
        self._partial_resolver = None

        # Keep strong reference so PySide6 does not garbage-collect the layout handler
        self._deriv_handler = DerivativeTextObject(self.mathText, self)
        self.document().documentLayout().registerHandler(DERIV_OBJECT_TYPE, self._deriv_handler)

        font = self.font()
        font.setPointSize(fontSize)
        font.setBold(False)
        self.setFont(font)

        self._placeholder = self.mathText.convertToMath(placeholder)

        lineCount = max(1, placeholder.count("\n") + 1)
        lineHeight = self.fontMetrics().lineSpacing()
        margins = self.contentsMargins().top() + self.contentsMargins().bottom() + 14
        placeholderHeight = (lineCount * lineHeight) + margins

        self.setMinimumHeight(max(minHeight, placeholderHeight))
        self.textChanged.connect(lambda: self._applyMathFormatting(is_live_typing=True))

        self._skip_next_format = False

    def setPartialResolver(self, resolver_fn):
        """Sets callable(dep_var_name) -> bool returning True if derivative should use ∂."""
        self._partial_resolver = resolver_fn

    def _is_partial_derivative(self, dep_var: str) -> bool:
        if self._partial_resolver is not None:
            return bool(self._partial_resolver(dep_var))
        return False

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.toPlainText() and self._placeholder:
            painter = QPainter(self.viewport())
            painter.setFont(self.font())
            painter.setPen(QColor(135, 135, 135))
            rect = self.viewport().rect().adjusted(6, 4, -6, -4)
            painter.drawText(rect, Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, self._placeholder)
            painter.end()

    def _normal_format(self) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setFont(self.font())
        fmt.setVerticalAlignment(QTextCharFormat.AlignNormal)
        return fmt

    def _sup_format(self, tag: str = None) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setFont(self.font())
        fmt.setVerticalAlignment(QTextCharFormat.AlignSuperScript)
        if tag is not None:
            fmt.setProperty(SUP_TAG_PROP, tag)
        return fmt

    def _deriv_format(self, raw_deriv: str, is_partial: bool) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setFont(self.font())
        fmt.setVerticalAlignment(QTextCharFormat.AlignMiddle)
        fmt.setObjectType(DERIV_OBJECT_TYPE)
        fmt.setProperty(DERIV_RAW_PROP, raw_deriv)
        fmt.setProperty(DERIV_PARTIAL_PROP, is_partial)
        return fmt

    def undo(self):
        self._in_undo_redo = True
        try:
            super().undo()
        finally:
            self._last_redo_steps = self.document().availableRedoSteps()
            self._in_undo_redo = False

    def redo(self):
        self._in_undo_redo = True
        try:
            super().redo()
        finally:
            self._last_redo_steps = self.document().availableRedoSteps()
            self._in_undo_redo = False

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Undo):
            self.undo()
            return
        if event.matches(QKeySequence.Redo):
            self.redo()
            return

        if event.key() == Qt.Key_Backspace:
            cursor = self.textCursor()
            if not cursor.hasSelection() and cursor.position() > 0:
                probe = QTextCursor(cursor)
                probe.setPosition(cursor.position() - 1)
                probe.setPosition(cursor.position(), QTextCursor.KeepAnchor)
                if probe.selectedText() == "\ufffc":
                    raw_deriv = probe.charFormat().property(DERIV_RAW_PROP)
                    if raw_deriv:
                        self.blockSignals(True)
                        probe.beginEditBlock()
                        probe.insertText(raw_deriv, self._normal_format())
                        probe.endEditBlock()
                        self.setTextCursor(probe)
                        self.setCurrentCharFormat(self._normal_format())
                        self._last_redo_steps = self.document().availableRedoSteps()
                        self._skip_next_format = True
                        self.blockSignals(False)
                        self.textChanged.emit()
                        return

        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            super().keyPressEvent(event)
            normal_fmt = self._normal_format()
            cursor = self.textCursor()
            cursor.setCharFormat(normal_fmt)
            cursor.setBlockCharFormat(normal_fmt)
            self.setTextCursor(cursor)
            self.setCurrentCharFormat(normal_fmt)
            return

        super().keyPressEvent(event)

    def _convert_with_map(self, raw_seg: str):
        token = ""
        output = ""
        prev_char = ""
        raw_to_disp = [0] * (len(raw_seg) + 1)
        token_start_idx = 0

        for idx, char in enumerate(raw_seg):
            is_deriv_d = char == "d" and prev_char in (" ", "/", "\n")
            if char in self.mathText.delimiters or is_deriv_d or char in self.mathText.numbers:
                if token:
                    rep = self.mathText.replacements.get(token, token)
                    base = len(output)
                    for k in range(token_start_idx, idx):
                        rel = min(k - token_start_idx, len(rep))
                        raw_to_disp[k] = base + rel
                    output += rep
                    token = ""
                raw_to_disp[idx] = len(output)
                output += self.mathText.operator_replacements.get(char, char)
                token_start_idx = idx + 1
            else:
                if not token:
                    token_start_idx = idx
                raw_to_disp[idx] = len(output) + len(token)
                token += char
            prev_char = char

        if token:
            rep = self.mathText.replacements.get(token, token)
            base = len(output)
            for k in range(token_start_idx, len(raw_seg)):
                rel = min(k - token_start_idx, len(rep))
                raw_to_disp[k] = base + rel
            output += rep

        raw_to_disp[len(raw_seg)] = len(output)
        return output, raw_to_disp

    def _document_to_raw(self, stop_at_doc_pos=None) -> str:
        raw_out = ""
        cur_tag = None

        block = self.document().begin()
        while block.isValid():
            if block.position() > 0:
                if cur_tag is not None:
                    if cur_tag.startswith(("exp:", "pow_p:")):
                        raw_out += ")"
                    cur_tag = None

                if stop_at_doc_pos is not None and block.position() > stop_at_doc_pos:
                    break
                raw_out += "\n"

            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                frag_start = frag.position()
                frag_text = frag.text()
                fmt = frag.charFormat()

                if stop_at_doc_pos is not None:
                    if frag_start >= stop_at_doc_pos:
                        return raw_out
                    if frag_start + len(frag_text) > stop_at_doc_pos:
                        frag_text = frag_text[: stop_at_doc_pos - frag_start]

                tag = fmt.property(SUP_TAG_PROP)
                if tag != cur_tag:
                    if cur_tag is not None and cur_tag.startswith(("exp:", "pow_p:")):
                        raw_out += ")"
                    if tag is not None:
                        if tag.startswith("exp:"):
                            raw_out = (raw_out[:-1] + "exp(") if raw_out.endswith("e") else (raw_out + "exp(")
                        elif tag.startswith("pow:"):
                            raw_out += "^"
                        elif tag.startswith("pow_p:"):
                            raw_out += "^("
                    cur_tag = tag

                if "\ufffc" in frag_text:
                    raw_deriv = fmt.property(DERIV_RAW_PROP) or ""
                    for ch in frag_text:
                        raw_out += raw_deriv if ch == "\ufffc" else ch
                else:
                    raw_out += frag_text

                it += 1

            block = block.next()

        if stop_at_doc_pos is None and cur_tag is not None:
            if cur_tag.startswith(("exp:", "pow_p:")):
                raw_out += ")"

        return raw_out

    def _get_document_tagged_chars(self):
        tagged = []
        block = self.document().begin()
        while block.isValid():
            if block.position() > 0:
                tagged.append(("\n", None, None, None))
            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                fmt = frag.charFormat()
                tag = fmt.property(SUP_TAG_PROP)
                deriv_raw = fmt.property(DERIV_RAW_PROP)
                deriv_part = fmt.property(DERIV_PARTIAL_PROP)
                for ch in frag.text():
                    if ch == "\ufffc":
                        tagged.append((ch, None, deriv_raw, deriv_part))
                    else:
                        tagged.append((ch, tag, None, None))
                it += 1
            block = block.next()
        return tagged

    def _parse_spans(self, text: str, is_live_typing: bool = False):
        """Returns list of (display_text, tag, deriv_info, raw_start, raw_end, raw_to_disp)."""
        spans = []
        plain_buf = ""
        plain_start = 0
        i = 0
        n = len(text)
        counter = 0

        def flush_plain(end_idx: int):
            nonlocal plain_buf, plain_start
            if plain_buf:
                converted, rmap = self._convert_with_map(plain_buf)
                spans.append((converted, None, None, plain_start, end_idx, rmap))
                plain_buf = ""

        while i < n:
            # 1. Match derivative tokens like d2x/dt2, dtheta/dt, dV/dx, d2u/dxdy
            if (
                text[i] == "d"
                and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
            ):
                m = _DERIV_RE.match(text, i)
                if m:
                    order, dep_raw, den_raw = m.group(1), m.group(2), m.group(3)
                    den_order = sum(int(o) if o else 1 for _, o in _split_denominator(den_raw, order))
                    has_complete_order = bool(order) and den_order == int(order)
                    if m.end() < n or not is_live_typing or has_complete_order:
                        flush_plain(i)
                        raw_deriv = self.mathText.convertToPlain(m.group(0))
                        is_partial = self._is_partial_derivative(
                            self.mathText.convertToPlain(dep_raw)
                        )
                        raw_len = m.end() - i
                        rmap = [0] * raw_len + [1]
                        spans.append(("\ufffc", None, (raw_deriv, is_partial), i, m.end(), rmap))
                        i = m.end()
                        plain_start = i
                        continue

            # 2. Match single-line non-empty exp(...) with balanced parentheses
            if (
                text.startswith("exp(", i)
                and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
            ):
                close_idx = _find_matching_paren(text, i + 3)
                if close_idx > i + 4 and "\n" not in text[i:close_idx]:
                    flush_plain(i)
                    counter += 1
                    tag = f"exp:{counter}"
                    spans.append(("e", None, None, i, i + 4, [0, 0, 0, 0, 1]))
                    inner_text, inner_map = self._convert_with_map(text[i + 4 : close_idx])
                    inner_map.append(len(inner_text))
                    spans.append((inner_text, tag, None, i + 4, close_idx + 1, inner_map))
                    i = close_idx + 1
                    plain_start = i
                    continue

            # 3. Match single-line ^(...) or ^token
            if text[i] == "^" and i + 1 < n and text[i + 1] != "\n":
                if text[i + 1] == "(":
                    close_idx = _find_matching_paren(text, i + 1)
                    if close_idx > i + 2 and "\n" not in text[i:close_idx]:
                        flush_plain(i)
                        counter += 1
                        tag = f"pow_p:{counter}"
                        inner_text, inner_map = self._convert_with_map(text[i + 2 : close_idx])
                        full_map = [0, 0] + inner_map + [len(inner_text)]
                        spans.append((inner_text, tag, None, i, close_idx + 1, full_map))
                        i = close_idx + 1
                        plain_start = i
                        continue
                else:
                    j = i + 1
                    if text[j] in "+-" and j + 1 < n and text[j + 1].isalnum():
                        j += 1
                    while j < n and (text[j].isalnum() or text[j] == "."):
                        j += 1

                    if j > i + 1 and (j < n or not is_live_typing):
                        flush_plain(i)
                        counter += 1
                        tag = f"pow:{counter}"
                        token, tok_map = self._convert_with_map(text[i + 1 : j])
                        full_map = [0] + tok_map
                        spans.append((token, tag, None, i, j, full_map))
                        i = j
                        plain_start = i
                        continue

            if not plain_buf:
                plain_start = i
            plain_buf += text[i]
            i += 1

        flush_plain(n)
        return spans

    def _format_for_item(self, tag, deriv_info, normal_fmt: QTextCharFormat) -> QTextCharFormat:
        if deriv_info is not None:
            return self._deriv_format(deriv_info[0], deriv_info[1])
        if tag is not None:
            return self._sup_format(tag)
        return normal_fmt

    def _render_raw_text(self, raw_text: str, is_live_typing: bool = False, raw_cursor_pos=None, preserve_undo: bool = True):
        spans = self._parse_spans(raw_text, is_live_typing=is_live_typing)
        normal_fmt = self._normal_format()

        new_doc_cursor_pos = None
        active_typing_fmt = normal_fmt
        current_doc_pos = 0
        new_tagged = []

        for disp_text, tag, deriv_info, r_start, r_end, rmap in spans:
            span_doc_start = current_doc_pos
            span_doc_end = current_doc_pos + len(disp_text)

            if raw_cursor_pos is not None and new_doc_cursor_pos is None:
                if raw_cursor_pos <= r_start:
                    new_doc_cursor_pos = span_doc_start
                elif raw_cursor_pos <= r_end:
                    rel_raw = min(raw_cursor_pos - r_start, len(rmap) - 1)
                    new_doc_cursor_pos = span_doc_start + rmap[rel_raw]

            if (
                tag is not None
                and new_doc_cursor_pos is not None
                and span_doc_start < new_doc_cursor_pos < span_doc_end
            ):
                active_typing_fmt = self._sup_format(tag)

            for ch in disp_text:
                if deriv_info is not None:
                    new_tagged.append((ch, None, deriv_info[0], deriv_info[1]))
                else:
                    new_tagged.append((ch, tag, None, None))

            current_doc_pos = span_doc_end

        if raw_cursor_pos is not None and new_doc_cursor_pos is None:
            new_doc_cursor_pos = current_doc_pos

        if not preserve_undo:
            self.blockSignals(True)
            self.setUndoRedoEnabled(False)
            self.clear()

            cursor = self.textCursor()
            cursor.beginEditBlock()
            cursor.setCharFormat(normal_fmt)
            cursor.setBlockCharFormat(normal_fmt)
            for disp_text, tag, deriv_info, _, _, _ in spans:
                cursor.insertText(disp_text, self._format_for_item(tag, deriv_info, normal_fmt))
            cursor.endEditBlock()

            blk = self.document().begin()
            while blk.isValid():
                blk_cursor = QTextCursor(blk)
                blk_cursor.setBlockCharFormat(normal_fmt)
                blk = blk.next()

            if raw_cursor_pos is not None:
                cursor.setPosition(min(raw_cursor_pos, current_doc_pos))
            else:
                cursor.movePosition(QTextCursor.Start)
            self.setTextCursor(cursor)

            self.setUndoRedoEnabled(True)
            self._last_redo_steps = 0
            self.setCurrentCharFormat(normal_fmt)
            self.blockSignals(False)
            self.document().markContentsDirty(0, self.document().characterCount())
            self.viewport().update()
            return

        old_tagged = self._get_document_tagged_chars()
        if old_tagged == new_tagged:
            self.setCurrentCharFormat(active_typing_fmt)
            return

        prefix_len = 0
        min_len = min(len(old_tagged), len(new_tagged))
        while prefix_len < min_len and old_tagged[prefix_len] == new_tagged[prefix_len]:
            prefix_len += 1

        suffix_len = 0
        max_suffix = min_len - prefix_len
        while (
            suffix_len < max_suffix
            and old_tagged[len(old_tagged) - 1 - suffix_len] == new_tagged[len(new_tagged) - 1 - suffix_len]
        ):
            suffix_len += 1

        old_end = len(old_tagged) - suffix_len
        new_end = len(new_tagged) - suffix_len

        self.blockSignals(True)
        cursor = self.textCursor()
        cursor.joinPreviousEditBlock()

        cursor.setPosition(prefix_len)
        cursor.setPosition(old_end, QTextCursor.KeepAnchor)

        slice_items = new_tagged[prefix_len:new_end]
        if not slice_items:
            cursor.removeSelectedText()
        else:
            def item_fmt(item):
                _, tag, d_raw, d_part = item
                if d_raw is not None:
                    return self._deriv_format(d_raw, d_part)
                return self._sup_format(tag) if tag is not None else normal_fmt

            run_text = slice_items[0][0]
            run_key = slice_items[0][1:]
            run_fmt = item_fmt(slice_items[0])

            for item in slice_items[1:]:
                if item[1:] == run_key and item[0] != "\ufffc":
                    run_text += item[0]
                else:
                    cursor.insertText(run_text, run_fmt)
                    run_text = item[0]
                    run_key = item[1:]
                    run_fmt = item_fmt(item)
            cursor.insertText(run_text, run_fmt)

        blk = self.document().begin()
        while blk.isValid():
            if blk.charFormat().property(SUP_TAG_PROP) is not None:
                blk_cursor = QTextCursor(blk)
                blk_cursor.setBlockCharFormat(normal_fmt)
            blk = blk.next()

        cursor.endEditBlock()

        if new_doc_cursor_pos is not None:
            cursor.setPosition(min(new_doc_cursor_pos, current_doc_pos))
        else:
            cursor.movePosition(QTextCursor.Start)
        self.setTextCursor(cursor)

        self._last_redo_steps = self.document().availableRedoSteps()
        self.setCurrentCharFormat(active_typing_fmt)
        self.blockSignals(False)

    def _applyMathFormatting(self, is_live_typing=True):
        if self._skip_next_format:
            self._skip_next_format = False
            return
        cur_redo = self.document().availableRedoSteps()
        if self._in_undo_redo or cur_redo != self._last_redo_steps:
            self._last_redo_steps = cur_redo
            return
        self._last_redo_steps = cur_redo

        doc_pos = self.textCursor().position()
        raw_cursor_pos = len(self._document_to_raw(stop_at_doc_pos=doc_pos))
        raw_text = self._document_to_raw()
        self._render_raw_text(
            raw_text,
            is_live_typing=is_live_typing,
            raw_cursor_pos=raw_cursor_pos,
            preserve_undo=True,
        )

    def refreshFormatting(self):
        """Re-evaluates derivative symbols (d vs ∂) without altering undo history."""
        doc_pos = self.textCursor().position()
        raw_cursor_pos = len(self._document_to_raw(stop_at_doc_pos=doc_pos))
        raw_text = self._document_to_raw()
        self._render_raw_text(
            raw_text,
            is_live_typing=False,
            raw_cursor_pos=raw_cursor_pos,
            preserve_undo=False,
        )

    def toPlainPhysics(self):
        raw_text = self._document_to_raw()
        return self.mathText.convertToPlain(raw_text).strip()

    def setFromPhysics(self, rawText):
        self._render_raw_text(rawText.strip(), is_live_typing=False, preserve_undo=False)


def _quote_csv_field(name: str) -> str:
    if any(ch in name for ch in (',', '"', '|')) or "->" in name:
        return '"' + name.replace('"', '""') + '"'
    return name


def _unquote_csv_field(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('""', '"')
    return s


def _split_outside_quotes(text: str, delim: str) -> list[str]:
    parts, cur, in_quotes = [], [], False
    i = 0
    while i < len(text):
        c = text[i]
        if c == '"':
            if in_quotes and i + 1 < len(text) and text[i + 1] == '"':
                cur.append('""')
                i += 2
                continue
            in_quotes = not in_quotes
            cur.append(c)
        elif c == delim and not in_quotes:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def _find_outside_quotes(text: str, needle: str) -> int:
    in_quotes = False
    i = 0
    n = len(needle)
    while i + n <= len(text):
        c = text[i]
        if c == '"':
            if in_quotes and i + 1 < len(text) and text[i + 1] == '"':
                i += 2
                continue
            in_quotes = not in_quotes
        elif not in_quotes and text[i : i + n] == needle:
            return i
        i += 1
    return -1


class CsvImportDialog(QDialog):
    def __init__(self, csv_path: str, inputs: list[str], outputs: list[str],
                 existing_mapping=None, existing_max_rows: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Map CSV Columns — {os.path.basename(csv_path)}")
        self.resize(680, 500)
        self.inputs = inputs
        self.outputs = outputs
        self.headers = []
        self.sample_rows = []

        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            raw_headers = next(reader, [])
            self.headers = [h.strip() for h in raw_headers]
            for _ in range(5):
                row = next(reader, None)
                if row is None:
                    break
                if any(cell.strip() for cell in row):
                    self.sample_rows.append(row)

        if not self.headers:
            raise ValueError("Selected CSV file has no header row.")

        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Preview (first 5 rows):"))
        preview = QTableWidget(len(self.sample_rows), len(self.headers))
        preview.setHorizontalHeaderLabels(self.headers)
        preview.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for r, row in enumerate(self.sample_rows):
            for c in range(len(self.headers)):
                val = row[c] if c < len(row) else ""
                preview.setItem(r, c, QTableWidgetItem(val))
        preview.setMaximumHeight(160)
        layout.addWidget(preview)

        target_choices = ["(Ignore)"] + list(inputs) + list(outputs)
        for out_name in outputs:
            for in_name in inputs:
                target_choices.append(f"d{out_name}/d{in_name}")
                target_choices.append(f"d2{out_name}/d{in_name}2")

        layout.addWidget(QLabel("Column mapping:"))
        self.map_table = QTableWidget(len(self.headers), 2)
        self.map_table.setHorizontalHeaderLabels(["CSV Column", "Physics Target"])
        self.map_table.verticalHeader().setVisible(False)
        hdr = self.map_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)

        self.combos = []
        choice_set = set(target_choices)
        for r, col_name in enumerate(self.headers):
            item = QTableWidgetItem(col_name)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.map_table.setItem(r, 0, item)

            combo = QComboBox()
            combo.addItems(target_choices)
            if existing_mapping and col_name in existing_mapping:
                target = existing_mapping[col_name]
                if target not in choice_set:
                    combo.addItem(target)
                    choice_set.add(target)
                combo.setCurrentText(target)
            elif existing_mapping is None and col_name in choice_set:
                combo.setCurrentText(col_name)
            self.combos.append(combo)
            self.map_table.setCellWidget(r, 1, combo)
        layout.addWidget(self.map_table, 1)

        opts_row = QHBoxLayout()
        opts_row.addWidget(QLabel("Max rows per target (0 = all):"))
        self.max_rows_spin = QSpinBox()
        self.max_rows_spin.setRange(0, 1_000_000)
        self.max_rows_spin.setValue(existing_max_rows)
        opts_row.addWidget(self.max_rows_spin)
        opts_row.addStretch()
        layout.addLayout(opts_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _validate_and_accept(self):
        mapping = self.get_mapping()
        mapped_targets = list(mapping.values())

        missing_inputs = [inp for inp in self.inputs if inp not in mapped_targets]
        if missing_inputs:
            QMessageBox.warning(
                self, "Missing Input Mapping",
                f"Map a CSV column to every declared input: {', '.join(missing_inputs)}",
            )
            return

        if len(set(t for t in mapped_targets if t in self.inputs)) != sum(1 for t in mapped_targets if t in self.inputs):
            QMessageBox.warning(self, "Duplicate Input", "Each input variable can only be mapped once.")
            return

        targets = [t for t in mapped_targets if t not in self.inputs]
        if not targets:
            QMessageBox.warning(self, "Missing Target", "Map at least one output or derivative column.")
            return

        self.accept()

    def get_mapping(self) -> dict[str, str]:
        result = {}
        for col_name, combo in zip(self.headers, self.combos):
            choice = combo.currentText().strip()
            if choice and choice != "(Ignore)":
                result[col_name] = choice
        return result

    def get_max_rows(self) -> int:
        return self.max_rows_spin.value()

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowIcon(QIcon(str(get_resource_path("pinn.ico"))))

        self.epochData = []
        self.boundaryLossData = []
        self.physicsLossData = []
        self.rarStartEpoch = None
        self.rarMarkerLine = None

        self.mat = Matrix([], 0, 0)
        self.graphMetadata = None
        self.mainMat = Matrix([], 0, 0)
        self.mainGraphMetadata = None
        self.subnetworkGraphs = {}
        self.rawSubnetworkGraphs = []
        self.csvDatasets = []

        self.setWindowTitle("EasyPINN")
        self._lastAxisGridArgs = None
        self._resizeGridTimer = QTimer(self)
        self._resizeGridTimer.setSingleShot(True)
        self._resizeGridTimer.setInterval(100)
        self._resizeGridTimer.timeout.connect(self._reapplyAxisGridOnResize)
        self.resize(980, 700)

        self.selectedPhysicsFile = None
        self.physicsSource = ""
        self._modelPhysicsSource = None
        self.modelData = None
        self.selectPhysicsButton = QPushButton("Load .physics File")
        self.selectPhysicsButton.clicked.connect(self.selectPhysicsFile)
        self.physicsFileLabel = QLabel("File: none")

        self.loadProjectButton = QPushButton("Load Project")
        self.loadProjectButton.clicked.connect(self.loadProject)

        self.saveProjectButton = QPushButton("Save Project")
        self.saveProjectButton.setEnabled(False)
        self.saveProjectButton.clicked.connect(self.saveProject)

        self.mathText = MathText()
        self.isModified = False
        self.savePhysicsButton = QPushButton("Save .physics")
        self.savePhysicsButton.clicked.connect(self.savePhysicsFile)
        self.savePhysicsAsButton = QPushButton("Save As...")
        self.savePhysicsAsButton.clicked.connect(self.savePhysicsFileAs)

        self.sectionEditors = {}
        self.editorScroll = QScrollArea()
        self.editorScroll.setWidgetResizable(True)

        self._errorFilePattern = re.compile(
            r"^(LEXER|PARSER|RUNTIME|UNKNOWN)\s+ERROR\s+\(Line\s+(\d+)\)\s+-\s+(.*)$"
        )
        self.errorEntries = []
        self.errorBuffer = ""
        self._userStoppedTraining = False
        self._runHadError = False
        self.errorWidget = QWidget()
        errorLayout = QVBoxLayout(self.errorWidget)
        errorLayout.setContentsMargins(0, 0, 0, 0)
        errorLayout.setSpacing(6)

        errorToolbar = QHBoxLayout()
        self.errorFilterCombo = QComboBox()
        self.errorFilterCombo.addItem("All Sources", "all")
        self.errorFilterCombo.addItem("Error File (Lexer / Parser / Runtime)", "error_file")
        self.errorFilterCombo.addItem("C++ / Process", "cpp")
        self.errorFilterCombo.currentIndexChanged.connect(self._refreshErrorTable)

        self.clearOnRunCheckBox = QCheckBox("Clear on Run")
        self.clearOnRunCheckBox.setChecked(True)

        self.jumpToLineButton = QPushButton("Jump to Line")
        self.jumpToLineButton.setEnabled(False)
        self.jumpToLineButton.clicked.connect(self._jumpToSelectedErrorLine)

        self.clearErrorsButton = QPushButton("Clear")
        self.clearErrorsButton.clicked.connect(self.clearErrors)

        self.errorSummaryLabel = QLabel("0 errors")

        errorToolbar.addWidget(QLabel("Source:"))
        errorToolbar.addWidget(self.errorFilterCombo)
        errorToolbar.addWidget(self.clearOnRunCheckBox)
        errorToolbar.addStretch()
        errorToolbar.addWidget(self.errorSummaryLabel)
        errorToolbar.addWidget(self.jumpToLineButton)
        errorToolbar.addWidget(self.clearErrorsButton)

        self.errorTable = QTableWidget(0, 4)
        self.errorTable.setHorizontalHeaderLabels(["Origin", "Type", "Line", "Message"])
        self.errorTable.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.errorTable.setSelectionMode(QAbstractItemView.SingleSelection)
        self.errorTable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.errorTable.verticalHeader().setVisible(False)
        header = self.errorTable.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        self.errorTable.itemSelectionChanged.connect(self._onErrorSelectionChanged)
        self.errorTable.cellDoubleClicked.connect(lambda _r, _c: self._jumpToSelectedErrorLine())

        self.errorDetailBox = QTextEdit()
        self.errorDetailBox.setReadOnly(True)
        self.errorDetailBox.setPlaceholderText("Select an error above to view full details...")

        errorSplitter = QSplitter(Qt.Vertical)
        errorSplitter.addWidget(self.errorTable)
        errorSplitter.addWidget(self.errorDetailBox)
        errorSplitter.setStretchFactor(0, 3)
        errorSplitter.setStretchFactor(1, 2)

        errorLayout.addLayout(errorToolbar)
        errorLayout.addWidget(errorSplitter)

        editorContainer = QWidget()
        editorLayout = QVBoxLayout(editorContainer)
        editorLayout.setSpacing(8)

        for header, height, placeholder in PHYSICS_SECTIONS:
            group = QGroupBox(header.rstrip(":"))
            groupFont = group.font()
            groupFont.setPointSize(10)
            groupFont.setBold(True)
            group.setFont(groupFont)

            groupLayout = QVBoxLayout(group)
            groupLayout.setContentsMargins(6, 8, 6, 6)

            topBar = QHBoxLayout()
            topBar.addStretch()
            helpBtn = QPushButton("?")
            helpBtn.setFixedSize(22, 22)
            helpBtn.setToolTip(f"Show syntax help for {header.rstrip(':')}")
            helpBtn.clicked.connect(lambda _=False, h=header: self.openHelpForSection(h))
            topBar.addWidget(helpBtn)
            groupLayout.addLayout(topBar)

            box = MathTextEdit(self.mathText, minHeight=height, placeholder=placeholder, fontSize=12)
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
            box.textChanged.connect(self.onEditorTextChanged)
            groupLayout.addWidget(box)

            editorLayout.addWidget(group)
            self.sectionEditors[header] = box


        self.csvGroup = QGroupBox("CSV_DATA")
        csvGroupFont = self.csvGroup.font()
        csvGroupFont.setPointSize(10)
        csvGroupFont.setBold(True)
        self.csvGroup.setFont(csvGroupFont)
        csvLayout = QVBoxLayout(self.csvGroup)
        csvLayout.setContentsMargins(6, 8, 6, 6)

        csvBtnRow = QHBoxLayout()
        self.importCsvButton = QPushButton("Import CSV...")
        self.importCsvButton.clicked.connect(self.importCsvDataset)
        self.editCsvButton = QPushButton("Edit Mapping")
        self.editCsvButton.clicked.connect(self.editSelectedCsvDataset)
        self.removeCsvButton = QPushButton("Remove")
        self.removeCsvButton.clicked.connect(self.removeSelectedCsvDataset)
        csvBtnRow.addWidget(self.importCsvButton)
        csvBtnRow.addWidget(self.editCsvButton)
        csvBtnRow.addWidget(self.removeCsvButton)
        csvBtnRow.addStretch()
        csvLayout.addLayout(csvBtnRow)

        self.csvTable = QTableWidget(0, 4)
        self.csvTable.setHorizontalHeaderLabels(["File", "Column Mapping", "Max Rows", "Status"])
        self.csvTable.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.csvTable.setSelectionMode(QAbstractItemView.SingleSelection)
        self.csvTable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.csvTable.verticalHeader().setVisible(False)
        csvHdr = self.csvTable.horizontalHeader()
        csvHdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        csvHdr.setSectionResizeMode(1, QHeaderView.Stretch)
        csvHdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        csvHdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.csvTable.setMinimumHeight(110)
        self.csvTable.cellDoubleClicked.connect(lambda _r, _c: self.editSelectedCsvDataset())
        csvLayout.addWidget(self.csvTable)

        editorLayout.addWidget(self.csvGroup)
        editorLayout.addStretch()
        self.editorScroll.setWidget(editorContainer)
        self.helpDrawer = HelpDrawer(self)
        self.helpDrawer.hide()
        self.helpDrawer.insertExampleRequested.connect(self.insertSyntaxExample)
        self.helpDrawer.closeRequested.connect(lambda: self.toggleHelpDrawer(False))

        self.physicsEditorSplitter = QSplitter(Qt.Horizontal)
        self.physicsEditorSplitter.addWidget(self.editorScroll)
        self.physicsEditorSplitter.addWidget(self.helpDrawer)
        self.physicsEditorSplitter.setStretchFactor(0, 3)
        self.physicsEditorSplitter.setStretchFactor(1, 2)

        self.helpToggleButton = QPushButton("Help")
        self.helpToggleButton.setCheckable(True)
        self.helpToggleButton.toggled.connect(self.toggleHelpDrawer)

        projectLayout = QHBoxLayout()
        projectLayout.addWidget(self.savePhysicsButton)
        projectLayout.addWidget(self.savePhysicsAsButton)
        projectLayout.addWidget(self.selectPhysicsButton)
        projectLayout.addWidget(self.physicsFileLabel)
        projectLayout.addStretch()
        projectLayout.addWidget(self.loadProjectButton)
        projectLayout.addWidget(self.saveProjectButton)
        projectLayout.addWidget(self.helpToggleButton)

        for header in ("DIFFERENTIAL_EQUATIONS:", "BOUNDARY_CONDITIONS:", "DATA:"):
            self.sectionEditors[header].setPartialResolver(self._isPartialForVar)

        for header in ("INPUTS:", "OUTPUTS:", "VECTOR_FIELDS:"):
            self.sectionEditors[header].textChanged.connect(self._refreshDerivativeSymbols)


        lossfig = Figure(figsize=(8, 5), dpi=100)
        self.lossax = lossfig.add_subplot(111)
        self.lossax.set_title("Network Loss")
        self.lossax.set_xlabel("Epoch Number")
        self.lossax.set_ylabel("Loss")
        self.lossax.set_yscale("log")

        self.valPhysicsLossData = []
        self.rarStartEpoch = None
        self.rarMarkerLine = None

        self.valLine, = self.lossax.plot([], [], color="#2ca02c", linewidth=2, label="Validation Loss (Uniform)")
        self.physicsLine, = self.lossax.plot([], [], color="#d62728", linestyle="--", alpha=0.45, label="Training Batch Loss")
        self.boundaryLine, = self.lossax.plot([], [], color="#1f77b4", marker="o", label="Data Loss")
        self.boundaryLine.set_visible(False)
        self.updateLegend()

        
        self.losscanvas = FigureCanvasQTAgg(lossfig)
        self.navBar = NavigationToolbar(self.losscanvas, self)

        lossPage = QWidget()
        lossPageLayout = QVBoxLayout(lossPage)
        lossPageLayout.setContentsMargins(0, 0, 0, 0)
        lossPageLayout.setSpacing(2)
        lossPageLayout.addWidget(self.navBar)
        lossPageLayout.addWidget(self.losscanvas, 1)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#cdcdcd")
        self.is_3d_view = False
        self._last_view_is_3d = None

        self.resetViewButton = QPushButton("Reset View")
        self.resetViewButton.clicked.connect(self.resetOutputView)

        self.graphSourceCombo = QComboBox()
        self.graphSourceCombo.addItem("Main Network", "main")
        self.graphSourceCombo.setEnabled(False)
        self.graphSourceCombo.setToolTip("Switch between main network output and learned subnetworks")
        self.graphSourceCombo.currentIndexChanged.connect(lambda _: self._activateSelectedGraphSource())

        self.visualizationSelector = QComboBox()
        self.visualizationSelector.currentIndexChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=False))

        self.negateVectorCheckBox = QCheckBox("Negate Vector (-F)")
        self.negateVectorCheckBox.setEnabled(False)
        self.negateVectorCheckBox.stateChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=True))

        self.showContoursCheckBox = QCheckBox("Show Contours")
        self.showContoursCheckBox.setEnabled(False)
        self.showContoursCheckBox.stateChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=True))

        self.contourScalarSelector = QComboBox()
        self.contourScalarSelector.setEnabled(False)
        self.contourScalarSelector.setToolTip("Scalar field used for contour lines / isosurfaces")
        self.contourScalarSelector.currentIndexChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=True))

        self.showSourceCheckBox = QCheckBox("Show Source Object")
        self.showSourceCheckBox.setEnabled(False)
        self.showSourceCheckBox.stateChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=True))

        self.flatHeatmapCheckBox = QCheckBox("Flat 2D Heatmap")
        self.flatHeatmapCheckBox.setEnabled(False)
        self.flatHeatmapCheckBox.stateChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=False))

        self.showStreamlinesCheckBox = QCheckBox("Show Streamlines")
        self.showStreamlinesCheckBox.setEnabled(False)
        self.showStreamlinesCheckBox.stateChanged.connect(lambda _: self.updateOutputPlot(preserve_camera=True))

        self.exportCsvButton = QPushButton("Export CSV")
        self.exportCsvButton.setEnabled(False)
        self.exportCsvButton.clicked.connect(self.exportGraphCsv)

        self.saveImageButton = QPushButton("Save Image")
        self.saveImageButton.setEnabled(False)
        self.saveImageButton.clicked.connect(self.savePlotImage)

        selectorLayout = QHBoxLayout()
        selectorLayout.addWidget(self.graphSourceCombo)
        selectorLayout.addWidget(self.visualizationSelector)
        selectorLayout.addWidget(self.negateVectorCheckBox)
        selectorLayout.addWidget(self.showContoursCheckBox)
        selectorLayout.addWidget(self.contourScalarSelector)
        selectorLayout.addWidget(self.showSourceCheckBox)
        selectorLayout.addWidget(self.flatHeatmapCheckBox)
        selectorLayout.addWidget(self.showStreamlinesCheckBox)
        selectorLayout.addWidget(self.resetViewButton)

        # --- Dimensional slicing controls (3D->2D and 4D->3D/2D) ---
        self._isCartesianGrid = False
        self._gridAxes = []
        self._gridShape = ()
        self._sliceTableGrid = None
        self._colBoundsCache = {}
        self._slicePrevAxes = [0, 1]
        self._sliceAxisValues = {}  # remembers last slider index per input axis

        self.viewModeLabel = QLabel("View:")
        self.viewModeCombo = QComboBox()
        self.viewModeCombo.addItem("Full", "full")
        self.viewModeCombo.setEnabled(False)
        self.viewModeCombo.setToolTip(
            "Slice a 3D graph down to 2D, or a 4D graph down to 3D / 2D using constant sliders"
        )
        self.viewModeCombo.currentIndexChanged.connect(self._onViewModeChanged)

        viewModeLayout = QHBoxLayout()
        viewModeLayout.addWidget(self.viewModeLabel)
        viewModeLayout.addWidget(self.viewModeCombo)
        viewModeLayout.addStretch()

        self._sliceDebounceTimer = QTimer(self)
        self._sliceDebounceTimer.setSingleShot(True)
        self._sliceDebounceTimer.setInterval(20)
        self._sliceDebounceTimer.timeout.connect(
            lambda: self.updateOutputPlot(preserve_camera=True)
        )

        self.sliceControlsWidget = QWidget()
        sliceControlsLayout = QVBoxLayout(self.sliceControlsWidget)
        sliceControlsLayout.setContentsMargins(0, 0, 0, 0)
        sliceControlsLayout.setSpacing(4)

        self.sliceSlotWidgets = []
        self.sliceAxisCombos = []
        self.sliceSliders = []
        self.sliceValueLabels = []

        for slot_idx in range(2):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)

            lbl = QLabel(f"Const {slot_idx + 1}:")
            axis_combo = QComboBox()
            axis_combo.setMinimumWidth(70)
            axis_combo.currentIndexChanged.connect(
                lambda _idx, s=slot_idx: self._onSliceAxisChanged(s)
            )

            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 0)
            slider.valueChanged.connect(
                lambda val, s=slot_idx: self._onSliceSliderChanged(s, val)
            )

            val_label = QLabel("-")
            val_label.setMinimumWidth(145)

            row_layout.addWidget(lbl)
            row_layout.addWidget(axis_combo)
            row_layout.addWidget(slider, 1)
            row_layout.addWidget(val_label)

            sliceControlsLayout.addWidget(row_widget)
            self.sliceSlotWidgets.append(row_widget)
            self.sliceAxisCombos.append(axis_combo)
            self.sliceSliders.append(slider)
            self.sliceValueLabels.append(val_label)

        self.sliceControlsWidget.hide()

        self.densityLabel = QLabel("Display Points: 20%");
        self.densitySlider = QSlider(Qt.Horizontal)
        self.densitySlider.setMinimum(1)
        self.densitySlider.setMaximum(100)
        self.densitySlider.setValue(20)
        self.densitySlider.setEnabled(False)
        self.densitySlider.setToolTip("Controls how many vector arrows or 3D points are rendered (doesn't effect contour resolution)")
        self.densitySlider.valueChanged.connect(self._onDensitySliderChanged)

        self._sliderDebounceTimer = QTimer(self)
        self._sliderDebounceTimer.setSingleShot(True)
        self._sliderDebounceTimer.setInterval(25)
        self._sliderDebounceTimer.timeout.connect(lambda: self.updateOutputPlot(preserve_camera=True))

        densityLayout = QHBoxLayout()
        densityLayout.addWidget(self.densityLabel)
        densityLayout.addWidget(self.densitySlider)

        self._queriedPoint = None
        self._queriedResults = None
        self._currentVectorScaleFactor = None
        self.queryPromptLabel = QLabel("Query Point:")
        self.queryInput = QLineEdit()
        self.queryInput.setPlaceholderText("e.g. 0.5, 0.2")
        self.queryInput.returnPressed.connect(self.runPointQuery)

        self.queryButton = QPushButton("Query")
        self.queryButton.setEnabled(False)
        self.queryButton.clicked.connect(self.runPointQuery)

        self.clearQueryButton = QPushButton("Clear")
        self.clearQueryButton.setEnabled(False)
        self.clearQueryButton.clicked.connect(self.clearPointQuery)

        queryLayout = QHBoxLayout()
        queryLayout.addWidget(self.queryPromptLabel)
        queryLayout.addWidget(self.queryInput)
        queryLayout.addWidget(self.queryButton)
        queryLayout.addWidget(self.clearQueryButton)
        queryLayout.addWidget(self.exportCsvButton)
        queryLayout.addWidget(self.saveImageButton)

        self.queryResultBox = QTextEdit()
        self.queryResultBox.setReadOnly(True)
        self.queryResultBox.setMaximumHeight(68)
        self.queryResultBox.setPlaceholderText("Enter coordinates above to inspect interpolated outputs and derivatives...")

        self.graphStack = QStackedWidget()
        self.graphStack.addWidget(lossPage)
        self.graphStack.addWidget(self.plotter.interactor)
        self.graphStack.setCurrentIndex(0)

        self.lossGraphButton = QPushButton("Loss Graph")
        self.outputGraphButton = QPushButton("Output Graph")
        self.physicsFileButton = QPushButton("Physics File")
        self.lossGraphButton.clicked.connect(self.showLossGraph)
        self.outputGraphButton.clicked.connect(self.showOutputGraph)
        self.physicsFileButton.clicked.connect(self.showPhysicsFile)

        self.errorViewerButton = QPushButton("Errors")
        self.errorViewerButton.clicked.connect(self.showErrorViewer)

        buttonLayout = QHBoxLayout()
        buttonLayout.addWidget(self.physicsFileButton)
        buttonLayout.addWidget(self.lossGraphButton)
        buttonLayout.addWidget(self.outputGraphButton)
        buttonLayout.addWidget(self.errorViewerButton)

        self.status = QLabel("Ready")
        self.status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.learnedParams = {}
        self.learnedParamsLabel = QLabel("Learned Constants: None")
        self.learnedParamsLabel.setWordWrap(True)

        self.startButton = QPushButton("Start Training")
        self.startButton.clicked.connect(self.startTraining)
        self.stopButton = QPushButton("Stop Training")
        self.stopButton.clicked.connect(self.stopTraining)

        controlButtonLayout = QHBoxLayout()
        controlButtonLayout.addWidget(self.startButton)
        controlButtonLayout.addWidget(self.stopButton)

        centralWidget = QWidget()
        layout = QVBoxLayout(centralWidget)
        layout.addLayout(buttonLayout)
        layout.addLayout(projectLayout)
        layout.addLayout(selectorLayout)
        layout.addLayout(viewModeLayout)
        layout.addWidget(self.sliceControlsWidget)
        layout.addLayout(densityLayout)
        layout.addLayout(queryLayout)
        layout.addWidget(self.queryResultBox)
        layout.addWidget(self.graphStack, 1)
        layout.addWidget(self.physicsEditorSplitter, 1)
        layout.addWidget(self.errorWidget, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.learnedParamsLabel)
        layout.addLayout(controlButtonLayout)

        self.setCentralWidget(centralWidget)

        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self.readOutput)
        self.process.readyReadStandardError.connect(self.readErrorOutput)
        self.process.errorOccurred.connect(self.handleProcessError)
        self.process.finished.connect(self.handleProcessFinished)

        self.outputBuffer = ""

        self.graphMetadata = None

        self._etaAnchorSeconds = None
        self._etaAnchorTimestamp = None
        self._latestProgressFields = None

        self._etaTickTimer = QTimer(self)
        self._etaTickTimer.setInterval(500)
        self._etaTickTimer.timeout.connect(self._refreshStatusWithCountdown)

        self.visualizationSelector.setEnabled(False)

        self.showPhysicsFile()

        self.updateManager = QNetworkAccessManager(self)
        self.updateManager.finished.connect(self._handleUpdateCheck)

        self.downloadManager = QNetworkAccessManager(self)
        self.downloadManager.finished.connect(self._handleInstallerDownload)

        self.pendingInstallerDigest = None

        QTimer.singleShot(1500, self.checkForUpdates)

    def checkForUpdates(self):
        url = QUrl(
            "https://api.github.com/repos/Pekka-Legend/EasyPINN/releases/latest"
        )

        request = QNetworkRequest(url)
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", b"EasyPINN")

        self.updateManager.get(request)


    def _handleUpdateCheck(self, reply):
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                return

            release = json.loads(bytes(reply.readAll()).decode("utf-8"))

            latest_tag = release.get("tag_name", "")
            latest_version = (
                latest_tag[1:] if latest_tag.startswith("v") else latest_tag
            )

            current = tuple(int(part) for part in APP_VERSION.split("."))
            latest = tuple(int(part) for part in latest_version.split("."))

            if latest <= current:
                return

            installer = next(
                (
                    asset for asset in release.get("assets", [])
                    if asset.get("name") == "EasyPINN-Setup.exe"
                ),
                None
            )

            if installer is None:
                QMessageBox.warning(
                    self,
                    "Update Unavailable",
                    "A newer version exists, but its installer could not be found."
                )
                return

            digest = installer.get("digest", "")

            if not digest.startswith("sha256:"):
                QMessageBox.warning(
                    self,
                    "Update Unavailable",
                    "The installer does not have a valid SHA-256 checksum. "
                    "For safety, automatic installation has been disabled."
                )
                return

            download_url = installer.get("browser_download_url", "")

            if not download_url.startswith("https://"):
                return

            answer = QMessageBox.question(
                self,
                "Update Available",
                f"EasyPINN {latest_version} is available!\n\n"
                f"You are currently using version {APP_VERSION}.\n\n"
                "Would you like to download and install the update?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes
            )

            if answer == QMessageBox.StandardButton.Yes:
                self.pendingInstallerDigest = digest.split(":", 1)[1].lower()

                request = QNetworkRequest(QUrl(download_url))
                self.downloadManager.get(request)

        except Exception:
            pass

        finally:
            reply.deleteLater()

    def _handleInstallerDownload(self, reply):
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                QMessageBox.warning(
                    self,
                    "Download Failed",
                    "EasyPINN could not download the update. "
                    "You can try again later."
                )
                return

            installer_data = bytes(reply.readAll())

            actual_digest = hashlib.sha256(installer_data).hexdigest()

            if actual_digest != self.pendingInstallerDigest:
                QMessageBox.critical(
                    self,
                    "Security Check Failed",
                    "The downloaded installer failed its checksum verification. "
                    "It will not be executed."
                )
                return

            installer_path = Path(tempfile.gettempdir()) / "EasyPINN-Setup.exe"
            installer_path.write_bytes(installer_data)

            started = QProcess.startDetached(str(installer_path), [])

            if started:
                QApplication.quit()
            else:
                QMessageBox.warning(
                    self,
                    "Installation Failed",
                    "The installer downloaded successfully, but Windows "
                    "could not start it."
                )

        except Exception as e:
            QMessageBox.warning(
                self,
                "Update Error",
                f"Something went wrong while installing the update:\n{e}"
            )

        finally:
            self.pendingInstallerDigest = None
            reply.deleteLater()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if (
            getattr(self, "_lastAxisGridArgs", None) is not None
            and hasattr(self, "graphStack")
            and self.graphStack.isVisible()
            and self.graphStack.currentIndex() == 1
        ):
            self._resizeGridTimer.start()

    def _reapplyAxisGridOnResize(self):
        if (
            self._lastAxisGridArgs is not None
            and self.graphStack.isVisible()
            and self.graphStack.currentIndex() == 1
        ):
            self._apply_axis_grid(**self._lastAxisGridArgs)
            self.plotter.render()

    def onEditorTextChanged(self):
        self.isModified = True
        self._updateFileLabel()
        self._invalidateStaleModel()

    @staticmethod
    def _formatEta(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        if secs < 60:
            return f"{secs}s"
        mins, secs = divmod(secs, 60)
        if mins < 60:
            return f"{mins}m {secs:02d}s"
        hours, mins = divmod(mins, 60)
        return f"{hours}h {mins:02d}m"

    def serializePhysicsSections(self):
        blocks = []
        for header, _, _ in PHYSICS_SECTIONS:
            content = self.sectionEditors[header].toPlainPhysics()
            if content:
                blocks.append(f"{header}\n{content}")
            else:
                blocks.append(f"{header}")
        csv_block = self.serializeCsvSection()
        if csv_block:
            blocks.append(csv_block)
        return "\n\n".join(blocks) + "\n"

    def populatePhysicsSections(self, rawText):
        knownHeaders = {header for header, _, _ in PHYSICS_SECTIONS} | {"CSV_DATA:"}
        buckets = {header: [] for header in knownHeaders}
        currentHeader = None

        for line in rawText.splitlines():
            stripped = line.strip()
            if stripped in knownHeaders:
                currentHeader = stripped
            elif currentHeader is not None:
                buckets[currentHeader].append(line)

        for header, _, _ in PHYSICS_SECTIONS:
            self.sectionEditors[header].setFromPhysics("\n".join(buckets[header]))

        self.csvDatasets = self._parseCsvSectionLines(buckets["CSV_DATA:"])
        self._refreshCsvTable()

        self.isModified = False
        self._updateFileLabel()
        self._refreshDerivativeSymbols()

    def _updateFileLabel(self):
        dirty = "*" if self.isModified else ""
        name = self.selectedPhysicsFile or "unsaved.physics"
        self.physicsFileLabel.setText(f"File: {name}{dirty}")

    
    

    def _updateLearnedParamsLabel(self):
        if not self.learnedParams:
            self.learnedParamsLabel.setText("Learned Constants: None")
            return
        formatted = " | ".join(f"{name} = {val:.8g}" for name, val in self.learnedParams.items())
        self.learnedParamsLabel.setText(f"Learned Constants: {formatted}")
    def closeEvent(self, event):
        if self.isModified:
            # In closeEvent():
            target_name = self.selectedPhysicsFile or "untitled.physics"
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                f"Save changes to {target_name} before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Save:
                if not self.savePhysicsFile():
                    event.ignore()
                    return
            elif reply == QMessageBox.Cancel:
                event.ignore()
                return

        self.plotter.close()
        super().closeEvent(event)

    def savePhysicsFile(self):
        if not self.selectedPhysicsFile:
            return self.savePhysicsFileAs()
    
        plain_text = self.serializePhysicsSections()
        try:
            with open(self.selectedPhysicsFile, "w", encoding="utf-8") as f:
                f.write(plain_text)
            self.physicsSource = plain_text
            self.isModified = False
            self._updateFileLabel()
            self.status.setText(f"Saved {self.selectedPhysicsFile}")
            return True
        except OSError as e:
            QMessageBox.critical(self, "Save Error", f"Could not save physics file:\n{e}")
            return False
    
    def savePhysicsFileAs(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Physics Definition", self.selectedPhysicsFile or "untitled.physics", "Physics Files (*.physics);;All Files (*)"
        )
        if not path:
            return False
        if not path.endswith(".physics"):
            path += ".physics"
    
        self.selectedPhysicsFile = path
        return self.savePhysicsFile()

    @staticmethod
    def _pad_flat_axis_bounds(raw_bounds, is_2d: bool):
        b = list(raw_bounds)
        axes = (0, 1) if is_2d else (0, 1, 2)
        for ax in axes:
            lo, hi = float(b[2 * ax]), float(b[2 * ax + 1])
            if abs(hi - lo) <= 1e-12:
                mid = 0.5 * (lo + hi)
                pad = max(abs(mid) * 0.1, 0.5)
                b[2 * ax] = mid - pad
                b[2 * ax + 1] = mid + pad
        if is_2d:
            b[4], b[5] = 0.0, 0.0
        return tuple(b)

    @staticmethod
    def _scale_bounds(bounds, scale: tuple[float, float, float]):
        scx, scy, scz = scale
        return (
            bounds[0] * scx, bounds[1] * scx,
            bounds[2] * scy, bounds[3] * scy,
            bounds[4] * scz, bounds[5] * scz,
        )

    def _pick_axis_fmt(self, vmin: float, vmax: float) -> str:
        span = abs(vmax - vmin)
        mag = max(abs(vmin), abs(vmax), span)
        if span == 0:
            return "{:.2f}"
        ratio = mag / span
        if mag < 1e-2 or mag >= 1e4 or span < 1e-2:
            if ratio > 100:
                decimals = min(6, max(2, int(np.ceil(np.log10(ratio)))))
                return f"{{:.{decimals}e}}"
            return "{:.2e}"
        if ratio > 50:
            sig = min(7, max(4, int(np.ceil(np.log10(ratio))) + 1))
            return f"{{:.{sig}g}}"
        return "{:.3g}"

    def _apply_axis_grid(
        self,
        xtitle: str,
        ytitle: str,
        ztitle: str | None = None,
        is_2d: bool = False,
        axes_ranges=None,
        display_bounds=None,
    ):
        w = max(self.plotter.interactor.width(), 300)
        h = max(self.plotter.interactor.height(), 240)
        n_x = 3 if w < 520 else 4
        n_y = 3 if h < 360 else 4
        n_z = 4

        b = axes_ranges if axes_ranges is not None else self.plotter.bounds
        active_fmts = [
            self._pick_axis_fmt(b[0], b[1]),
            self._pick_axis_fmt(b[2], b[3]),
        ] + ([] if is_2d else [self._pick_axis_fmt(b[4], b[5])])

        # show_grid uses one shared fmt across axes; keep the highest precision needed
        if all(f == "{:.2f}" for f in active_fmts):
            fmt = "{:.2f}"
        elif any(f.endswith("e}") for f in active_fmts):
            decs = [
                int(f[3:-2]) if f.endswith("e}")
                else (max(2, int(f[3:-2]) - 1) if f.endswith("g}") else 2)
                for f in active_fmts
            ]
            fmt = f"{{:.{max(decs)}e}}"
        else:
            sigs = [int(f[3:-2]) for f in active_fmts if f.endswith("g}")]
            fmt = f"{{:.{max(sigs, default=3)}g}}"

        kwargs = {
            "xtitle": xtitle,
            "ytitle": ytitle,
            "color": "black",
            "font_size": 12,
            "bold": False,
            "n_xlabels": n_x,
            "n_ylabels": n_y,
            "location": "outer",
            "ticks": "outside",
            "padding": 0.0,
            "fmt": fmt,
            "use_2d": is_2d,
            "show_zaxis": not is_2d,
            "show_zlabels": not is_2d,
        }
        if not is_2d:
            kwargs["ztitle"] = ztitle or ""
            kwargs["n_zlabels"] = n_z
        if axes_ranges is not None:
            kwargs["axes_ranges"] = axes_ranges
        if display_bounds is not None:
            kwargs["bounds"] = display_bounds

        self._lastAxisGridArgs = {
            "xtitle": xtitle,
            "ytitle": ytitle,
            "ztitle": ztitle,
            "is_2d": is_2d,
            "axes_ranges": axes_ranges,
            "display_bounds": display_bounds,
        }

        # Note: on older PyVista releases expecting printf-style formats, swap "{:.2e}"/"{:.3g}" for "%.2e"/"%.3g"
        return self.plotter.show_grid(**kwargs)

    def _compute_display_scale(self, bounds, is_2d: bool) -> tuple[float, float, float]:
        sx = abs(bounds[1] - bounds[0])
        sy = abs(bounds[3] - bounds[2])
        sz = 0.0 if is_2d else abs(bounds[5] - bounds[4])
        max_span = max(sx, sy, sz)
        s = (1.0 / max_span) if max_span > 1e-12 else 1.0
        return (s, s, s)

    def _onDensitySliderChanged(self, value):
        self._updateDensityLabel()
        self._sliderDebounceTimer.start()
    def _updateDensityLabel(self, shown_count=None):
        pct = self.densitySlider.value()
        total = self.mat.getRows()
        if total > 0 and shown_count is not None:
            self.densityLabel.setText(f"Display Points: {shown_count} / {total} ({pct}%)")
        else:
            self.densityLabel.setText(f"Display Points: {pct}%")

    def _get_subsample_indices(self, numInputs):
        total = self.mat.getRows()
        if total == 0:
            return np.array([], dtype=int)
        pct = self.densitySlider.value()
        if pct >= 100:
            return np.arange(total, dtype=int)

        target_total = max(2, int(round(total * (pct / 100.0))))

        if numInputs == 2:
            x = np.asarray(self.mat.getCol(0), dtype=np.float64)
            y = np.asarray(self.mat.getCol(1), dtype=np.float64)
            nx, ny = len(np.unique(x)), len(np.unique(y))
            if nx>=2 and ny>=2 and nx*ny == total:
                per_axis = max(2, int(round(target_total ** .5)))
                ix = np.unique(np.round(np.linspace(0, nx - 1, min(nx,per_axis))).astype(int))
                iy = np.unique(np.round(np.linspace(0, ny - 1, min(ny,per_axis))).astype(int))
                grid_idx = np.arange(total, dtype=int).reshape((nx, ny))
                return grid_idx[np.ix_(ix, iy)].ravel()
        if numInputs == 3:
            x = np.asarray(self.mat.getCol(0), dtype=np.float64)
            y = np.asarray(self.mat.getCol(1), dtype=np.float64)
            z = np.asarray(self.mat.getCol(2), dtype=np.float64)
            nx, ny, nz = len(np.unique(x)), len(np.unique(y)), len(np.unique(z))
            if nx>=2 and ny>=2 and nz >= 2 and nx*ny*nz == total:
                per_axis = max(2, int(round(target_total ** (1.0 / 3.0))))
                ix = np.unique(np.round(np.linspace(0, nx - 1, min(nx,per_axis))).astype(int))
                iy = np.unique(np.round(np.linspace(0, ny - 1, min(ny,per_axis))).astype(int))
                iz = np.unique(np.round(np.linspace(0, nz - 1, min(nz,per_axis))).astype(int))
                grid_idx = np.arange(total, dtype=int).reshape((nx, ny, nz))
                return grid_idx[np.ix_(ix, iy, iz)].ravel()
            
        return np.unique(np.round(np.linspace(0, total - 1, target_total)).astype(int))
    def updateLegend(self):
        visible_lines = [line for line in self.lossax.get_lines() if line.get_visible()]
        labels = [line.get_label() for line in visible_lines]
        self.lossax.legend(visible_lines, labels)
    def startTraining(self):
        if self.isModified or not self.selectedPhysicsFile:
            if not self.savePhysicsFile():
                return
        try:
            with open(self.selectedPhysicsFile, "r", encoding="utf-8") as f:
                self.physicsSource = f.read()
        except OSError as e:
            QMessageBox.critical(self, "File Error", f"Could not read physics file:\n{e}")
            return

        if self.clearOnRunCheckBox.isChecked():
            self.clearErrors()

        self._userStoppedTraining = False
        self._runHadError = False
        self.errorBuffer = ""

        self._etaAnchorSeconds = None
        self._etaAnchorTimestamp = None
        self._latestProgressFields = None
        self._etaTickTimer.start()

        self.learnedParams.clear()
        self._updateLearnedParamsLabel()
        self.modelData = None
        self.mainMat = Matrix([], 0, 0)
        self.mainGraphMetadata = None
        self.subnetworkGraphs.clear()
        self.rawSubnetworkGraphs.clear()
        self.graphSourceCombo.blockSignals(True)
        self.graphSourceCombo.clear()
        self.graphSourceCombo.addItem("Main Network", "main")
        self.graphSourceCombo.setEnabled(False)
        self.graphSourceCombo.blockSignals(False)
        self._sliceDebounceTimer.stop()
        self._isCartesianGrid = False
        self._gridAxes = []
        self._gridShape = ()
        self._sliceTableGrid = None
        self._colBoundsCache = {}
        self.viewModeCombo.blockSignals(True)
        self.viewModeCombo.clear()
        self.viewModeCombo.addItem("Full", "full")
        self.viewModeCombo.setEnabled(False)
        self.viewModeCombo.blockSignals(False)
        self.sliceControlsWidget.hide()
        self.saveProjectButton.setEnabled(False)
        self.epochData.clear()
        self.physicsLossData.clear()
        self.boundaryLossData.clear()
        self.valPhysicsLossData.clear()
        self.queryButton.setEnabled(False)
        self.clearPointQuery()
        self.exportCsvButton.setEnabled(False)
        self.saveImageButton.setEnabled(False)
        self.rarStartEpoch = None
        if self.rarMarkerLine is not None:
            self.rarMarkerLine.remove()
            self.rarMarkerLine = None
        self.updateLegend()

        self.outputBuffer = ""

        self.updateLossPlot()

        exe_path = get_engine_path()

        if not exe_path.is_file():
            QMessageBox.critical(
                self,
                "Engine Not Found",
                f"Could not find the PINN engine:\n{exe_path}"
            )
            return

        self.process.setProgram(str(exe_path))

        self.process.setArguments([self.selectedPhysicsFile])

        self.process.start()

        self.status.setText(f"Training on {self.selectedPhysicsFile}...")

    def stopTraining(self):
        self._userStoppedTraining = True
        self._etaTickTimer.stop()
        self.process.kill()
        self.status.setText("Training Stopped")

    def readErrorOutput(self):
        newErr = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        self.errorBuffer += newErr

        while "\n" in self.errorBuffer:
            line, self.errorBuffer = self.errorBuffer.split("\n", 1)
            self._ingestStderrLine(line)

    def _ingestStderrLine(self, raw_line):
        line = raw_line.strip()
        if not line:
            return
        match = self._errorFilePattern.match(line)
        if match:
            category, line_str, message = match.groups()
            self.addError("error_file", category, int(line_str), message)
        else:
            self.addError("cpp", "STDERR", 0, line)

    def handleProcessError(self, process_error):
        if self._userStoppedTraining:
            return
        self.addError("cpp", "PROCESS", 0, f"{process_error.name}: {self.process.errorString()}")
        self.showErrorViewer()
        self.status.setText("Process error — see Errors tab")

    def handleProcessFinished(self, exit_code, exit_status):
        if self.errorBuffer.strip():
            self._ingestStderrLine(self.errorBuffer)
            self.errorBuffer = ""

        if self._userStoppedTraining:
            self._userStoppedTraining = False
            return

        if exit_code != 0 or exit_status == QProcess.CrashExit:
            if not self._runHadError:
                kind = "CRASH" if exit_status == QProcess.CrashExit else "EXIT CODE"
                self.addError("cpp", kind, 0, f"main exited with code {exit_code}.")
            self.showErrorViewer()
            self.status.setText(f"Training failed (exit code {exit_code}) — see Errors tab")

    def addError(self, origin, category, line_num, message):
        self._runHadError = True
        entry = {
            "origin": origin,
            "origin_label": "Error File" if origin == "error_file" else "C++",
            "category": category,
            "line": line_num if line_num > 0 else None,
            "message": message,
        }
        self.errorEntries.append(entry)
        self._refreshErrorTable()

        self.errorViewerButton.setText(f"Errors ({len(self.errorEntries)})")
        self.errorViewerButton.setStyleSheet("color: #c62828; font-weight: bold;")

    def clearErrors(self):
        self.errorEntries.clear()
        self.errorTable.setRowCount(0)
        self.errorDetailBox.clear()
        self.jumpToLineButton.setEnabled(False)
        self.errorSummaryLabel.setText("0 errors")
        self.errorViewerButton.setText("Errors")
        self.errorViewerButton.setStyleSheet("")
    
    def _refreshStatusWithCountdown(self):
        if self._latestProgressFields is None or self._etaAnchorSeconds is None:
            return
        elapsed = max(0.0, time.monotonic() - self._etaAnchorTimestamp)
        live_eta = max(0.0, self._etaAnchorSeconds - elapsed)
        eta_str = self._formatEta(live_eta)

        epoch_str, epochs_per_sec, current_lr, val_loss, phys_loss, bnd_loss = self._latestProgressFields
        self.status.setText(
            f"Epoch {epoch_str} | {epochs_per_sec:.1f} ep/s | ETA: {eta_str} | LR: {current_lr:.2e} | "
            f"Physics (Val): {val_loss:.6g} | "
            f"Physics (Batch): {phys_loss:.6g} | "
            f"Data: {bnd_loss:.6g}"
        )

    def _refreshErrorTable(self):
        selected_filter = self.errorFilterCombo.currentData()
        visible = [
            e for e in self.errorEntries
            if selected_filter == "all" or e["origin"] == selected_filter
        ]

        self.errorTable.setRowCount(len(visible))
        for row, entry in enumerate(visible):
            items = [
                QTableWidgetItem(entry["origin_label"]),
                QTableWidgetItem(entry["category"]),
                QTableWidgetItem(str(entry["line"]) if entry["line"] else "-"),
                QTableWidgetItem(entry["message"]),
            ]
            items[2].setTextAlignment(Qt.AlignCenter)
            bg = QColor("#fdecea") if entry["origin"] == "error_file" else QColor("#fff4e5")
            fg = QColor("#8a1f11") if entry["origin"] == "error_file" else QColor("#7a4100")

            for col, item in enumerate(items):
                item.setBackground(bg)
                item.setForeground(fg)
                if col == 0:
                    item.setData(Qt.UserRole, entry)
                self.errorTable.setItem(row, col, item)

        self.errorSummaryLabel.setText(f"{len(visible)} shown / {len(self.errorEntries)} total")
        if visible:
            self.errorTable.selectRow(len(visible) - 1)

    def _onErrorSelectionChanged(self):
        rows = self.errorTable.selectionModel().selectedRows()
        if not rows:
            self.errorDetailBox.clear()
            self.jumpToLineButton.setEnabled(False)
            return

        entry = self.errorTable.item(rows[0].row(), 0).data(Qt.UserRole)
        line_str = f"Line {entry['line']}" if entry["line"] else "N/A"
        self.errorDetailBox.setPlainText(
            f"Source:   {entry['origin_label']} ({entry['category']})\n"
            f"Location: {line_str}\n"
            f"{'-' * 40}\n"
            f"{entry['message']}"
        )
        self.jumpToLineButton.setEnabled(entry["line"] is not None)

    def _jumpToSelectedErrorLine(self):
        rows = self.errorTable.selectionModel().selectedRows()
        if not rows:
            return
        entry = self.errorTable.item(rows[0].row(), 0).data(Qt.UserRole)
        target_line = entry.get("line")
        if not target_line:
            return

        source_text = self.physicsSource or self.serializePhysicsSections()
        known_headers = {header for header, _, _ in PHYSICS_SECTIONS} | {"CSV_DATA:"}
        current_header = None
        section_line_idx = 0
        target_header = None
        target_local_line = 0

        for idx, raw_line in enumerate(source_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if stripped in known_headers:
                current_header = stripped
                section_line_idx = 0
                if idx == target_line:
                    target_header = current_header
                    target_local_line = 0
                    break
            elif current_header is not None:
                if idx == target_line:
                    target_header = current_header
                    target_local_line = section_line_idx
                    break
                section_line_idx += 1

        if target_header == "CSV_DATA:":
            self.showPhysicsFile()
            self.editorScroll.ensureWidgetVisible(self.csvGroup)
            if target_local_line < self.csvTable.rowCount():
                self.csvTable.selectRow(target_local_line)
            return

        if target_header and target_header in self.sectionEditors:
            self.showPhysicsFile()
            editor = self.sectionEditors[target_header]
            self.editorScroll.ensureWidgetVisible(editor.parentWidget())
            editor.setFocus()
            block = editor.document().findBlockByNumber(target_local_line)
            if block.isValid():
                cursor = QTextCursor(block)
                cursor.select(QTextCursor.LineUnderCursor)
                editor.setTextCursor(cursor)


    def _isPartialForVar(self, dep_var: str) -> bool:
        arg_counts = {}
        for section in ("OUTPUTS:", "VECTOR_FIELDS:"):
            raw = self.sectionEditors[section].toPlainPhysics()
            for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", raw):
                name = match.group(1)
                args = [a.strip() for a in match.group(2).split(",") if a.strip()]
                arg_counts[name] = len(args)

        if dep_var in arg_counts:
            return arg_counts[dep_var] > 1

        inputs_raw = self.sectionEditors["INPUTS:"].toPlainPhysics()
        input_lines = [ln for ln in inputs_raw.splitlines() if ln.strip()]
        return len(input_lines) > 1

    def _refreshDerivativeSymbols(self):
        for header in ("DIFFERENTIAL_EQUATIONS:", "BOUNDARY_CONDITIONS:", "DATA:"):
            self.sectionEditors[header].refreshFormatting()

    def _evaluateModelAtPoint(self, coords: list[float]) -> dict:
        if self.modelData is None or self.graphMetadata is None:
            return self.queryPointFromSamples(coords)
        tmp_dir = tempfile.gettempdir()
        phys_path = os.path.join(tmp_dir, "pinn_live_eval.physics")
        model_path = os.path.join(tmp_dir, "pinn_live_eval.json")

        source = self.physicsSource if self.physicsSource.strip() else self.serializePhysicsSections()
        with open(phys_path, "w", encoding="utf-8") as f:
            f.write(source)
        with open(model_path, "w", encoding="utf-8") as f:
            json.dump(self.modelData, f)

        proc = QProcess(self)
        args = [phys_path, "--eval", model_path] + [f"{c:.17g}" for c in coords]
        
        exe_path = get_engine_path()

        if not exe_path.is_file():
            raise FileNotFoundError(
                f"Could not find the PINN engine:\n{exe_path}"
            )

        proc.start(str(exe_path), args)

        if not proc.waitForFinished(5000):
            proc.kill()
            raise RuntimeError("Live model evaluation timed out.")

        if proc.exitCode() != 0:
            err = bytes(proc.readAllStandardError()).decode("utf-8", errors="replace").strip()
            raise RuntimeError(err or f"main exited with code {proc.exitCode()}")

        stdout_lines = bytes(proc.readAllStandardOutput()).decode("utf-8").splitlines()
        graph_msg = None
        for line in stdout_lines:
            if line.strip().startswith("{"):
                parsed = json.loads(line)
                if parsed.get("type") == "matrix" and parsed.get("name") == "graph":
                    graph_msg = parsed
                    break

        if graph_msg is None:
            raise RuntimeError("No graph payload returned from live evaluation.")

        row = graph_msg["data"]
        results = {}
        for qty in graph_msg["quantities"]:
            start = qty["column_start"]
            count = qty["column_count"]
            results[qty["name"]] = float(row[start]) if count == 1 else [float(v) for v in row[start : start + count]]
        return results

    def _getDeclaredVars(self) -> tuple[list[str], list[str]]:
        inputs = []
        for line in self.sectionEditors["INPUTS:"].toPlainPhysics().splitlines():
            s = line.split("#", 1)[0].split("//", 1)[0].strip()
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:", s)
            if m:
                inputs.append(m.group(1))
        outputs = []
        for line in self.sectionEditors["OUTPUTS:"].toPlainPhysics().splitlines():
            s = line.split("#", 1)[0].split("//", 1)[0].strip()
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\b", s)
            if m:
                outputs.append(m.group(1))
        return inputs, outputs

    def _resolveCsvPath(self, raw_path: str) -> str:
        if os.path.isabs(raw_path):
            return raw_path
        if self.selectedPhysicsFile:
            candidate = os.path.join(os.path.dirname(self.selectedPhysicsFile), raw_path)
            if os.path.exists(candidate):
                return candidate
        return raw_path

    def _storeCsvPath(self, abs_path: str) -> str:
        if not self.selectedPhysicsFile:
            return abs_path.replace("\\", "/")
        try:
            rel = os.path.relpath(abs_path, os.path.dirname(self.selectedPhysicsFile))
            return rel.replace("\\", "/")
        except ValueError:
            return abs_path.replace("\\", "/")

    def serializeCsvSection(self) -> str:
        if not self.csvDatasets:
            return ""
        lines = ["CSV_DATA:"]
        for ds in self.csvDatasets:
            parts = [_quote_csv_field(ds["path"])]
            mapping = ds.get("mapping", {})
            if mapping:
                map_str = ", ".join(f"{_quote_csv_field(col)}->{tgt}" for col, tgt in mapping.items())
                parts.append(map_str)
            elif ds.get("max_rows", 0) > 0:
                parts.append("")
            if ds.get("max_rows", 0) > 0:
                parts.append(f"max_rows={ds['max_rows']}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    def _parseCsvSectionLines(self, lines: list[str]):
        datasets = []
        for raw in lines:
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith("//"):
                continue
            segs = _split_outside_quotes(s, "|")
            path = _unquote_csv_field(segs[0])
            mapping = {}
            if len(segs) >= 2 and segs[1].strip():
                for pair in _split_outside_quotes(segs[1], ","):
                    pair = pair.strip()
                    if not pair:
                        continue
                    arrow = _find_outside_quotes(pair, "->")
                    if arrow != -1:
                        col = _unquote_csv_field(pair[:arrow])
                        tgt = pair[arrow + 2 :].strip()
                        if col and tgt:
                            mapping[col] = tgt
            max_rows = 0
            if len(segs) >= 3:
                for opt in _split_outside_quotes(segs[2], ","):
                    opt = opt.strip()
                    if opt.startswith("max_rows="):
                        try:
                            max_rows = max(0, int(opt.split("=", 1)[1].strip()))
                        except ValueError:
                            max_rows = 0
            if path:
                datasets.append({"path": path, "mapping": mapping, "max_rows": max_rows})
        return datasets

    def _refreshCsvTable(self):
        self.csvTable.setRowCount(len(self.csvDatasets))
        for r, ds in enumerate(self.csvDatasets):
            resolved = self._resolveCsvPath(ds["path"])
            mapping_text = ", ".join(f"{c}->{t}" for c, t in ds["mapping"].items()) or "(auto-map headers)"
            max_text = str(ds["max_rows"]) if ds["max_rows"] > 0 else "All"

            if os.path.exists(resolved):
                try:
                    with open(resolved, "r", encoding="utf-8-sig", newline="") as f:
                        row_count = max(0, sum(1 for ln in f if ln.strip()) - 1)
                    status_text = f"{row_count} rows"
                except OSError:
                    status_text = "Unreadable"
            else:
                status_text = "Missing"

            vals = [ds["path"], mapping_text, max_text, status_text]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 2:
                    item.setTextAlignment(Qt.AlignCenter)
                self.csvTable.setItem(r, c, item)

    def importCsvDataset(self):
        inputs, outputs = self._getDeclaredVars()
        if not inputs or not outputs:
            QMessageBox.information(
                self, "Define Variables First",
                "Declare at least one variable in INPUTS and OUTPUTS before importing a CSV.",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Import CSV Data", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        try:
            dlg = CsvImportDialog(path, inputs, outputs, parent=self)
        except Exception as e:
            QMessageBox.critical(self, "CSV Error", f"Could not read CSV file:\n{e}")
            return

        if dlg.exec() == QDialog.Accepted:
            self.csvDatasets.append({
                "path": self._storeCsvPath(path),
                "mapping": dlg.get_mapping(),
                "max_rows": dlg.get_max_rows(),
            })
            self._refreshCsvTable()
            self.onEditorTextChanged()

    def editSelectedCsvDataset(self):
        rows = self.csvTable.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        ds = self.csvDatasets[idx]
        inputs, outputs = self._getDeclaredVars()
        if not inputs or not outputs:
            QMessageBox.information(self, "Define Variables First", "Declare INPUTS and OUTPUTS first.")
            return

        resolved = self._resolveCsvPath(ds["path"])
        if not os.path.exists(resolved):
            QMessageBox.warning(self, "Missing File", f"File not found:\n{resolved}")
            return

        try:
            dlg = CsvImportDialog(
                resolved, inputs, outputs,
                existing_mapping=ds["mapping"],
                existing_max_rows=ds["max_rows"],
                parent=self,
            )
        except Exception as e:
            QMessageBox.critical(self, "CSV Error", f"Could not read CSV file:\n{e}")
            return

        if dlg.exec() == QDialog.Accepted:
            ds["mapping"] = dlg.get_mapping()
            ds["max_rows"] = dlg.get_max_rows()
            self._refreshCsvTable()
            self.onEditorTextChanged()

    def removeSelectedCsvDataset(self):
        rows = self.csvTable.selectionModel().selectedRows()
        if not rows:
            return
        self.csvDatasets.pop(rows[0].row())
        self._refreshCsvTable()
        self.onEditorTextChanged()

    def _subnetwork_msg_to_graph(self, data: dict) -> dict:
        dim = data["num_inputs"]
        name = data["name"]
        return {
            "type": "matrix",
            "name": f"subnetwork:{name}",
            "rows": data["rows"],
            "cols": data["cols"],
            "num_inputs": dim,
            "num_outputs": 1,
            "input_names": data["input_names"],
            "output_names": [name],
            "quantities": [
                {
                    "name": name,
                    "type": "scalar",
                    "column_start": dim,
                    "column_count": 1,
                    "labels": [name],
                    "axes": [],
                }
            ],
            "data": data["data"],
        }

    def _activateSelectedGraphSource(self):
        source_key = self.graphSourceCombo.currentData() or "main"
        if source_key == "main":
            meta, mat = self.mainGraphMetadata, self.mainMat
        elif source_key.startswith("sub:"):
            sub_name = source_key[4:]
            entry = self.subnetworkGraphs.get(sub_name)
            if not entry:
                return
            meta, mat = entry["metadata"], entry["mat"]
        else:
            return

        if meta is None or mat.size() == 0:
            return

        self.graphMetadata = meta
        self.mat = mat

        self.visualizationSelector.blockSignals(True)
        self.contourScalarSelector.blockSignals(True)
        self.visualizationSelector.clear()
        self.contourScalarSelector.clear()

        for quantity in meta["quantities"]:
            self.visualizationSelector.addItem(quantity["name"], quantity)
            if quantity["type"] == "scalar":
                self.contourScalarSelector.addItem(quantity["name"], quantity)

        self.visualizationSelector.blockSignals(False)
        self.contourScalarSelector.blockSignals(False)

        self.visualizationSelector.setEnabled(True)
        has_scalars = self.contourScalarSelector.count() > 0
        is_grid_dim = meta["num_inputs"] in (2, 3)
        self.showContoursCheckBox.setEnabled(has_scalars and is_grid_dim)

        has_laplacian = any(
            q["type"] == "scalar" and q["name"].startswith("laplacian_")
            for q in meta["quantities"]
        )
        self.showSourceCheckBox.setEnabled(has_laplacian and is_grid_dim)

        in_names = ", ".join(meta["input_names"])
        self.queryPromptLabel.setText(f"Query ({in_names}):")
        self.queryInput.setPlaceholderText(f"e.g. {', '.join('0.5' for _ in meta['input_names'])}")
        self.queryButton.setEnabled(True)
        self.clearPointQuery(redraw=False)
        self.exportCsvButton.setEnabled(True)
        self.saveImageButton.setEnabled(True)

        self._cache_grid_data(meta, mat)
        self._populate_slice_controls(meta)
        self._last_view_is_3d = None
        self.updateOutputPlot(preserve_camera=False)


    def showLossGraph(self):
        self.graphStack.show()
        self.physicsEditorSplitter.hide()
        self.helpToggleButton.hide()
        self.errorWidget.hide()
        self.graphStack.setCurrentIndex(0)
        self.updateLossPlot()
        self.selectPhysicsButton.hide()
        self.physicsFileLabel.hide()
        self.loadProjectButton.hide()
        self.saveProjectButton.hide()
        self.contourScalarSelector.hide()
        self.densityLabel.hide()
        self.densitySlider.hide()
        self.showSourceCheckBox.hide()
        self.resetViewButton.hide()
        self.negateVectorCheckBox.hide()
        self.showContoursCheckBox.hide()
        self.visualizationSelector.hide()
        self.learnedParamsLabel.show()
        self.savePhysicsButton.hide()
        self.savePhysicsAsButton.hide()
        self.queryPromptLabel.hide()
        self.queryInput.hide()
        self.queryButton.hide()
        self.clearQueryButton.hide()
        self.queryResultBox.hide()
        self.flatHeatmapCheckBox.hide()
        self.showStreamlinesCheckBox.hide()
        self.exportCsvButton.hide()
        self.saveImageButton.hide()
        self.graphSourceCombo.hide()
        self.viewModeLabel.hide()
        self.viewModeCombo.hide()
        self.sliceControlsWidget.hide()

    def showOutputGraph(self):
        self.graphStack.show()
        self.physicsEditorSplitter.hide()
        self.helpToggleButton.hide()
        self.errorWidget.hide()
        self.graphStack.setCurrentIndex(1)
        self.updateOutputPlot(preserve_camera=False)
        self.selectPhysicsButton.hide()
        self.physicsFileLabel.hide()
        self.loadProjectButton.hide()
        self.saveProjectButton.hide()
        self.contourScalarSelector.show()
        self.densityLabel.show()
        self.densitySlider.show()
        self.showSourceCheckBox.show()
        self.resetViewButton.show()
        self.negateVectorCheckBox.show()
        self.showContoursCheckBox.show()
        self.visualizationSelector.show()
        self.learnedParamsLabel.show()
        self.savePhysicsButton.hide()
        self.savePhysicsAsButton.hide()
        self.queryPromptLabel.show()
        self.queryInput.show()
        self.queryButton.show()
        self.clearQueryButton.show()
        self.queryResultBox.show()
        self.flatHeatmapCheckBox.show()
        self.showStreamlinesCheckBox.show()
        self.exportCsvButton.show()
        self.saveImageButton.show()
        self.graphSourceCombo.show()
        self.viewModeLabel.show()
        self.viewModeCombo.show()
        self._updateSliceControlsVisibility()

    def showPhysicsFile(self):
        self.graphStack.hide()
        self.physicsEditorSplitter.show()
        self.helpToggleButton.show()
        self.errorWidget.hide()
        self.selectPhysicsButton.show()
        self.physicsFileLabel.show()
        self.loadProjectButton.show()
        self.saveProjectButton.show()
        self.contourScalarSelector.hide()
        self.densityLabel.hide()
        self.densitySlider.hide()
        self.showSourceCheckBox.hide()
        self.resetViewButton.hide()
        self.negateVectorCheckBox.hide()
        self.showContoursCheckBox.hide()
        self.visualizationSelector.hide()
        self.learnedParamsLabel.hide()
        self.savePhysicsButton.show()
        self.savePhysicsAsButton.show()
        self.queryPromptLabel.hide()
        self.queryInput.hide()
        self.queryButton.hide()
        self.clearQueryButton.hide()
        self.queryResultBox.hide()
        self.flatHeatmapCheckBox.hide()
        self.showStreamlinesCheckBox.hide()
        self.exportCsvButton.hide()
        self.saveImageButton.hide()
        self.graphSourceCombo.hide()
        self.viewModeLabel.hide()
        self.viewModeCombo.hide()
        self.sliceControlsWidget.hide()
        for box in self.sectionEditors.values():
            box.viewport().update()

    def showErrorViewer(self):
        self.graphStack.hide()
        self.physicsEditorSplitter.hide()
        self.helpToggleButton.hide()
        self.errorWidget.show()
        self.selectPhysicsButton.hide()
        self.physicsFileLabel.hide()
        self.loadProjectButton.hide()
        self.saveProjectButton.hide()
        self.contourScalarSelector.hide()
        self.densityLabel.hide()
        self.densitySlider.hide()
        self.showSourceCheckBox.hide()
        self.resetViewButton.hide()
        self.negateVectorCheckBox.hide()
        self.showContoursCheckBox.hide()
        self.visualizationSelector.hide()
        self.learnedParamsLabel.hide()
        self.savePhysicsButton.hide()
        self.savePhysicsAsButton.hide()
        self.queryPromptLabel.hide()
        self.queryInput.hide()
        self.queryButton.hide()
        self.clearQueryButton.hide()
        self.queryResultBox.hide()
        self.flatHeatmapCheckBox.hide()
        self.showStreamlinesCheckBox.hide()
        self.exportCsvButton.hide()
        self.saveImageButton.hide()
        self.graphSourceCombo.hide()
        self.viewModeLabel.hide()
        self.viewModeCombo.hide()
        self.sliceControlsWidget.hide()

    def readOutput(self):

        newData = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")

        self.outputBuffer += newData

        while "\n" in self.outputBuffer:

            line, self.outputBuffer = self.outputBuffer.split("\n", 1)

            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print("Invalid JSON:", line)
                continue

            self.processMessage(data)

    def processMessage(self, data):

        if data["type"] == "progress":

            epoch = data["epoch"]
            max_epochs = data.get("max_epochs", 0)
            physicsLoss = data["physics_loss"]
            boundaryLoss = data["boundary_loss"]
            valPhysicsLoss = data.get("val_physics_loss", physicsLoss)
            epochsPerSec = data.get("epochs_per_sec", 0.0)
            etaSeconds = data.get("eta_seconds", 0.0)
            currentLr = data.get("learning_rate", 0.0)

            self.epochData.append(epoch)
            self.physicsLossData.append(physicsLoss)
            self.boundaryLossData.append(boundaryLoss)
            self.valPhysicsLossData.append(valPhysicsLoss)
            if data.get("rar_active", False) and self.rarStartEpoch is None:
                self.rarStartEpoch = epoch
                self.rarMarkerLine = self.lossax.axvline(x=epoch, color="gray", linestyle=":", linewidth=1.5, label="RAD Sampling Start")
                self.updateLegend()

            self.updateLossPlot()

            self._etaAnchorSeconds = etaSeconds
            self._etaAnchorTimestamp = time.monotonic()
            epoch_str = f"{epoch}/{max_epochs}" if max_epochs else f"{epoch}"
            self._latestProgressFields = (
                epoch_str, epochsPerSec, currentLr, valPhysicsLoss, physicsLoss, boundaryLoss
            )
            self._refreshStatusWithCountdown()
            

        elif data["type"] == "complete":
            self._etaTickTimer.stop()
            self.status.setText("Training complete!")
        elif data["type"] == "matrix":
            self.status.setText("Received Matrix")
            mat = Matrix(data["data"], data["rows"], data["cols"])
            if data["name"] == "graph":
                self.mainMat = mat
                self.mainGraphMetadata = data
                self.graphSourceCombo.blockSignals(True)
                self.graphSourceCombo.setCurrentIndex(0)
                self.graphSourceCombo.blockSignals(False)
                self._activateSelectedGraphSource()
                self.status.setText("Received Graph")

        elif data["type"] == "subnetwork_graph":
            sub_name = data["name"]
            self.rawSubnetworkGraphs = [
                g for g in self.rawSubnetworkGraphs if g.get("name") != sub_name
            ]
            self.rawSubnetworkGraphs.append(data)
            converted = self._subnetwork_msg_to_graph(data)
            self.subnetworkGraphs[sub_name] = {
                "metadata": converted,
                "mat": Matrix(data["data"], data["rows"], data["cols"]),
            }
            key = f"sub:{sub_name}"
            self.graphSourceCombo.blockSignals(True)
            if self.graphSourceCombo.findData(key) == -1:
                self.graphSourceCombo.addItem(f"Subnetwork: {sub_name}", key)
            self.graphSourceCombo.setEnabled(self.graphSourceCombo.count() > 1)
            self.graphSourceCombo.blockSignals(False)

        elif data["type"] == "param":
            self.learnedParams[data["name"]] = data["value"]
            self._updateLearnedParamsLabel()
        elif data["type"] == "model":
            self.modelData = data
            self.learnedParams.update(data.get("trainable_constants", {}))
            self._updateLearnedParamsLabel()
            self.saveProjectButton.setEnabled(self.mainGraphMetadata is not None)
            self.status.setText("Training complete - model ready to save or query")
            self._modelPhysicsSource = self.serializePhysicsSections()
        

    def saveProject(self):
        if self.mainGraphMetadata is None or self.modelData is None:
            QMessageBox.warning(self, "Nothing to Save", "Train or load a model before saving.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PINN Project", "", "PINN Project (*.pinn)")

        if not path:
            return
        if not path.endswith(".pinn"):
            path += ".pinn"

        project = {
            "version": 2,
            "physics_source": self.physicsSource,
            "loss_history": {
                "epochs": self.epochData,
                "physics_loss": self.physicsLossData,
                "boundary_loss": self.boundaryLossData,
                "val_physics_loss": self.valPhysicsLossData,
                "rar_start_epoch": self.rarStartEpoch,
            },
            "graph": self.mainGraphMetadata,
            "subnetwork_graphs": self.rawSubnetworkGraphs,
            "model": self.modelData,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(project, f)

        self.status.setText(f"Saved project to {path}")

    def loadProject(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load PINN Project", "", "PINN Project (*.pinn)")
        if not path:
            return

        with open(path, "r", encoding="utf-8") as f:
            project = json.load(f)

        self.selectedPhysicsFile = None
        self.physicsSource = project["physics_source"]
        self.populatePhysicsSections(self.physicsSource)
        self._modelPhysicsSource = self.serializePhysicsSections()
        self.modelData = project["model"]
        self.learnedParams = dict(self.modelData.get("trainable_constants", {}))
        self._updateLearnedParamsLabel()

        history = project["loss_history"]
        self.epochData = history["epochs"]
        self.physicsLossData = history["physics_loss"]
        self.boundaryLossData = history["boundary_loss"]
        self.valPhysicsLossData = history["val_physics_loss"]
        self.rarStartEpoch = history.get("rar_start_epoch")

        if self.rarMarkerLine is not None:
            self.rarMarkerLine.remove()
            self.rarMarkerLine = None
        if self.rarStartEpoch is not None:
            self.rarMarkerLine = self.lossax.axvline(x=self.rarStartEpoch, color="gray", linestyle=":", linewidth=1.5, label="RAD Sampling Start")

        self.updateLegend()
        self.updateLossPlot()

        self.subnetworkGraphs.clear()
        self.rawSubnetworkGraphs.clear()
        self.graphSourceCombo.blockSignals(True)
        self.graphSourceCombo.clear()
        self.graphSourceCombo.addItem("Main Network", "main")
        self.graphSourceCombo.setEnabled(False)
        self.graphSourceCombo.blockSignals(False)
        
        self.processMessage(project["graph"])
        for sg in project.get("subnetwork_graphs", []):
            self.processMessage(sg)
        self.saveProjectButton.setEnabled(self.modelData is not None and self.mainGraphMetadata is not None)
        self.physicsFileLabel.setText(f"Project: {path}")
        self.status.setText(f"Loaded project: {path}")

    def selectPhysicsFile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Physics Definition", "", "Physics Files (*.physics);;All Files (*)")

        if path:
            self.selectedPhysicsFile = path
            self.physicsFileLabel.setText(f"File: {path}")
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.populatePhysicsSections(content)
            except OSError as e:
                QMessageBox.critical(self, "File Error", f"Could not read physics file:\n{e}")
        self._invalidateStaleModel()
    def updateLossPlot(self):
        self.boundaryLine.set_data(self.epochData, self.boundaryLossData)
        self.valLine.set_data(self.epochData, self.valPhysicsLossData)
        self.physicsLine.set_data(self.epochData, self.physicsLossData)

        has_boundary = any(b > 0 for b in self.boundaryLossData)
        if self.boundaryLine.get_visible() != has_boundary:
            self.boundaryLine.set_visible(has_boundary)
            self.updateLegend()
        
        self.lossax.relim()
        self.lossax.autoscale_view()
        self.losscanvas.draw_idle()


    def _estimate_point_spacing(self, pts: np.ndarray, diag: float) -> float:
        n = len(pts)
        if n < 2:
            return 0.08 * diag
        probe_idx = np.linspace(0, n - 1, min(n, 64), dtype=int)
        nn_dists = []
        for i in probe_idx:
            d2 = np.sum((pts - pts[i]) ** 2, axis=1)
            d2[d2 <= 1e-24] = np.inf
            nearest = float(np.min(d2))
            if np.isfinite(nearest):
                nn_dists.append(np.sqrt(nearest))
        if not nn_dists:
            return 0.08 * diag
        return float(np.median(nn_dists))

    def _build_vector_glyphs(
        self,
        pts_scaled: np.ndarray,
        vecs: np.ndarray,
        magnitude: np.ndarray,
        scaled_bounds,
        ref_mag: float,
        mag_label: str,
        is_2d: bool,
    ):
        cloud = pv.PolyData(pts_scaled)
        cloud["vectors"] = vecs
        cloud[mag_label] = magnitude

        dz = 0.0 if is_2d else (scaled_bounds[5] - scaled_bounds[4])
        diag = float(np.sqrt(
            (scaled_bounds[1] - scaled_bounds[0]) ** 2
            + (scaled_bounds[3] - scaled_bounds[2]) ** 2
            + dz ** 2
        )) or 1.0

        spacing = self._estimate_point_spacing(pts_scaled, diag)
        target_len = float(np.clip(1.15 * spacing, 0.038 * diag, 0.095 * diag))

        # Keep arrow lengths readable across wide dynamic ranges; color stays exact
        safe_ref = ref_mag if ref_mag > 1e-12 else float(np.max(magnitude))
        if safe_ref <= 1e-12:
            safe_ref = 1.0
        cloud["glyph_mag"] = np.clip(magnitude, 0.45 * safe_ref, 1.3 * safe_ref)

        scale_factor = target_len / safe_ref
        self._currentVectorScaleFactor = scale_factor

        arrow_geom = pv.Arrow(
            tip_length=0.30,
            tip_radius=0.14,
            shaft_radius=0.055,
            tip_resolution=6,
            shaft_resolution=6,
        )
        return cloud.glyph(
            orient="vectors",
            scale="glyph_mag",
            factor=scale_factor,
            geom=arrow_geom,
        )

    def queryPointFromSamples(self, coords: list[float]) -> dict:
        """
        Estimates all graph quantities at `coords` by interpolating `self.mat`.
        Uses exact multilinear interpolation on 1D-3D grids and normalized k-NN
        inverse-distance weighting on 4D+ scattered point clouds.
        """
        if self.mat.size() == 0 or self.graphMetadata is None:
            raise ValueError("No evaluated graph data available.")

        num_inputs = self.graphMetadata["num_inputs"]
        if len(coords) != num_inputs:
            raise ValueError(f"Expected {num_inputs} coordinates, got {len(coords)}.")

        rows = self.mat.getRows()
        cols = self.mat.getCols()
        table = np.asarray(self.mat.data, dtype=np.float64).reshape((rows, cols))
        q = np.asarray(coords, dtype=np.float64)

        # Check whether the first `num_inputs` columns form a Cartesian grid (1D-3D)
        unique_axes = [np.unique(table[:, d]) for d in range(num_inputs)]
        grid_shape = tuple(len(u) for u in unique_axes)
        is_grid = all(n >= 2 for n in grid_shape) and int(np.prod(grid_shape)) == rows

        if is_grid:
            # Domain::generateGrid() increments the last axis fastest (C-order)
            grid = table.reshape((*grid_shape, cols))
            slices = []
            weights = []
            for d in range(num_inputs):
                ax = unique_axes[d]
                idx = int(np.clip(np.searchsorted(ax, q[d], side="right") - 1, 0, len(ax) - 2))
                denom = ax[idx + 1] - ax[idx]
                t = float(np.clip((q[d] - ax[idx]) / denom, 0.0, 1.0)) if denom > 0 else 0.0
                slices.append(slice(idx, idx + 2))
                weights.append(t)

            # Extract the 2^d surrounding hypercube corners and collapse one axis at a time
            cell = grid[tuple(slices)]
            for t in weights:
                cell = (1.0 - t) * cell[0] + t * cell[1]
            interpolated_row = cell
        else:
            # 4D+ scattered points: normalize each axis by its span before distance lookup
            pts = table[:, :num_inputs]
            spans = np.ptp(pts, axis=0)
            spans = np.where(spans > 1e-12, spans, 1.0)

            dists = np.linalg.norm((pts - q[None, :]) / spans[None, :], axis=1)
            exact = np.where(dists < 1e-12)[0]
            if len(exact) > 0:
                interpolated_row = table[exact[0]]
            else:
                k = min(16, rows)
                nn_idx = np.argpartition(dists, k - 1)[:k]
                w = 1.0 / (dists[nn_idx] ** 2)
                w /= np.sum(w)
                interpolated_row = w @ table[nn_idx]

        # Package results by quantity name
        results = {}
        for qty in self.graphMetadata["quantities"]:
            start = qty["column_start"]
            count = qty["column_count"]
            if count == 1:
                results[qty["name"]] = float(interpolated_row[start])
            else:
                results[qty["name"]] = interpolated_row[start : start + count].tolist()
        return results
    def runPointQuery(self):
        if self.mat.size() == 0 or self.graphMetadata is None:
            return

        raw = self.queryInput.text().replace(",", " ").split()
        num_inputs = self.graphMetadata["num_inputs"]
        input_names = self.graphMetadata["input_names"]

        if not raw:
            self.status.setText(f"Enter {num_inputs} coordinate(s): {', '.join(input_names)}")
            return

        try:
            coords = [float(tok) for tok in raw]
        except ValueError:
            QMessageBox.warning(self, "Invalid Coordinates", "Enter numeric values separated by commas or spaces.")
            return

        if len(coords) != num_inputs:
            QMessageBox.warning(
                self,
                "Dimension Mismatch",
                f"Expected {num_inputs} coordinate(s) for ({', '.join(input_names)}), got {len(coords)}.",
            )
            return

        try:
            is_main = (self.graphSourceCombo.currentData() or "main") == "main"
            use_live_eval = is_main and self.modelData is not None
            results = self._evaluateModelAtPoint(coords) if use_live_eval else self.queryPointFromSamples(coords)
        except Exception as e:
            QMessageBox.warning(self, "Query Error", str(e))
            return

        self._queriedPoint = coords
        self._queriedResults = results
        self.clearQueryButton.setEnabled(True)

        coord_str = ", ".join(f"{name}={val:.6g}" for name, val in zip(input_names, coords))
        parts = []
        for qty in self.graphMetadata["quantities"]:
            qname = qty["name"]
            val = results[qname]
            if isinstance(val, list):
                vec_str = ", ".join(f"{v:.6g}" for v in val)
                parts.append(f"{qname} = [{vec_str}]")
            else:
                parts.append(f"{qname} = {val:.6g}")

        self.queryResultBox.setPlainText(f"({coord_str})  →  " + "  |  ".join(parts))
        self.status.setText(f"Queried ({coord_str})")
        self.updateOutputPlot(preserve_camera=True)

    def clearPointQuery(self, redraw=True):
        self._queriedPoint = None
        self._queriedResults = None
        self.clearQueryButton.setEnabled(False)
        self.queryResultBox.clear()
        if redraw and self.mat.size() > 0 and self.graphMetadata is not None:
            self.updateOutputPlot(preserve_camera=True)

    def _is_gradient_quantity(self, quantity: dict) -> bool:
        name = quantity.get("name", "")
        if name.startswith("gradient_"):
            return True
        # Matches 1D gradient names emitted by printGraphJSON (e.g. "dy_dx")
        return (
            quantity.get("type") == "scalar"
            and self.graphMetadata is not None
            and self.graphMetadata.get("num_inputs") == 1
            and name.startswith("d")
            and "_d" in name
            and not name.startswith("d2")
        )

    def _add_3d_query_crosshair(self, center: tuple[float, float, float], bounds):
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        cx, cy, cz = center
        segments = [
            ((xmin, cy, cz), (xmax, cy, cz)),
            ((cx, ymin, cz), (cx, ymax, cz)),
            ((cx, cy, zmin), (cx, cy, zmax)),
        ]
        for idx, (p0, p1) in enumerate(segments):
            if np.linalg.norm(np.subtract(p1, p0)) > 1e-12:
                line = pv.Line(p0, p1)
                self.plotter.add_mesh(
                    line,
                    color="#e53935",
                    line_width=1.5,
                    opacity=0.65,
                    lighting=False,
                    name=f"query_crosshair_{idx}",
                )

    def _drawQueryMarker(self, coords: list[float], raw_bounds=None, display_scale=None, free_axes=None, fixed_axes=None):
        quantity = self.visualizationSelector.currentData()
        if quantity is None or self.graphMetadata is None:
            return

        if fixed_axes and not self._is_query_on_slice(coords, fixed_axes):
            return

        num_inputs = self.graphMetadata["num_inputs"]
        eff_axes = free_axes if free_axes is not None else list(range(num_inputs))
        eff_dim = len(eff_axes)

        results = self._queriedResults
        if results is None:
            try:
                results = self.queryPointFromSamples(coords)
            except Exception:
                return

        scale_xyz = display_scale if display_scale is not None else (1.0, 1.0, 1.0)
        scx, scy, scz = scale_xyz
        base_bounds = raw_bounds if raw_bounds is not None else self.plotter.bounds
        b = self._scale_bounds(base_bounds, scale_xyz)
        diag = float(np.sqrt((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2 + (b[5] - b[4]) ** 2))
        if diag <= 1e-12:
            diag = 1.0

        qtype = quantity["type"]
        qname = quantity["name"]
        negate = self.negateVectorCheckBox.isChecked()

        if qtype == "scalar":
            val = float(results[qname])
            if eff_dim == 1:
                center = (coords[eff_axes[0]] * scx, val * scy, 0.0)
            elif eff_dim == 2:
                z_val = (1e-4 * diag) if self.flatHeatmapCheckBox.isChecked() else (val * scz)
                center = (coords[eff_axes[0]] * scx, coords[eff_axes[1]] * scy, z_val)
                if not self.flatHeatmapCheckBox.isChecked():
                    drop_line = pv.Line((coords[eff_axes[0]] * scx, coords[eff_axes[1]] * scy, b[4]), center)
                    self.plotter.add_mesh(
                        drop_line, color="#e53935", line_width=2.0,
                        opacity=0.8, lighting=False, name="query_dropline",
                    )
            elif eff_dim == 3:
                center = (coords[eff_axes[0]] * scx, coords[eff_axes[1]] * scy, coords[eff_axes[2]] * scz)
                self._add_3d_query_crosshair(center, b)
            else:
                return

            pt_cloud = pv.PolyData([center])
            self.plotter.add_mesh(
                pt_cloud, color="#e53935", render_points_as_spheres=True,
                point_size=16 if self.is_3d_view else 14, lighting=False, name="query_marker",
            )

            if self._is_gradient_quantity(quantity) and abs(val) > 1e-12 and not fixed_axes:
                grad_val = -val if negate else val
                direction = (1.0 if grad_val >= 0 else -1.0, 0.0, 0.0)
                scale = self._currentVectorScaleFactor or (0.08 * diag / max(abs(grad_val), 1e-12))
                arrow_len = float(np.clip(abs(grad_val) * scale, 0.05 * diag, 0.14 * diag))
                arrow = pv.Arrow(
                    start=center, direction=direction, tip_length=0.30,
                    tip_radius=0.14, shaft_radius=0.055, scale=arrow_len,
                )
                self.plotter.add_mesh(arrow, color="#e53935", lighting=False, name="query_arrow")

        elif qtype == "vector":
            axes = quantity["axes"]
            raw_vec = np.asarray(results[qname], dtype=np.float64)
            if negate:
                raw_vec = -raw_vec

            if fixed_axes:
                if eff_dim == 1:
                    mag = float(np.linalg.norm(raw_vec))
                    center = (coords[eff_axes[0]] * scx, mag * scy, 0.0)
                    self.plotter.add_mesh(
                        pv.PolyData([center]), color="#e53935",
                        render_points_as_spheres=True, point_size=14, lighting=False, name="query_marker",
                    )
                    return
                elif eff_dim == 2:
                    a0, a1 = eff_axes
                    axis_to_comp = {ax: i for i, ax in enumerate(axes)}
                    v0 = float(raw_vec[axis_to_comp[a0]]) if a0 in axis_to_comp else 0.0
                    v1 = float(raw_vec[axis_to_comp[a1]]) if a1 in axis_to_comp else 0.0
                    center = (coords[a0] * scx, coords[a1] * scy, 1e-4 * diag)
                    disp_dir = np.array([v0, v1, 0.0], dtype=np.float64)
                    mag = float(np.hypot(v0, v1))
                    is_3d_arrow = False
                else:
                    return
            else:
                if len(axes) == 2:
                    center = (coords[axes[0]] * scx, coords[axes[1]] * scy, 1e-4 * diag)
                    disp_dir = np.array([raw_vec[0], raw_vec[1], 0.0], dtype=np.float64)
                    is_3d_arrow = False
                elif len(axes) == 3:
                    center = (coords[axes[0]] * scx, coords[axes[1]] * scy, coords[axes[2]] * scz)
                    disp_dir = np.array([raw_vec[0], raw_vec[1], raw_vec[2]], dtype=np.float64)
                    self._add_3d_query_crosshair(center, b)
                    is_3d_arrow = True
                else:
                    return
                mag = float(np.linalg.norm(raw_vec))

            self.plotter.add_mesh(
                pv.PolyData([center]), color="#e53935", render_points_as_spheres=True,
                point_size=14 if is_3d_arrow else 10, lighting=False, name="query_marker",
            )

            if mag > 1e-12 and np.linalg.norm(disp_dir) > 1e-12:
                # Vector block:
                scale = (
                    self._currentVectorScaleFactor
                    if self._currentVectorScaleFactor is not None
                    else (0.08 * diag / mag)
                )
                arrow_len = float(np.clip(mag * scale, 0.05 * diag, 0.14 * diag))
                arrow = pv.Arrow(
                    start=center, direction=tuple(disp_dir), tip_length=0.30,
                    tip_radius=0.16 if is_3d_arrow else 0.14,
                    shaft_radius=0.065 if is_3d_arrow else 0.055,
                    scale=arrow_len,
                )
                self.plotter.add_mesh(arrow, color="#e53935", lighting=False, name="query_arrow")

    def _add_contour_overlay(
        self, numInputs, scalar_qty, warp_2d=False, has_existing_scalar_bar=False,
        monochrome_2d=False, display_scale=None, free_axes=None, fixed_axes=None,
    ):
        col_idx = scalar_qty["column_start"]
        vmin, vmax = self._get_col_bounds(col_idx)
        if np.isclose(vmin, vmax):
            return

        levels = np.linspace(vmin, vmax, 10)[1:-1]
        name = scalar_qty["name"]
        eff_dim = len(free_axes) if free_axes is not None else numInputs

        if fixed_axes and eff_dim == 2:
            grid, _ = self._build_slice_2d_grid(
                free_axes, fixed_axes,
                scalar_values=self._sliceTableGrid[..., col_idx],
                scalar_name=name, warp_2d=warp_2d,
            )
        else:
            values = np.asarray(self.mat.getCol(col_idx), dtype=np.float64)
            grid, _ = self._build_structured_grid(
                numInputs, scalar_values=values, scalar_name=name, warp_2d=warp_2d
            )
        if grid is None:
            return

        contours = grid.contour(isosurfaces=levels, scalars=name)
        if contours.n_points == 0:
            return

        actor = None
        if eff_dim == 2:
            if monochrome_2d:
                actor = self.plotter.add_mesh(contours, color="black", line_width=2.5, lighting=False)
            else:
                bar_args = {
                    "title": name, "vertical": True,
                    "position_x": 0.03 if has_existing_scalar_bar else 0.88,
                    "position_y": 0.2, "width": 0.06, "height": 0.6,
                    "color": "black", "title_font_size": 12, "label_font_size": 10,
                }
                actor = self.plotter.add_mesh(
                    contours, scalars=name, cmap="plasma", clim=(vmin, vmax),
                    line_width=3, lighting=False, show_scalar_bar=True, scalar_bar_args=bar_args,
                )
        elif eff_dim == 3:
            bar_args = {
                "title": name, "vertical": True,
                "position_x": 0.03 if has_existing_scalar_bar else 0.88,
                "position_y": 0.2, "width": 0.06, "height": 0.6,
                "color": "white", "title_font_size": 12, "label_font_size": 10,
            }
            actor = self.plotter.add_mesh(
                contours, scalars=name,
                cmap="plasma" if has_existing_scalar_bar else "viridis",
                clim=(vmin, vmax), opacity=0.32, smooth_shading=True,
                show_scalar_bar=True, scalar_bar_args=bar_args,
            )

        if actor is not None and display_scale is not None:
            actor.SetScale(*display_scale)

    def _add_source_object_overlay(self, numInputs, display_scale=None, free_axes=None, fixed_axes=None):
        """Extracts the 50% isosurface/outline of |laplacian_*| from the full-resolution grid."""
        lap_qty = next(
            (q for q in self.graphMetadata["quantities"]
             if q["type"] == "scalar" and q["name"].startswith("laplacian_")),
            None,
        )
        if lap_qty is None:
            return

        col_idx = lap_qty["column_start"]
        rho = np.abs(np.asarray(self.mat.getCol(col_idx), dtype=np.float64))
        max_rho = float(np.max(rho))
        if max_rho <= 1e-12:
            return

        eff_dim = len(free_axes) if free_axes is not None else numInputs
        if fixed_axes and eff_dim == 2:
            rho_nd = np.abs(self._sliceTableGrid[..., col_idx])
            grid, _ = self._build_slice_2d_grid(
                free_axes, fixed_axes, scalar_values=rho_nd,
                scalar_name="__source_density", warp_2d=False,
            )
        else:
            grid, _ = self._build_structured_grid(
                numInputs, scalar_values=rho, scalar_name="__source_density", warp_2d=False
            )
        if grid is None:
            return

        iso = grid.contour(isosurfaces=[0.5 * max_rho], scalars="__source_density")
        if iso.n_points == 0:
            return

        actor = None
        if eff_dim == 2:
            actor = self.plotter.add_mesh(iso, color="#e6550d", line_width=4, lighting=False)
        elif eff_dim == 3:
            actor = self.plotter.add_mesh(iso, color="#e6550d", opacity=0.65, smooth_shading=True)

        if actor is not None and display_scale is not None:
            actor.SetScale(*display_scale)

    def _configure_view_mode(self):
        if self.is_3d_view:
            self.plotter.enable_trackball_style()
            self.plotter.disable_parallel_projection()
            self.plotter.view_isometric()
        else:
            self.plotter.enable_2d_style()
            self.plotter.view_xy()
            self.plotter.enable_parallel_projection()

    def resetOutputView(self):
        self._configure_view_mode()
        self.plotter.reset_camera()
        self.plotter.camera.zoom(0.75)

    def _cache_grid_data(self, meta, mat):
        self._isCartesianGrid = False
        self._gridAxes = []
        self._gridShape = ()
        self._sliceTableGrid = None
        self._colBoundsCache = {}

        if meta is None or mat.size() == 0:
            return

        num_inputs = meta["num_inputs"]
        rows = mat.getRows()
        cols = mat.getCols()
        table = np.asarray(mat.data, dtype=np.float64).reshape((rows, cols))

        for c in range(cols):
            col = table[:, c]
            self._colBoundsCache[c] = (float(np.min(col)), float(np.max(col)))

        if num_inputs in (2, 3):
            unique_axes = [np.unique(table[:, d]) for d in range(num_inputs)]
            grid_shape = tuple(len(u) for u in unique_axes)
            if all(n >= 2 for n in grid_shape) and int(np.prod(grid_shape)) == rows:
                # Matches Domain::generateGrid() C-order (last axis increments fastest)
                self._isCartesianGrid = True
                self._gridAxes = unique_axes
                self._gridShape = grid_shape
                self._sliceTableGrid = table.reshape((*grid_shape, cols))

    def _get_col_bounds(self, col_idx: int) -> tuple[float, float]:
        if col_idx in self._colBoundsCache:
            return self._colBoundsCache[col_idx]
        col = np.asarray(self.mat.getCol(col_idx), dtype=np.float64)
        bounds = (float(np.min(col)), float(np.max(col)))
        self._colBoundsCache[col_idx] = bounds
        return bounds

    def _populate_slice_controls(self, meta):
        self._sliceDebounceTimer.stop()
        num_inputs = meta["num_inputs"]
        input_names = meta["input_names"]

        self.viewModeCombo.blockSignals(True)
        self.viewModeCombo.clear()
        if num_inputs == 1:
            self.viewModeCombo.addItem("Full (2D Curve)", "full")
            self.viewModeCombo.setEnabled(False)
        elif num_inputs == 2:
            self.viewModeCombo.addItem("Full (3D Surface)", "full")
            self.viewModeCombo.addItem("2D Slice (1 constant)", "slice_2d")
            self.viewModeCombo.setEnabled(self._isCartesianGrid)
        elif num_inputs == 3:
            self.viewModeCombo.addItem("Full (3D Volume)", "full")
            self.viewModeCombo.addItem("3D Slice (1 constant)", "slice_3d")
            self.viewModeCombo.addItem("2D Slice (2 constants)", "slice_2d")
            self.viewModeCombo.setEnabled(self._isCartesianGrid)
        else:
            self.viewModeCombo.addItem("Full", "full")
            self.viewModeCombo.setEnabled(False)
        self.viewModeCombo.setCurrentIndex(0)
        self.viewModeCombo.blockSignals(False)

        self._sliceAxisValues = {}
        if self._isCartesianGrid and num_inputs in (2, 3):
            default_axes = [num_inputs - 1, num_inputs - 2]
            self._slicePrevAxes = list(default_axes)
            for slot_idx in range(2):
                combo = self.sliceAxisCombos[slot_idx]
                combo.blockSignals(True)
                combo.clear()
                for ax_idx, name in enumerate(input_names):
                    combo.addItem(name, ax_idx)
                combo.setCurrentIndex(default_axes[slot_idx])
                combo.blockSignals(False)
                self._configure_slice_slider_for_axis(slot_idx, default_axes[slot_idx])

        self._updateSliceControlsVisibility()

    def _configure_slice_slider_for_axis(self, slot_idx: int, axis_idx: int):
        if not self._isCartesianGrid or axis_idx >= len(self._gridAxes):
            return
        vals = self._gridAxes[axis_idx]
        default_pos = len(vals) // 2
        pos = int(np.clip(self._sliceAxisValues.get(axis_idx, default_pos), 0, len(vals) - 1))
        self._sliceAxisValues[axis_idx] = pos

        slider = self.sliceSliders[slot_idx]
        slider.blockSignals(True)
        slider.setRange(0, len(vals) - 1)
        slider.setValue(pos)
        slider.blockSignals(False)
        self._update_slice_value_label(slot_idx, axis_idx, pos)

    def _update_slice_value_label(self, slot_idx: int, axis_idx: int, pos: int):
        if not self._isCartesianGrid or self.graphMetadata is None:
            self.sliceValueLabels[slot_idx].setText("-")
            return
        vals = self._gridAxes[axis_idx]
        name = self.graphMetadata["input_names"][axis_idx]
        self.sliceValueLabels[slot_idx].setText(f"{name} = {vals[pos]:.4g}  ({pos + 1}/{len(vals)})")

    def _get_required_fixed_count(self, num_inputs: int, mode: str) -> int:
        if mode == "full" or not self._isCartesianGrid:
            return 0
        if num_inputs == 2 and mode == "slice_2d":
            return 1
        if num_inputs == 3 and mode == "slice_3d":
            return 1
        if num_inputs == 3 and mode == "slice_2d":
            return 2
        return 0

    def _updateSliceControlsVisibility(self):
        if self.graphMetadata is None or self.graphStack.currentIndex() != 1:
            self.sliceControlsWidget.hide()
            return
        mode = self.viewModeCombo.currentData() or "full"
        fixed_count = self._get_required_fixed_count(self.graphMetadata["num_inputs"], mode)
        self.sliceControlsWidget.setVisible(fixed_count > 0)
        self.sliceSlotWidgets[0].setVisible(fixed_count >= 1)
        self.sliceSlotWidgets[1].setVisible(fixed_count >= 2)

    def _onViewModeChanged(self):
        self._sliceDebounceTimer.stop()
        self._updateSliceControlsVisibility()
        self.updateOutputPlot(preserve_camera=False)

    def _onSliceAxisChanged(self, slot_idx: int):
        if not self._isCartesianGrid or self.graphMetadata is None:
            return
        combo = self.sliceAxisCombos[slot_idx]
        new_axis = combo.currentData()
        if new_axis is None:
            return

        # Keep both constant sliders locked to distinct input axes by swapping on collision
        other_idx = 1 - slot_idx
        prev_axis = self._slicePrevAxes[slot_idx]
        other_combo = self.sliceAxisCombos[other_idx]
        if other_combo.currentData() == new_axis and prev_axis != new_axis:
            other_combo.blockSignals(True)
            other_pos = other_combo.findData(prev_axis)
            if other_pos != -1:
                other_combo.setCurrentIndex(other_pos)
            other_combo.blockSignals(False)
            self._slicePrevAxes[other_idx] = prev_axis
            self._configure_slice_slider_for_axis(other_idx, prev_axis)

        self._slicePrevAxes[slot_idx] = new_axis
        self._configure_slice_slider_for_axis(slot_idx, new_axis)
        self.updateOutputPlot(preserve_camera=False)

    def _onSliceSliderChanged(self, slot_idx: int, value: int):
        if not self._isCartesianGrid:
            return
        axis_idx = self.sliceAxisCombos[slot_idx].currentData()
        if axis_idx is None:
            return
        self._sliceAxisValues[axis_idx] = value
        self._update_slice_value_label(slot_idx, axis_idx, value)
        self._sliceDebounceTimer.start()

    def _get_slice_config(self, num_inputs: int):
        """Returns (mode, fixed_axes_dict, free_axes_list)."""
        mode = self.viewModeCombo.currentData() or "full"
        fixed_count = self._get_required_fixed_count(num_inputs, mode)
        if fixed_count == 0:
            return "full", {}, list(range(num_inputs))

        fixed_axes = {}
        for slot_idx in range(fixed_count):
            ax = self.sliceAxisCombos[slot_idx].currentData()
            if ax is None or ax >= num_inputs:
                continue
            pos = int(np.clip(self.sliceSliders[slot_idx].value(), 0, len(self._gridAxes[ax]) - 1))
            fixed_axes[ax] = pos

        free_axes = [a for a in range(num_inputs) if a not in fixed_axes]
        return mode, fixed_axes, free_axes

    def _format_slice_title(self, base_title: str, input_names: list[str], fixed_axes: dict) -> str:
        if not fixed_axes:
            return base_title
        parts = [f"{input_names[ax]}={self._gridAxes[ax][idx]:.4g}" for ax, idx in sorted(fixed_axes.items())]
        return f"{base_title}  ({', '.join(parts)})"

    def _build_slice_2d_grid(self, free_axes, fixed_axes, scalar_values=None, scalar_name="scalar", warp_2d=False):
        if not self._isCartesianGrid or self._sliceTableGrid is None:
            return None, None
        a0, a1 = free_axes
        u0, u1 = self._gridAxes[a0], self._gridAxes[a1]
        X, Y = np.meshgrid(u0, u1, indexing="ij")
        if scalar_values is not None:
            slicer = [slice(None)] * len(self._gridAxes)
            for ax, idx in fixed_axes.items():
                slicer[ax] = idx
            V2d = scalar_values[tuple(slicer)]
            Z = V2d if warp_2d else np.zeros_like(X)
            grid = pv.StructuredGrid(X, Y, Z)
            grid[scalar_name] = V2d.ravel(order="F")
        else:
            grid = pv.StructuredGrid(X, Y, np.zeros_like(X))
        return grid, (u0, u1)

    def _extract_slice_1d(self, free_axis: int, fixed_axes: dict, col_idx: int):
        if not self._isCartesianGrid or self._sliceTableGrid is None:
            return None, None
        slicer = [slice(None)] * len(self._gridAxes)
        for ax, idx in fixed_axes.items():
            slicer[ax] = idx
        return self._gridAxes[free_axis], self._sliceTableGrid[..., col_idx][tuple(slicer)]

    def _get_2d_subsample_indices(self, nx: int, ny: int):
        total = nx * ny
        pct = self.densitySlider.value()
        if pct >= 100 or total <= 2:
            return np.arange(total, dtype=int)
        target_total = max(2, int(round(total * (pct / 100.0))))
        per_axis = max(2, int(round(target_total ** 0.5)))
        ix = np.unique(np.round(np.linspace(0, nx - 1, min(nx, per_axis))).astype(int))
        iy = np.unique(np.round(np.linspace(0, ny - 1, min(ny, per_axis))).astype(int))
        grid_idx = np.arange(total, dtype=int).reshape((nx, ny))
        return grid_idx[np.ix_(ix, iy)].ravel()

    def _is_query_on_slice(self, coords: list[float], fixed_axes: dict) -> bool:
        if not fixed_axes:
            return True
        for ax, idx in fixed_axes.items():
            vals = self._gridAxes[ax]
            target = float(vals[idx])
            step = float(np.median(np.diff(vals))) if len(vals) > 1 else 1.0
            if abs(coords[ax] - target) > 0.51 * max(abs(step), 1e-12):
                return False
        return True

    def _build_structured_grid(self, numInputs, scalar_values=None, scalar_name="scalar", warp_2d=False):
        if numInputs == 2:
            x = np.asarray(self.mat.getCol(0), dtype=np.float64)
            y = np.asarray(self.mat.getCol(1), dtype=np.float64)
            ux, uy = np.unique(x), np.unique(y)
            nx, ny = len(ux), len(uy)
            if nx < 2 or ny < 2 or nx * ny != len(x):
                return None, None
            X, Y = np.meshgrid(ux, uy, indexing="ij")
            if scalar_values is not None:
                V2d = scalar_values.reshape((nx, ny))
                Z = V2d if warp_2d else np.zeros_like(X)
                grid = pv.StructuredGrid(X, Y, Z)
                grid[scalar_name] = V2d.ravel(order="F")
            else:
                grid = pv.StructuredGrid(X, Y, np.zeros_like(X))
            return grid, (ux, uy)

        elif numInputs == 3:
            x = np.asarray(self.mat.getCol(0), dtype=np.float64)
            y = np.asarray(self.mat.getCol(1), dtype=np.float64)
            z = np.asarray(self.mat.getCol(2), dtype=np.float64)
            ux, uy, uz = np.unique(x), np.unique(y), np.unique(z)
            nx, ny, nz = len(ux), len(uy), len(uz)
            if nx < 2 or ny < 2 or nz < 2 or nx * ny * nz != len(x):
                return None, None
            X, Y, Z = np.meshgrid(ux, uy, uz, indexing="ij")
            grid = pv.StructuredGrid(X, Y, Z)
            if scalar_values is not None:
                V3d = scalar_values.reshape((nx, ny, nz))
                grid[scalar_name] = V3d.ravel(order="F")
            return grid, (ux, uy, uz)

        return None, None

    def _add_vector_streamlines(self, count, start, negate, sub_idx, display_scale=None):
        if count == 2:
            grid, axis_arrays = self._build_structured_grid(2)
            if grid is None:
                return False
            shape = tuple(len(ax) for ax in axis_arrays)
        elif count == 3:
            x = np.asarray(self.mat.getCol(0), dtype=np.float64)
            y = np.asarray(self.mat.getCol(1), dtype=np.float64)
            z = np.asarray(self.mat.getCol(2), dtype=np.float64)
            ux, uy, uz = np.unique(x), np.unique(y), np.unique(z)
            nx, ny, nz = len(ux), len(uy), len(uz)
            if nx < 2 or ny < 2 or nz < 2 or nx * ny * nz != len(x):
                return False
            grid = pv.RectilinearGrid(ux, uy, uz)
            shape = (nx, ny, nz)
        else:
            return False

        raw_comps = [np.asarray(self.mat.getCol(start + i), dtype=np.float64) for i in range(count)]
        raw_mag = np.sqrt(sum(c ** 2 for c in raw_comps))

        comps = [c.reshape(shape).ravel(order="F") for c in raw_comps]
        if negate:
            comps = [-c for c in comps]
        if count == 2:
            comps.append(np.zeros_like(comps[0]))

        vecs = np.column_stack(comps)
        grid["vectors"] = vecs
        grid["Magnitude"] = np.linalg.norm(vecs, axis=1)
        grid.set_active_vectors("vectors")

        valid_seeds = sub_idx[raw_mag[sub_idx] > 1e-12]
        if len(valid_seeds) == 0:
            return False
        max_seeds = 80 if count == 3 else 300
        if len(valid_seeds) > max_seeds:
            valid_seeds = valid_seeds[np.linspace(0, len(valid_seeds) - 1, max_seeds, dtype=int)]

        seed_coords = [np.asarray(self.mat.getCol(ax), dtype=np.float64)[valid_seeds] for ax in range(count)]
        if count == 2:
            seed_coords.append(np.zeros_like(seed_coords[0]))
        seeds = pv.PolyData(np.column_stack(seed_coords))

        diag = float(grid.length)
        step = diag / max(shape)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            streams = grid.streamlines_from_source(
                seeds,
                vectors="vectors",
                integration_direction="both",
                max_steps=300,
                max_length=diag * 1.5,
                initial_step_length=0.5 * step,
                max_step_length=2.0 * step,
                terminal_speed=1e-6,
            )
        finally:
            QApplication.restoreOverrideCursor()

        if streams.n_points == 0:
            return False

        actor = self.plotter.add_mesh(
            streams,
            scalars="Magnitude",
            cmap="viridis",
            line_width=3.5 if count == 3 else 2.5,
            render_lines_as_tubes=(count == 3),
            lighting=(count == 3),
            scalar_bar_args={
                "title": "Magnitude",
                "vertical": True,
                "position_x": 0.88,
                "position_y": 0.2,
                "width": 0.06,
                "height": 0.6,
                "color": "black" if count == 2 else "white",
                "title_font_size": 12,
                "label_font_size": 10,
            },
        )
        if display_scale is not None:
            actor.SetScale(*display_scale)
        return True

    def exportGraphCsv(self):
        if self.mat.size() == 0 or self.graphMetadata is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Graph Data as CSV", "pinn_output.csv", "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return
        if not path.endswith(".csv"):
            path += ".csv"

        rows, cols = self.mat.getRows(), self.mat.getCols()
        headers = [f"col_{c}" for c in range(cols)]

        for idx, in_name in enumerate(self.graphMetadata.get("input_names", [])):
            if idx < cols:
                headers[idx] = in_name

        for qty in self.graphMetadata.get("quantities", []):
            start = qty["column_start"]
            count = qty["column_count"]
            labels = qty.get("labels", [])
            for offset in range(count):
                col_idx = start + offset
                if col_idx >= cols:
                    continue
                label = labels[offset] if offset < len(labels) else f"{qty['name']}_{offset}"
                headers[col_idx] = f"{qty['name']}_{label}" if qty["type"] == "vector" else label

        table = np.asarray(self.mat.data, dtype=np.float64).reshape((rows, cols))
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(table.tolist())
            self.status.setText(f"Exported CSV to {path}")
        except OSError as e:
            QMessageBox.critical(self, "Export Error", f"Could not write CSV file:\n{e}")

    def savePlotImage(self):
        if self.mat.size() == 0 or self.graphMetadata is None:
            return
    
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Plot Screenshot",
            "pinn_plot.png",
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;All Files (*)",
        )
        if not path:
            return
        if "." not in path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]:
            path += ".png"
    
        try:
            self.plotter.render()
            self.plotter.screenshot(path)
            self.status.setText(f"Saved plot image to {path}")
        except Exception as e:
            QMessageBox.critical(self, "Screenshot Error", f"Could not save screenshot:\n{e}")

    def toggleHelpDrawer(self, visible: bool):
        self.helpDrawer.setVisible(visible)
        if self.helpToggleButton.isChecked() != visible:
            self.helpToggleButton.blockSignals(True)
            self.helpToggleButton.setChecked(visible)
            self.helpToggleButton.blockSignals(False)
        if visible and self.physicsEditorSplitter.sizes()[1] < 380:
            total_w = max(self.width(), 980)
            self.physicsEditorSplitter.setSizes([int(total_w * 0.58), int(total_w * 0.42)])

    def openHelpForSection(self, section_header: str):
        self.toggleHelpDrawer(True)
        self.helpDrawer.focus_section(section_header)

    def insertSyntaxExample(self, section_header: str, snippet: str):
        editor = self.sectionEditors.get(section_header)
        if editor is None:
            return
        existing = editor.toPlainPhysics()
        combined = f"{existing}\n{snippet}" if existing else snippet
        editor.setFromPhysics(combined)
        self.onEditorTextChanged()

    def _invalidateStaleModel(self):
        if self.modelData is not None and self.serializePhysicsSections() != self._modelPhysicsSource:
            self.modelData = None
            self.saveProjectButton.setEnabled(False)
            self.status.setText("Physics modified — retrain before saving project or running live model queries")
    
    def updateOutputPlot(self, preserve_camera=False):
        if self.mat.size() == 0 or self.graphMetadata is None:
            return

        quantity = self.visualizationSelector.currentData()
        if quantity is None:
            return

        metadata = self.graphMetadata
        numInputs = metadata["num_inputs"]
        input_names = metadata["input_names"]
        start = quantity["column_start"]
        count = quantity["column_count"]

        mode, fixed_axes, free_axes = self._get_slice_config(numInputs)
        eff_dim = len(free_axes)
        is_sliced = bool(fixed_axes)
        plot_title = self._format_slice_title(quantity["name"], input_names, fixed_axes)

        is_vector = quantity["type"] == "vector"
        self.negateVectorCheckBox.setEnabled(is_vector and eff_dim >= 2)
        self.showStreamlinesCheckBox.setEnabled(
            is_vector and not is_sliced and numInputs == count
        )
        self.flatHeatmapCheckBox.setEnabled(
            quantity["type"] == "scalar" and eff_dim == 2
        )

        can_contour = eff_dim in (2, 3) and self.contourScalarSelector.count() > 0
        self.showContoursCheckBox.setEnabled(can_contour)
        self.contourScalarSelector.setEnabled(
            can_contour and self.showContoursCheckBox.isChecked() and is_vector
        )

        has_laplacian = any(
            q["type"] == "scalar" and q["name"].startswith("laplacian_")
            for q in metadata["quantities"]
        )
        self.showSourceCheckBox.setEnabled(has_laplacian and eff_dim in (2, 3))

        uses_point_density = (
            (is_vector and eff_dim >= 2)
            or (quantity["type"] == "scalar" and eff_dim == 3)
        )
        self.densitySlider.setEnabled(uses_point_density)

        saved_cam = self.plotter.camera_position if preserve_camera else None

        self.plotter.clear()
        self.plotter.set_scale(1.0, 1.0, 1.0)
        self._lastAxisGridArgs = None
        self._currentVectorScaleFactor = None

        has_query = self._queriedPoint is not None
        grid_kwargs = None

        if quantity["type"] == "scalar":
            global_vmin, global_vmax = self._get_col_bounds(start)
            clim = (
                (global_vmin, global_vmax)
                if not np.isclose(global_vmin, global_vmax)
                else (global_vmin - 0.5, global_vmax + 0.5)
            )

            if eff_dim == 1:
                self.is_3d_view = False
                a0 = free_axes[0]
                if is_sliced:
                    x, values = self._extract_slice_1d(a0, fixed_axes, start)
                    if x is None:
                        self.status.setText("Slice view requires a complete Cartesian grid.")
                        return
                    y_min, y_max = global_vmin, global_vmax
                    line_color = "#0d47a1"
                else:
                    x = np.asarray(self.mat.getCol(0), dtype=np.float64)
                    values = np.asarray(self.mat.getCol(start), dtype=np.float64)
                    y_min, y_max = float(values.min()), float(values.max())
                    line_color = "cyan"

                self._updateDensityLabel(len(values))
                pts = np.column_stack((x, values, np.zeros_like(x)))
                line = pv.lines_from_points(pts)
                raw_bounds = self._pad_flat_axis_bounds(
                    (float(x.min()), float(x.max()), y_min, y_max, 0.0, 0.0),
                    is_2d=True,
                )
                display_scale = self._compute_display_scale(raw_bounds, is_2d=True)
                scaled_bounds = self._scale_bounds(raw_bounds, display_scale)

                actor = self.plotter.add_mesh(line, color=line_color, line_width=3)
                actor.SetScale(*display_scale)

                if self._queriedPoint is not None:
                    self._drawQueryMarker(
                        self._queriedPoint, raw_bounds, display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )

                grid_kwargs = dict(
                    xtitle=input_names[a0],
                    ytitle=quantity["name"],
                    is_2d=True,
                    axes_ranges=raw_bounds,
                    display_bounds=scaled_bounds,
                )

            elif eff_dim == 2:
                flat_2d = self.flatHeatmapCheckBox.isChecked()
                self.is_3d_view = not flat_2d
                a0, a1 = free_axes

                if is_sliced:
                    grid, (u0, u1) = self._build_slice_2d_grid(
                        free_axes, fixed_axes,
                        scalar_values=self._sliceTableGrid[..., start],
                        scalar_name=quantity["name"],
                        warp_2d=not flat_2d,
                    )
                    if grid is None:
                        self.status.setText("Slice view requires a complete Cartesian grid.")
                        return
                    self._updateDensityLabel(grid.n_points)
                    raw_bounds = self._pad_flat_axis_bounds(
                        (
                            float(u0.min()), float(u0.max()),
                            float(u1.min()), float(u1.max()),
                            0.0 if flat_2d else global_vmin,
                            0.0 if flat_2d else global_vmax,
                        ),
                        is_2d=flat_2d,
                    )
                else:
                    values = np.asarray(self.mat.getCol(start), dtype=np.float64)
                    self._updateDensityLabel(len(values))
                    grid, _ = self._build_structured_grid(
                        2, scalar_values=values, scalar_name=quantity["name"], warp_2d=not flat_2d
                    )
                    if grid is None:
                        self.status.setText("Graph does not form a complete grid.")
                        return
                    raw_bounds = self._pad_flat_axis_bounds(grid.bounds, is_2d=flat_2d)

                display_scale = self._compute_display_scale(raw_bounds, is_2d=flat_2d)
                scaled_bounds = self._scale_bounds(raw_bounds, display_scale)

                actor = self.plotter.add_mesh(
                    grid,
                    scalars=quantity["name"],
                    cmap="viridis",
                    clim=clim,
                    lighting=not flat_2d,
                    opacity=0.85 if (has_query and not flat_2d) else 1.0,
                    scalar_bar_args={
                        "title": quantity["name"], "vertical": True,
                        "position_x": 0.88, "position_y": 0.2,
                        "width": 0.06, "height": 0.6,
                        "color": "black" if flat_2d else "white",
                        "title_font_size": 12, "label_font_size": 10,
                    },
                )
                actor.SetScale(*display_scale)

                if self.showContoursCheckBox.isChecked():
                    self._add_contour_overlay(
                        numInputs, quantity, warp_2d=not flat_2d,
                        has_existing_scalar_bar=True, monochrome_2d=True,
                        display_scale=display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )
                if self.showSourceCheckBox.isChecked():
                    self._add_source_object_overlay(
                        numInputs, display_scale=display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )
                if self._queriedPoint is not None:
                    self._drawQueryMarker(
                        self._queriedPoint, raw_bounds, display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )

                grid_kwargs = dict(
                    xtitle=input_names[a0],
                    ytitle=input_names[a1],
                    ztitle=None if flat_2d else quantity["name"],
                    is_2d=flat_2d,
                    axes_ranges=raw_bounds,
                    display_bounds=scaled_bounds,
                )

            elif eff_dim == 3:
                self.is_3d_view = True
                values = np.asarray(self.mat.getCol(start), dtype=np.float64)
                sub_idx = self._get_subsample_indices(numInputs)
                self._updateDensityLabel(len(sub_idx))

                full_x = np.asarray(self.mat.getCol(0), dtype=np.float64)
                full_y = np.asarray(self.mat.getCol(1), dtype=np.float64)
                full_z = np.asarray(self.mat.getCol(2), dtype=np.float64)
                raw_bounds = self._pad_flat_axis_bounds(
                    (
                        float(full_x.min()), float(full_x.max()),
                        float(full_y.min()), float(full_y.max()),
                        float(full_z.min()), float(full_z.max()),
                    ),
                    is_2d=False,
                )
                display_scale = self._compute_display_scale(raw_bounds, is_2d=False)
                scaled_bounds = self._scale_bounds(raw_bounds, display_scale)

                show_iso = self.showContoursCheckBox.isChecked()
                pts = np.column_stack((full_x[sub_idx], full_y[sub_idx], full_z[sub_idx]))
                cloud = pv.PolyData(pts)
                cloud[quantity["name"]] = values[sub_idx]
                actor = self.plotter.add_mesh(
                    cloud,
                    scalars=quantity["name"],
                    cmap="viridis",
                    clim=clim,
                    render_points_as_spheres=True,
                    point_size=5 if show_iso else 8,
                    opacity=0.2 if (show_iso or has_query) else 1.0,
                    scalar_bar_args={
                        "title": quantity["name"], "vertical": True,
                        "position_x": 0.88, "position_y": 0.2,
                        "width": 0.06, "height": 0.6, "color": "white",
                        "title_font_size": 12, "label_font_size": 10,
                    },
                )
                actor.SetScale(*display_scale)

                if show_iso:
                    self._add_contour_overlay(
                        3, quantity, has_existing_scalar_bar=True, display_scale=display_scale
                    )
                if self.showSourceCheckBox.isChecked():
                    self._add_source_object_overlay(3, display_scale=display_scale)
                if self._queriedPoint is not None:
                    self._drawQueryMarker(self._queriedPoint, raw_bounds, display_scale)

                grid_kwargs = dict(
                    xtitle=input_names[0],
                    ytitle=input_names[1],
                    ztitle=input_names[2],
                    is_2d=False,
                    axes_ranges=raw_bounds,
                    display_bounds=scaled_bounds,
                )
            else:
                self.status.setText("Scalar visualization supports up to 3 inputs.")
                return

        elif quantity["type"] == "vector":
            axes = quantity["axes"]
            if count not in (2, 3) or len(axes) != count:
                self.status.setText("Invalid vector quantity dimensions.")
                return

            if is_sliced and eff_dim == 1:
                self.is_3d_view = False
                a0 = free_axes[0]
                slicer = [slice(None)] * numInputs
                for ax, idx in fixed_axes.items():
                    slicer[ax] = idx
                x = self._gridAxes[a0]
                comps_nd = [self._sliceTableGrid[..., start + i] for i in range(count)]
                global_mag_all = np.sqrt(sum(c ** 2 for c in comps_nd))
                global_max_mag = float(np.max(global_mag_all))
                mag_line = np.sqrt(sum(c[tuple(slicer)] ** 2 for c in comps_nd))
                self._updateDensityLabel(len(mag_line))

                pts = np.column_stack((x, mag_line, np.zeros_like(x)))
                line = pv.lines_from_points(pts)
                raw_bounds = self._pad_flat_axis_bounds(
                    (float(x.min()), float(x.max()), 0.0, global_max_mag, 0.0, 0.0),
                    is_2d=True,
                )
                display_scale = self._compute_display_scale(raw_bounds, is_2d=True)
                scaled_bounds = self._scale_bounds(raw_bounds, display_scale)

                actor = self.plotter.add_mesh(line, color="#0d47a1", line_width=3)
                actor.SetScale(*display_scale)

                if self._queriedPoint is not None:
                    self._drawQueryMarker(
                        self._queriedPoint, raw_bounds, display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )

                plot_title = f"|{quantity['name']}|  (" + ", ".join(
                    f"{input_names[ax]}={self._gridAxes[ax][idx]:.4g}" for ax, idx in sorted(fixed_axes.items())
                ) + ")"
                grid_kwargs = dict(
                    xtitle=input_names[a0],
                    ytitle=f"|{quantity['name']}|",
                    is_2d=True,
                    axes_ranges=raw_bounds,
                    display_bounds=scaled_bounds,
                )

            elif is_sliced and eff_dim == 2:
                self.is_3d_view = False
                a0, a1 = free_axes
                u0, u1 = self._gridAxes[a0], self._gridAxes[a1]
                nx, ny = len(u0), len(u1)
                X, Y = np.meshgrid(u0, u1, indexing="ij")

                slicer = [slice(None)] * numInputs
                for ax, idx in fixed_axes.items():
                    slicer[ax] = idx
                axis_to_comp = {ax: i for i, ax in enumerate(axes)}
                c0 = self._sliceTableGrid[..., start + axis_to_comp[a0]][tuple(slicer)] if a0 in axis_to_comp else np.zeros_like(X)
                c1 = self._sliceTableGrid[..., start + axis_to_comp[a1]][tuple(slicer)] if a1 in axis_to_comp else np.zeros_like(X)
                if self.negateVectorCheckBox.isChecked():
                    c0, c1 = -c0, -c1

                raw_bounds = self._pad_flat_axis_bounds(
                    (float(u0.min()), float(u0.max()), float(u1.min()), float(u1.max()), 0.0, 0.0),
                    is_2d=True,
                )
                display_scale = self._compute_display_scale(raw_bounds, is_2d=True)
                scaled_bounds = self._scale_bounds(raw_bounds, display_scale)

                global_comps = [np.asarray(self.mat.getCol(start + i), dtype=np.float64) for i in range(count)]
                global_mag = np.sqrt(sum(c ** 2 for c in global_comps))
                nz_global = global_mag[global_mag > 1e-12]
                global_max_mag = float(np.max(nz_global)) if len(nz_global) else 1.0
                ref_mag = float(np.percentile(nz_global, 95)) if len(nz_global) else 1.0

                sub_idx = self._get_2d_subsample_indices(nx, ny)
                x_s, y_s = X.ravel()[sub_idx], Y.ravel()[sub_idx]
                vx_s, vy_s = c0.ravel()[sub_idx], c1.ravel()[sub_idx]
                mag_s = np.hypot(vx_s, vy_s)
                valid = mag_s > 1e-12

                if np.any(valid):
                    x_s, y_s, vx_s, vy_s, mag_s = x_s[valid], y_s[valid], vx_s[valid], vy_s[valid], mag_s[valid]
                    self._updateDensityLabel(len(mag_s))
                    zeros = np.zeros_like(x_s)
                    sc = np.asarray(display_scale, dtype=np.float64)
                    pts_scaled = np.column_stack((x_s, y_s, zeros)) * sc[None, :]
                    vecs_s = np.column_stack((vx_s, vy_s, zeros))
                    arrows = self._build_vector_glyphs(
                        pts_scaled=pts_scaled,
                        vecs=vecs_s,
                        magnitude=mag_s,
                        scaled_bounds=scaled_bounds,
                        ref_mag=ref_mag,
                        mag_label="In-plane Mag.",
                        is_2d=True,
                    )
                    self.plotter.add_mesh(
                        arrows, scalars="In-plane Mag.", cmap="viridis",
                        clim=(0.0, global_max_mag), lighting=False,
                        scalar_bar_args={
                            "title": "In-plane Mag.", "vertical": True,
                            "position_x": 0.88, "position_y": 0.2,
                            "width": 0.06, "height": 0.6, "color": "black",
                            "title_font_size": 12, "label_font_size": 10,
                        },
                    )
                else:
                    self._updateDensityLabel(0)
                    self.status.setText(f"{quantity['name']} has zero in-plane component on this slice.")

                if self.showContoursCheckBox.isChecked():
                    contour_qty = self.contourScalarSelector.currentData()
                    if contour_qty is not None:
                        self._add_contour_overlay(
                            numInputs, contour_qty, warp_2d=False,
                            has_existing_scalar_bar=np.any(valid), monochrome_2d=False,
                            display_scale=display_scale,
                            free_axes=free_axes, fixed_axes=fixed_axes,
                        )
                if self.showSourceCheckBox.isChecked():
                    self._add_source_object_overlay(
                        numInputs, display_scale=display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )
                if self._queriedPoint is not None:
                    self._drawQueryMarker(
                        self._queriedPoint, raw_bounds, display_scale,
                        free_axes=free_axes, fixed_axes=fixed_axes,
                    )

                grid_kwargs = dict(
                    xtitle=input_names[a0],
                    ytitle=input_names[a1],
                    ztitle=None,
                    is_2d=True,
                    axes_ranges=raw_bounds,
                    display_bounds=scaled_bounds,
                )

            else:
                full_coords = [np.asarray(self.mat.getCol(axis), dtype=np.float64) for axis in axes]
                is_2d = (count == 2)
                raw_bounds = self._pad_flat_axis_bounds(
                    (
                        float(full_coords[0].min()), float(full_coords[0].max()),
                        float(full_coords[1].min()), float(full_coords[1].max()),
                        0.0 if is_2d else float(full_coords[2].min()),
                        0.0 if is_2d else float(full_coords[2].max()),
                    ),
                    is_2d=is_2d,
                )
                display_scale = self._compute_display_scale(raw_bounds, is_2d=is_2d)
                scaled_bounds = self._scale_bounds(raw_bounds, display_scale)

                sub_idx = self._get_subsample_indices(numInputs)
                coordinates = [c[sub_idx] for c in full_coords]
                vectors = [np.asarray(self.mat.getCol(start + i), dtype=np.float64)[sub_idx] for i in range(count)]
                if self.negateVectorCheckBox.isChecked():
                    vectors = [-v for v in vectors]

                magnitude = np.sqrt(sum(component ** 2 for component in vectors))
                valid = magnitude > 1e-12
                if not np.any(valid):
                    self._updateDensityLabel(0)
                    self.status.setText(f"{quantity['name']} is zero across the entire domain.")
                    self.plotter.add_text(quantity["name"], position="upper_edge", font_size=10)
                    return

                coordinates = [c[valid] for c in coordinates]
                vectors = [v[valid] for v in vectors]
                magnitude = magnitude[valid]
                self._updateDensityLabel(len(magnitude))

                self.is_3d_view = (count == 3)
                drew_streamlines = (
                    self.showStreamlinesCheckBox.isChecked()
                    and numInputs == count
                    and self._add_vector_streamlines(
                        count, start, self.negateVectorCheckBox.isChecked(), sub_idx,
                        display_scale=display_scale,
                    )
                )
                if not drew_streamlines:
                    if count == 2:
                        zeros = np.zeros_like(coordinates[0])
                        pts = np.column_stack((coordinates[0], coordinates[1], zeros))
                        vecs = np.column_stack((vectors[0], vectors[1], zeros))
                    else:
                        pts = np.column_stack((coordinates[0], coordinates[1], coordinates[2]))
                        vecs = np.column_stack((vectors[0], vectors[1], vectors[2]))

                    sc = np.asarray(display_scale, dtype=np.float64)
                    pts_scaled = pts * sc[None, :]
                    ref_mag = float(np.percentile(magnitude, 95))
                    arrows = self._build_vector_glyphs(
                        pts_scaled=pts_scaled,
                        vecs=vecs,
                        magnitude=magnitude,
                        scaled_bounds=scaled_bounds,
                        ref_mag=ref_mag,
                        mag_label="Magnitude",
                        is_2d=is_2d,
                    )

                    self.plotter.add_mesh(
                        arrows, scalars="Magnitude", cmap="viridis", lighting=False,
                        opacity=0.25 if (has_query and count == 3) else 1.0,
                        scalar_bar_args={
                            "title": "Magnitude", "vertical": True,
                            "position_x": 0.88, "position_y": 0.2,
                            "width": 0.06, "height": 0.6,
                            "color": "black" if count == 2 else "white",
                            "title_font_size": 12, "label_font_size": 10,
                        },
                    )

                if self.showContoursCheckBox.isChecked():
                    contour_qty = self.contourScalarSelector.currentData()
                    if contour_qty is not None:
                        self._add_contour_overlay(
                            count, contour_qty, warp_2d=False,
                            has_existing_scalar_bar=True, monochrome_2d=False,
                            display_scale=display_scale,
                        )
                if self.showSourceCheckBox.isChecked():
                    self._add_source_object_overlay(count, display_scale=display_scale)
                if self._queriedPoint is not None:
                    self._drawQueryMarker(self._queriedPoint, raw_bounds, display_scale)

                grid_kwargs = dict(
                    xtitle=input_names[axes[0]],
                    ytitle=input_names[axes[1]],
                    ztitle=None if is_2d else input_names[axes[2]],
                    is_2d=is_2d,
                    axes_ranges=raw_bounds,
                    display_bounds=scaled_bounds,
                )
        else:
            self.status.setText(f"Unknown quantity type: {quantity['type']}")
            return

        use_saved_cam = (
            preserve_camera
            and saved_cam is not None
            and self._last_view_is_3d == self.is_3d_view
        )
        if use_saved_cam:
            self.plotter.camera_position = saved_cam
        else:
            self._configure_view_mode()

        self._apply_axis_grid(**grid_kwargs)
        self.plotter.add_text(plot_title, position="upper_edge", font_size=10)

        if not use_saved_cam:
            self.plotter.reset_camera()
            self.plotter.camera.zoom(0.75)
        self._last_view_is_3d = self.is_3d_view

app = QApplication.instance() or QApplication(sys.argv)
app.setWindowIcon(QIcon(str(get_resource_path("pinn.ico"))))

window = MainWindow()
window.show()

sys.exit(app.exec())