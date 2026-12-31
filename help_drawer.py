from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from help_content import MATH_REFERENCE, SYNTAX_SECTIONS, MathFunctionDoc, SyntaxSectionDoc


class HelpDrawer(QFrame):
    """Collapsible side-by-side reference panel for .physics syntax and engine math."""

    insertExampleRequested = Signal(str, str)  # (section_key, raw_snippet)
    closeRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumWidth(340)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Top header bar
        header_bar = QHBoxLayout()
        title_label = QLabel("PINN Reference & Help")
        title_font = title_label.font()
        title_font.setPointSize(11)
        title_font.setBold(True)
        title_label.setFont(title_font)

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(26, 26)
        close_btn.setToolTip("Close Help Panel")
        close_btn.clicked.connect(self.closeRequested.emit)

        header_bar.addWidget(title_label)
        header_bar.addStretch()
        header_bar.addWidget(close_btn)
        root.addLayout(header_bar)

        # Two main tabs: .physics Syntax & Math Reference
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_syntax_tab(), ".physics Syntax")
        self.tabs.addTab(self._build_math_tab(), "Math Functions")
        root.addWidget(self.tabs)

        self._populate_syntax_nav()
        self._refresh_math_cards()

    # ------------------------------------------------------------------
    # TAB 1: .physics SYNTAX
    # ------------------------------------------------------------------
    def _build_syntax_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.syntax_search = QLineEdit()
        self.syntax_search.setPlaceholderText("Filter sections or syntax rules...")
        self.syntax_search.setClearButtonEnabled(True)
        self.syntax_search.textChanged.connect(self._on_syntax_search_changed)
        layout.addWidget(self.syntax_search)

        splitter = QSplitter(Qt.Horizontal)

        self.syntax_splitter = QSplitter(Qt.Horizontal)
        self.syntax_splitter.setChildrenCollapsible(False)

        self.section_list = QListWidget()
        self.section_list.setMaximumWidth(165)
        self.section_list.setMinimumWidth(115)
        self.section_list.currentItemChanged.connect(self._on_section_selected)

        self.syntax_scroll = QScrollArea()
        self.syntax_scroll.setWidgetResizable(True)
        self.syntax_scroll.setMinimumWidth(240)
        self.syntax_detail_container = QWidget()
        self.syntax_detail_layout = QVBoxLayout(self.syntax_detail_container)
        self.syntax_detail_layout.setContentsMargins(6, 6, 6, 6)
        self.syntax_detail_layout.setSpacing(10)
        self.syntax_scroll.setWidget(self.syntax_detail_container)

        self.syntax_splitter.addWidget(self.section_list)
        self.syntax_splitter.addWidget(self.syntax_scroll)
        self.syntax_splitter.setStretchFactor(0, 0)
        self.syntax_splitter.setStretchFactor(1, 1)
        self.syntax_splitter.setSizes([145, 320])

        layout.addWidget(self.syntax_splitter)
        return tab

    def _populate_syntax_nav(self, query: str = "", select_key: str | None = None):
        q = query.strip().lower()
        prev_doc = self.section_list.currentItem().data(Qt.UserRole) if self.section_list.currentItem() else None
        target_key = select_key if select_key is not None else (prev_doc.section_key if prev_doc else None)

        self.section_list.blockSignals(True)
        self.section_list.clear()

        row_to_select = 0
        for doc in SYNTAX_SECTIONS:
            if q and not self._section_matches(doc, q):
                continue
            item = QListWidgetItem(doc.title)
            item.setData(Qt.UserRole, doc)
            self.section_list.addItem(item)
            if target_key and doc.section_key == target_key:
                row_to_select = self.section_list.count() - 1

        self.section_list.blockSignals(False)

        if self.section_list.count() > 0:
            self.section_list.setCurrentRow(row_to_select)
            self._render_syntax_section(self.section_list.currentItem().data(Qt.UserRole), q)
        else:
            self._clear_layout(self.syntax_detail_layout)
            empty = QLabel("No matching syntax rules found.")
            empty.setStyleSheet("color: #666; padding: 12px;")
            self.syntax_detail_layout.addWidget(empty)
            self.syntax_detail_layout.addStretch()

    def _section_matches(self, doc: SyntaxSectionDoc, q: str) -> bool:
        if q in doc.title.lower() or q in doc.section_key.lower() or q in doc.overview.lower():
            return True
        return any(
            q in r.subtitle.lower() or q in r.description.lower() or q in r.example_code.lower() or q in r.notes.lower()
            for r in doc.rules
        )
    def showEvent(self, event):
        super().showEvent(event)
        if self.syntax_splitter.sizes()[1] < 240:
            self.syntax_splitter.setSizes([145, max(240, self.width() - 165)])
            
    def _on_syntax_search_changed(self, text: str):
        self._populate_syntax_nav(query=text)

    def _on_section_selected(self, current: QListWidgetItem | None, _previous):
        if current is None:
            return
        doc: SyntaxSectionDoc = current.data(Qt.UserRole)
        self._render_syntax_section(doc, self.syntax_search.text().strip().lower())

    def _render_syntax_section(self, doc: SyntaxSectionDoc, query: str = ""):
        self._clear_layout(self.syntax_detail_layout)

        title = QLabel(doc.title)
        tfont = title.font()
        tfont.setPointSize(12)
        tfont.setBold(True)
        title.setFont(tfont)
        self.syntax_detail_layout.addWidget(title)

        if doc.section_key:
            key_badge = QLabel(f"Header: {doc.section_key}")
            key_badge.setStyleSheet("color: #555; font-family: monospace; font-size: 11px;")
            self.syntax_detail_layout.addWidget(key_badge)

        if doc.overview.strip():
            overview = QLabel(doc.overview)
            overview.setWordWrap(True)
            overview.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.syntax_detail_layout.addWidget(overview)

        if not doc.rules:
            placeholder = QLabel("No syntax rules documented for this section yet.")
            placeholder.setStyleSheet("color: #777; font-style: italic; padding-top: 6px;")
            self.syntax_detail_layout.addWidget(placeholder)

        for rule in doc.rules:
            if query and not (
                query in doc.title.lower()
                or query in doc.overview.lower()
                or query in rule.subtitle.lower()
                or query in rule.description.lower()
                or query in rule.example_code.lower()
                or query in rule.notes.lower()
            ):
                continue

            card = QFrame()
            card.setFrameShape(QFrame.StyledPanel)
            card.setStyleSheet("QFrame { background: #f8f9fa; border: 1px solid #dcdcdc; border-radius: 5px; }")
            c_layout = QVBoxLayout(card)
            c_layout.setContentsMargins(8, 8, 8, 8)
            c_layout.setSpacing(5)

            if rule.subtitle.strip():
                sub = QLabel(rule.subtitle)
                sub_font = sub.font()
                sub_font.setBold(True)
                sub.setFont(sub_font)
                sub.setStyleSheet("border: none; background: transparent;")
                c_layout.addWidget(sub)

            if rule.description.strip():
                desc = QLabel(rule.description)
                desc.setWordWrap(True)
                desc.setTextInteractionFlags(Qt.TextSelectableByMouse)
                desc.setStyleSheet("border: none; background: transparent;")
                c_layout.addWidget(desc)

            if rule.example_code.strip():
                code_lbl = QLabel(rule.example_code)
                code_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
                code_lbl.setFont(QFont("Consolas", 10))
                code_lbl.setStyleSheet(
                    "background: #eef1f5; border: 1px solid #d0d7de; border-radius: 4px; padding: 6px; color: #1f2328;"
                )
                c_layout.addWidget(code_lbl)

                btn_row = QHBoxLayout()
                copy_btn = QPushButton("Copy")
                copy_btn.setFixedHeight(24)
                copy_btn.clicked.connect(lambda _=False, txt=rule.example_code: QApplication.clipboard().setText(txt))
                btn_row.addWidget(copy_btn)

                if doc.section_key:
                    insert_btn = QPushButton("Insert Example")
                    insert_btn.setFixedHeight(24)
                    insert_btn.clicked.connect(
                        lambda _=False, k=doc.section_key, txt=rule.example_code: self.insertExampleRequested.emit(k, txt)
                    )
                    btn_row.addWidget(insert_btn)

                btn_row.addStretch()
                c_layout.addLayout(btn_row)

            if rule.notes.strip():
                note_lbl = QLabel(f"Note: {rule.notes}")
                note_lbl.setWordWrap(True)
                note_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
                note_lbl.setStyleSheet("color: #555; font-style: italic; font-size: 11px; border: none; background: transparent;")
                c_layout.addWidget(note_lbl)

            self.syntax_detail_layout.addWidget(card)

        self.syntax_detail_layout.addStretch()
        self.syntax_scroll.verticalScrollBar().setValue(0)

    # ------------------------------------------------------------------
    # TAB 2: ENGINE MATH REFERENCE
    # ------------------------------------------------------------------
    def _build_math_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        filter_row = QHBoxLayout()
        self.math_search = QLineEdit()
        self.math_search.setPlaceholderText("Search functions, operators, constants...")
        self.math_search.setClearButtonEnabled(True)
        self.math_search.textChanged.connect(self._refresh_math_cards)

        self.math_category_combo = QComboBox()
        self.math_category_combo.addItem("All Categories", "all")
        seen_categories = []
        for entry in MATH_REFERENCE:
            if entry.category and entry.category not in seen_categories:
                seen_categories.append(entry.category)
                self.math_category_combo.addItem(entry.category, entry.category)
        self.math_category_combo.currentIndexChanged.connect(self._refresh_math_cards)

        filter_row.addWidget(self.math_search, 2)
        filter_row.addWidget(self.math_category_combo, 1)
        layout.addLayout(filter_row)

        self.math_scroll = QScrollArea()
        self.math_scroll.setWidgetResizable(True)
        self.math_container = QWidget()
        self.math_layout = QVBoxLayout(self.math_container)
        self.math_layout.setContentsMargins(6, 6, 6, 6)
        self.math_layout.setSpacing(10)
        self.math_scroll.setWidget(self.math_container)

        layout.addWidget(self.math_scroll)
        return tab

    def _refresh_math_cards(self):
        self._clear_layout(self.math_layout)
        q = self.math_search.text().strip().lower()
        cat = self.math_category_combo.currentData()

        shown = 0
        for entry in MATH_REFERENCE:
            if cat != "all" and entry.category != cat:
                continue
            if q and not (
                q in entry.name.lower()
                or q in entry.category.lower()
                or q in entry.signature.lower()
                or q in entry.what_it_does.lower()
                or q in entry.where_it_comes_from.lower()
                or q in entry.example.lower()
            ):
                continue

            self.math_layout.addWidget(self._create_math_card(entry))
            shown += 1

        if shown == 0:
            msg = "No math functions documented yet." if not MATH_REFERENCE else "No matching math entries found."
            empty = QLabel(msg)
            empty.setStyleSheet("color: #666; padding: 12px;")
            self.math_layout.addWidget(empty)

        self.math_layout.addStretch()

    def _create_math_card(self, entry: MathFunctionDoc) -> QFrame:
        card = QFrame()
        card.setFrameShape(QFrame.StyledPanel)
        card.setStyleSheet("QFrame { background: #f8f9fa; border: 1px solid #dcdcdc; border-radius: 5px; }")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(8, 8, 8, 8)
        c_layout.setSpacing(4)

        top = QHBoxLayout()
        name_lbl = QLabel(entry.name)
        nfont = name_lbl.font()
        nfont.setBold(True)
        nfont.setPointSize(10)
        name_lbl.setFont(nfont)
        name_lbl.setStyleSheet("border: none; background: transparent;")
        top.addWidget(name_lbl)
        top.addStretch()

        if entry.category.strip():
            cat_lbl = QLabel(entry.category)
            cat_lbl.setStyleSheet(
                "background: #e2e8f0; color: #334155; border: none; border-radius: 3px; padding: 2px 6px; font-size: 10px;"
            )
            top.addWidget(cat_lbl)
        c_layout.addLayout(top)

        if entry.signature.strip():
            sig_lbl = QLabel(entry.signature)
            sig_lbl.setFont(QFont("Consolas", 10))
            sig_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            sig_lbl.setStyleSheet("color: #0f172a; background: #eef1f5; border: none; padding: 4px 6px; border-radius: 3px;")
            c_layout.addWidget(sig_lbl)

        if entry.what_it_does.strip():
            what_lbl = QLabel(f"<b>What it does:</b> {entry.what_it_does}")
            what_lbl.setWordWrap(True)
            what_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            what_lbl.setStyleSheet("border: none; background: transparent;")
            c_layout.addWidget(what_lbl)

        if entry.where_it_comes_from.strip():
            origin_lbl = QLabel(f"<b>Where it comes from:</b> {entry.where_it_comes_from}")
            origin_lbl.setWordWrap(True)
            origin_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            origin_lbl.setStyleSheet("border: none; background: transparent;")
            c_layout.addWidget(origin_lbl)

        if entry.example.strip():
            ex_row = QHBoxLayout()
            ex_lbl = QLabel(f"Example:  {entry.example}")
            ex_lbl.setFont(QFont("Consolas", 9))
            ex_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            ex_lbl.setStyleSheet("color: #333; border: none; background: transparent;")

            copy_btn = QPushButton("Copy")
            copy_btn.setFixedSize(50, 22)
            copy_btn.clicked.connect(lambda _=False, txt=entry.example: QApplication.clipboard().setText(txt))

            ex_row.addWidget(ex_lbl)
            ex_row.addStretch()
            ex_row.addWidget(copy_btn)
            c_layout.addLayout(ex_row)

        return card

    # ------------------------------------------------------------------
    # PUBLIC NAVIGATION HELPERS
    # ------------------------------------------------------------------
    def focus_section(self, section_key: str):
        """Switches to the Syntax tab and jumps to the matching .physics section."""
        self.tabs.setCurrentIndex(0)
        if self.syntax_search.text():
            self.syntax_search.blockSignals(True)
            self.syntax_search.clear()
            self.syntax_search.blockSignals(False)
        self._populate_syntax_nav(query="", select_key=section_key)

    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()