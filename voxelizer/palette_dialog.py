import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QVBoxLayout)

from .assign import BlockPalette
from .export import atomic_output


class PaletteDialog(QDialog):
    def __init__(self, palette, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Minecraft 26.2 block palette')
        self.resize(650, 620)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Only checked blocks will be used for matching and export.'))
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search block names…')
        self.search.textChanged.connect(self.filter)
        layout.addWidget(self.search)
        self.blocks = QListWidget()
        self.blocks.itemChanged.connect(self.update_count)
        selected = set(palette.names[1:])
        for name in BlockPalette('all').names[1:]:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
            self.blocks.addItem(item)
        layout.addWidget(self.blocks)
        controls = QHBoxLayout()
        for text, callback in [('Check visible', lambda: self.check_visible(True)),
                               ('Uncheck visible', lambda: self.check_visible(False)),
                               ('Load selection', self.load_selection), ('Save selection', self.save_selection)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.count = QLabel()
        layout.addWidget(self.count)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.update_count()

    def names(self):
        return [self.blocks.item(index).text() for index in range(self.blocks.count())
                if self.blocks.item(index).checkState() == Qt.CheckState.Checked]

    def filter(self, text):
        for index in range(self.blocks.count()):
            item = self.blocks.item(index)
            item.setHidden(text.lower() not in item.text().lower())

    def check_visible(self, checked):
        self.blocks.blockSignals(True)
        for index in range(self.blocks.count()):
            item = self.blocks.item(index)
            if not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.blocks.blockSignals(False)
        self.update_count()

    def update_count(self, *args):
        if hasattr(self, 'count'):
            self.count.setText(f'{len(self.names())} of {self.blocks.count()} full blocks selected')

    def validate(self):
        if self.names():
            self.accept()
        else:
            QMessageBox.warning(self, 'Empty palette', 'Select at least one block.')

    def load_selection(self):
        filename, _ = QFileDialog.getOpenFileName(self, 'Load palette selection', '', 'JSON (*.json)')
        if not filename:
            return
        try:
            palette = BlockPalette(custom=filename)
            selected = set(palette.names[1:])
            available = {self.blocks.item(index).text() for index in range(self.blocks.count())}
            if selected-available:
                raise ValueError('Selection contains blocks outside the 26.2 full-block catalog')
            self.blocks.blockSignals(True)
            for index in range(self.blocks.count()):
                item = self.blocks.item(index)
                item.setCheckState(Qt.CheckState.Checked if item.text() in selected else Qt.CheckState.Unchecked)
            self.blocks.blockSignals(False)
            self.update_count()
        except (ValueError, OSError, KeyError, TypeError) as error:
            QMessageBox.warning(self, 'Could not load selection', str(error))

    def save_selection(self):
        if not self.names():
            self.validate()
            return
        filename, _ = QFileDialog.getSaveFileName(self, 'Save palette selection', 'palette.json', 'JSON (*.json)')
        if filename:
            try:
                with atomic_output(Path(filename).with_suffix('.json'), overwrite=True) as stream:
                    json.dump(self.names(), stream, indent=2)
                    stream.write('\n')
            except OSError as error:
                QMessageBox.warning(self, 'Could not save selection', str(error))
