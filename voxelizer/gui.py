import json
import os
import sys
import tempfile
import threading
import time
import uuid

import numpy as np
from concurrent.futures import CancelledError
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, QObject, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QComboBox, QSpinBox,
    QVBoxLayout, QWidget,
)

from .assign import BlockPalette
from .assignment import assign_grid
from .export import export_obj, export_schematic, export_litematic
from .grid import VoxelGrid
from .loader import GLBReader
from .pipeline import voxelize
from .palette_dialog import PaletteDialog
from .preview import Conversion, create_preview
from .preprocess import GridTransform, transform_for_size
from .textures import palette_atlas
from .viewer_server import ViewerServer


STYLE = '''
QMainWindow, QWidget { background: #11151b; color: #d6dce4; font-family: sans-serif; font-size: 12px; }
QWidget#header { background: #151a21; border-bottom: 1px solid #2b323d; }
QLabel, QCheckBox { background: transparent; }
QLabel#brand { font-size: 17px; font-weight: 600; letter-spacing: 2px; color: #eff3f7; }
QLabel#subtitle { color: #778392; font-size: 11px; }
QWidget#panel { background: #1c222b; border-left: 1px solid #2b333f; }
QWidget#panel QLabel { background: transparent; }
QLabel#section { color: #7e8b9b; font-size: 10px; font-weight: 600; letter-spacing: 2px; }
QLabel#filename { color: #eef2f6; font-size: 14px; font-weight: 600; }
QLabel#muted { color: #8793a2; font-size: 11px; }
QLabel#number { color: #dbe4ed; font-size: 12px; }
QPushButton { border: 1px solid #3c4858; background: #262e39; border-radius: 5px; padding: 8px 12px; text-align: left; color: #d4dce6; }
QPushButton:hover { background: #323d4b; border-color: #66798e; }
QPushButton:disabled { color: #596370; background: #202630; border-color: #303844; }
QPushButton:checked { background: #334638; border-color: #8cbe70; color: #c4e4ad; }
QPushButton#primary { background: #b4d995; border-color: #b4d995; color: #172310; font-weight: 600; text-align: center; }
QPushButton#primary:hover { background: #c5e7a9; }
QPushButton#primary:disabled { background: #394632; border-color: #394632; color: #7b8d6c; }
QPushButton#small { padding: 6px 12px; text-align: center; }
QSpinBox, QComboBox { background: #262e39; border: 1px solid #3c4858; border-radius: 4px; padding: 6px; color: #d4dce6; }
QCheckBox { spacing: 9px; padding: 4px 0; color: #b9c4d1; }
QCheckBox::indicator { width: 13px; height: 13px; border-radius: 3px; border: 1px solid #596674; background: #252e39; }
QCheckBox::indicator:checked { background: #b4d995; border-color: #b4d995; }
QProgressBar { background: #11171e; border: none; border-radius: 3px; height: 5px; }
QProgressBar::chunk { background: #a9d08a; border-radius: 3px; }
QFrame#separator { background: #303844; max-height: 1px; min-height: 1px; border: none; }
QStatusBar { background: #11161d; color: #8492a2; border-top: 1px solid #2b333f; font-size: 11px; }
QToolTip { background: #283342; color: #e8edf3; border: 1px solid #596674; padding: 6px; }
'''


class Bridge(QObject):
    command = Signal(str)
    received = Signal(str, str)

    @Slot(str, str)
    def report(self, kind, payload):
        self.received.emit(kind, payload)


class ViewerPage(QWebEnginePage):
    def acceptNavigationRequest(self, url, navigation_type, main_frame):
        return url.host() == '127.0.0.1' or url.scheme() in ('about', 'qrc')

    def javaScriptConsoleMessage(self, level, message, line, source):
        if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            print(f'Viewport: {message} ({source}:{line})', file=sys.stderr)


class Task(QThread):
    completed = Signal(object)
    failed = Signal(str)
    progress = Signal(str, int, int)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation
        self.cancelled = threading.Event()

    def run(self):
        try:
            result = self.operation(self.progress.emit, self.cancelled.is_set)
            self.completed.emit(result)
        except CancelledError:
            self.failed.emit('Cancelled')
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)


def convert_model(filename, preview_path, progress, cancelled, shape=None, keep_aspect=True, axis=0):
    started = time.perf_counter()
    progress('Reading geometry…', 0, 0)
    with GLBReader(filename) as reader:
        bounds = reader.bounds()
        transform = GridTransform.from_bounds(*bounds, [96]) if shape is None else transform_for_size(*bounds, shape, keep_aspect, axis)
        if cancelled():
            raise CancelledError()
        total = reader.triangle_count()
        grid = VoxelGrid(transform.shape, memory_mb=256)
        try:
            progress('Voxelizing… First run may compile the engine.', 0, total)
            stats = voxelize(reader, grid, transform, workers=min(4, os.cpu_count() or 1),
                             progress=lambda count: progress('Voxelizing…', count, total),
                             cancelled=cancelled)
            progress('Preparing colored voxel preview…', 0, 0)
            preview = create_preview(grid, preview_path, cancelled=cancelled, assign_blocks=False)
            stats.update(voxels=grid.count(), total_seconds=time.perf_counter()-started)
            return Conversion(grid, transform, stats, preview)
        except Exception:
            grid.close()
            Path(preview_path).unlink(missing_ok=True)
            raise


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Voxelizer Studio')
        self.resize(1280, 820)
        self.setMinimumSize(900, 620)
        self.workspace = tempfile.TemporaryDirectory(prefix='voxelizer-viewer-')
        channel_script = QFile(':/qtwebchannel/qwebchannel.js')
        if not channel_script.open(QIODevice.OpenModeFlag.ReadOnly):
            raise RuntimeError('Qt WebChannel JavaScript resource is missing')
        Path(self.workspace.name, 'qwebchannel.js').write_bytes(bytes(channel_script.readAll()))
        channel_script.close()
        self.server = ViewerServer(self.workspace.name)
        self.filename = None
        self.model_token = None
        self.preview_token = None
        self.bounds = None
        self.size_axis = 0
        self.result = None
        self.palette = BlockPalette()
        self.task = None
        self.renderer_ready = False
        self.model_ready = False
        self.preview_ready = False
        self.closing = False
        self.cleaned_up = False
        self.bridge = Bridge(self)
        self.bridge.received.connect(self.receive)
        self._build_ui()
        self.refresh()
        QTimer.singleShot(20000, self.check_renderer)

    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget()
        header.setObjectName('header')
        top = QHBoxLayout(header)
        top.setContentsMargins(24, 17, 22, 17)
        brand = QLabel('◈  VOXELIZER')
        brand.setObjectName('brand')
        top.addWidget(brand)
        subtitle = QLabel('STUDIO  /  MESH TO BLOCKS')
        subtitle.setObjectName('subtitle')
        top.addSpacing(16)
        top.addWidget(subtitle)
        top.addStretch()
        self.header_file = QLabel('No model open')
        self.header_file.setObjectName('subtitle')
        top.addWidget(self.header_file)
        layout.addWidget(header)
        body = QHBoxLayout()
        body.setSpacing(0)
        body.setContentsMargins(0, 0, 0, 0)
        self.view = QWebEngineView()
        self.page = ViewerPage(self.view)
        self.view.setPage(self.page)
        self.channel = QWebChannel(self.page)
        self.channel.registerObject('bridge', self.bridge)
        self.page.setWebChannel(self.channel)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.view.setUrl(QUrl(self.server.base_url + 'app/index.html'))
        self.view.loadFinished.connect(self.page_loaded)
        self.page.renderProcessTerminated.connect(lambda *_: self.renderer_failed('The renderer stopped. Restart the application to restore the viewport.'))
        viewport = QWidget()
        viewport_layout = QVBoxLayout(viewport)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.setSpacing(0)
        mode_bar = QWidget()
        mode_layout = QVBoxLayout(mode_bar)
        mode_layout.setContentsMargins(16, 8, 16, 6)
        mode_layout.setSpacing(5)
        mode_row = QHBoxLayout()
        mode_layout.addLayout(mode_row)
        self.modes = QButtonGroup(self)
        self.mode_buttons = {}
        for mode, text in [('original', 'Original mesh'), ('voxels', 'Colored voxels'), ('minecraft', 'Minecraft blocks')]:
            button = QPushButton(text)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, name=mode: self.set_mode(name))
            self.modes.addButton(button)
            self.mode_buttons[mode] = button
            mode_row.addWidget(button)
        self.mode_buttons['original'].setChecked(True)
        self.mode_hint = QLabel('Original materials and textures')
        self.mode_hint.setObjectName('muted')
        self.mode_hint.setWordWrap(True)
        mode_layout.addWidget(self.mode_hint)
        viewport_layout.addWidget(mode_bar)
        viewport_layout.addWidget(self.view, 1)
        body.addWidget(viewport, 1)
        panel = QWidget()
        panel.setObjectName('panel')
        side = QVBoxLayout(panel)
        side.setContentsMargins(18, 18, 18, 16)
        side.setSpacing(7)
        self.section(side, '01  /  SOURCE')
        self.open_button = QPushButton('＋  Open model')
        self.open_button.setToolTip('Open a GLTF or GLB file (Ctrl+O)')
        self.open_button.clicked.connect(self.open_model)
        side.addWidget(self.open_button)
        self.file_label = QLabel('Nothing loaded')
        self.file_label.setObjectName('filename')
        self.file_label.setWordWrap(True)
        side.addWidget(self.file_label)
        hint = QLabel('GLTF / GLB · Local files')
        hint.setObjectName('muted')
        side.addWidget(hint)
        self.separator(side)
        self.section(side, '02  /  SIZE & VOXELIZE')
        self.size_inputs = [None]*3
        for axis, label in ((2, 'Length (Z)'), (0, 'Breadth (X)'), (1, 'Height (Y)')):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            spin = QSpinBox()
            spin.setRange(1, 1000000)
            spin.setValue(96)
            spin.setSuffix(' blocks')
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda value, index=axis: self.update_size(index))
            self.size_inputs[axis] = spin
            row.addWidget(spin)
            side.addLayout(row)
        self.aspect_check = QCheckBox('Keep proportions')
        self.aspect_check.setChecked(True)
        self.aspect_check.toggled.connect(lambda _: self.update_size())
        side.addWidget(self.aspect_check)
        self.size_label = QLabel('Load a model to calculate block dimensions.')
        self.size_label.setObjectName('muted')
        self.size_label.setWordWrap(True)
        side.addWidget(self.size_label)
        self.convert_button = QPushButton('2. Voxelize mesh  →')
        self.convert_button.setObjectName('primary')
        self.convert_button.clicked.connect(self.convert)
        side.addWidget(self.convert_button)
        self.separator(side)
        self.section(side, '03  /  ASSIGN MINECRAFT BLOCKS')
        self.palette_button = QPushButton('Select Minecraft blocks…')
        self.palette_button.clicked.connect(self.choose_palette)
        side.addWidget(self.palette_button)
        self.palette_label = QLabel(f'{len(self.palette.names)-1} blocks · Minecraft 26.2')
        self.palette_label.setObjectName('muted')
        side.addWidget(self.palette_label)
        self.assign_button = QPushButton('3. Assign Minecraft blocks  →')
        self.assign_button.setObjectName('primary')
        self.assign_button.clicked.connect(self.assign_blocks)
        side.addWidget(self.assign_button)
        self.separator(side)
        self.section(side, '04  /  EXPORT')
        self.export_type = QComboBox()
        self.export_type.addItem('Schematic (.schem)', '.schem')
        self.export_type.addItem('Litematica (.litematic)', '.litematic')
        self.export_type.addItem('Colored voxel mesh (.obj)', '.obj')
        self.export_type.currentIndexChanged.connect(lambda _: self.refresh())
        side.addWidget(self.export_type)
        self.export_button = QPushButton('↗  Export result')
        self.export_button.clicked.connect(self.export_result)
        side.addWidget(self.export_button)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        side.addWidget(self.progress_bar)
        self.progress_label = QLabel('Open a model to begin.')
        self.progress_label.setObjectName('muted')
        self.progress_label.setWordWrap(True)
        side.addWidget(self.progress_label)
        self.cancel_button = QPushButton('Cancel operation')
        self.cancel_button.setObjectName('small')
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.hide()
        side.addWidget(self.cancel_button)
        side.addStretch(1)
        self.separator(side)
        self.section(side, 'VIEWPORT')
        self.grid_check = QCheckBox('Show ground grid')
        self.grid_check.setChecked(True)
        self.grid_check.toggled.connect(lambda visible: self.send('grid', visible=visible))
        side.addWidget(self.grid_check)
        rotate = QCheckBox('Turntable')
        rotate.toggled.connect(lambda enabled: self.send('rotate', enabled=enabled))
        side.addWidget(rotate)
        frame = QPushButton('Frame model  ·  F')
        frame.setObjectName('small')
        frame.clicked.connect(lambda: self.send('frame'))
        side.addWidget(frame)
        self.stats_label = QLabel('— triangles  /  — voxels')
        self.stats_label.setObjectName('muted')
        self.stats_label.setWordWrap(True)
        side.addWidget(self.stats_label)
        for button in panel.findChildren(QPushButton):
            button.setMinimumHeight(34)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(288)
        scroll.setWidget(panel)
        body.addWidget(scroll)
        layout.addLayout(body, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage('Starting 3D viewport…')
        for shortcut, callback in [('Ctrl+O', self.open_model), ('F', lambda: self.send('frame'))]:
            action = QAction(self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(callback)
            self.addAction(action)

    def section(self, layout, text):
        label = QLabel(text)
        label.setObjectName('section')
        layout.addWidget(label)

    def separator(self, layout):
        line = QFrame()
        line.setObjectName('separator')
        layout.addSpacing(4)
        layout.addWidget(line)
        layout.addSpacing(4)

    def send(self, kind, **payload):
        if self.renderer_ready:
            self.bridge.command.emit(json.dumps({'type': kind, **payload}))

    def refresh(self):
        busy = self.task is not None or self.closing
        voxelized = self.result is not None and self.preview_ready
        assigned = voxelized and self.result.palette is not None
        self.open_button.setEnabled(self.renderer_ready and not busy)
        self.convert_button.setEnabled(self.model_ready and self.bounds is not None and self.renderer_ready and not busy)
        self.assign_button.setEnabled(voxelized and self.renderer_ready and not busy)
        self.assign_button.setToolTip('Assign the selected palette to the voxelized mesh' if voxelized else 'Complete step 2: Voxelize mesh first')
        self.export_button.setEnabled(not busy and (voxelized if self.export_type.currentData() == '.obj' else assigned))
        self.export_type.setEnabled(not busy)
        self.palette_button.setEnabled(not busy)
        self.aspect_check.setEnabled(self.model_ready and not busy)
        for axis, spin in enumerate(self.size_inputs):
            editable = self.bounds is not None and self.bounds[1][axis] > self.bounds[0][axis]
            spin.setEnabled(self.model_ready and editable and not busy)
        for mode, button in self.mode_buttons.items():
            available = self.model_ready if mode == 'original' else assigned if mode == 'minecraft' else voxelized
            button.setEnabled(self.renderer_ready and available)

    @Slot(str, str)
    def receive(self, kind, payload):
        data = json.loads(payload)
        if kind == 'ready':
            self.renderer_ready = True
            self.statusBar().showMessage('Ready · Open a GLTF or GLB model')
        elif kind == 'model' and data.get('token') == self.model_token:
            self.model_ready = True
            self.initialize_size(data['lower'], data['upper'])
            self.stats_label.setText(f"{data['triangles']:,} triangles  /  — voxels")
            self.progress_label.setText('Ready to voxelize.')
            self.statusBar().showMessage('Model loaded · Drag to orbit, scroll to zoom')
        elif kind == 'preview' and data.get('token') == self.preview_token:
            self.preview_ready = True
            assigned = self.result is not None and self.result.palette is not None
            if self.result:
                self.progress_label.setText('Blocks assigned. Ready to export.' if assigned else 'Voxelization complete. Next: Assign Minecraft blocks.')
            self.set_mode('minecraft' if assigned else 'voxels')
            self.statusBar().showMessage('Step 3 complete · Minecraft blocks assigned' if assigned else 'Step 2 complete · Colored voxels ready')
        elif kind == 'error' and data.get('token') == self.model_token:
            self.model_ready = False
            self.show_error('Could not open model', data['message'])
        elif kind == 'preview-error' and data.get('token') == self.preview_token:
            self.preview_ready = getattr(self, 'previous_preview_ready', False)
            if self.result and self.preview_ready:
                if self.result.assignment:
                    self.result.assignment.close()
                    self.result.assignment = None
                self.result.palette = None
                self.send('unassign')
                self.set_mode('voxels')
            else:
                self.set_mode('original')
            self.show_error('Could not render voxels', data['message'])
        elif kind == 'renderer-error':
            self.renderer_failed(data['message'])
        self.refresh()

    def page_loaded(self, success):
        if not success:
            self.renderer_failed('The local viewport page could not load.')

    def check_renderer(self):
        if not self.renderer_ready and not self.closing:
            self.renderer_failed('The 3D viewport could not start. Check your graphics driver and the terminal output.')

    def renderer_failed(self, message):
        self.renderer_ready = False
        self.progress_label.setText(message)
        self.statusBar().showMessage(message)
        self.refresh()

    def open_model(self):
        if self.task or not self.renderer_ready:
            return
        filename, _ = QFileDialog.getOpenFileName(self, 'Open 3D model', str(Path.cwd() / 'meshes'), 'GLTF models (*.glb *.gltf)')
        if filename:
            self.load_model(filename)

    def load_model(self, filename):
        if self.task:
            return
        self.filename = Path(filename).resolve()
        self.model_token = uuid.uuid4().hex
        self.model_ready = self.preview_ready = False
        self.bounds = None
        self.preview_token = None
        if self.result:
            self.result.close()
            self.result = None
        for path in Path(self.workspace.name).glob('*.bin'):
            path.unlink(missing_ok=True)
        self.file_label.setText(self.filename.name)
        self.file_label.setToolTip(str(self.filename))
        self.header_file.setText(self.filename.name)
        self.progress_label.setText('Loading original mesh…')
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.stats_label.setText('— triangles  /  — voxels')
        self.set_mode('original')
        self.send('model', url=self.server.model_url(self.filename), token=self.model_token)
        self.refresh()

    def set_mode(self, mode):
        if mode == 'minecraft' and (self.result is None or self.result.palette is None or not self.preview_ready):
            return
        self.mode_buttons[mode].setChecked(True)
        hints = {'original': 'Original materials and textures', 'voxels': 'Colors sampled from the original surface',
                 'minecraft': 'Minecraft face textures · Click a block to inspect its name'}
        self.mode_hint.setText(hints[mode])
        self.send('mode', mode=mode)

    def start_task(self, operation, complete, cancellable=False):
        self.task = Task(operation, self)
        self.task.completed.connect(complete)
        self.task.failed.connect(self.task_failed)
        self.task.progress.connect(self.update_progress)
        self.task.finished.connect(self.task_finished)
        self.cancel_button.setVisible(cancellable)
        self.task.start()
        self.refresh()

    def convert(self):
        if self.task or not self.model_ready or self.bounds is None:
            return
        preview_path = Path(self.workspace.name) / f'{uuid.uuid4().hex}.bin'
        filename = self.filename
        shape = tuple(spin.value() for spin in self.size_inputs)
        keep_aspect, axis = self.aspect_check.isChecked(), self.size_axis
        self.start_task(lambda progress, cancelled: convert_model(filename, preview_path, progress, cancelled, shape, keep_aspect, axis),
                        lambda result: self.converted(result, preview_path), cancellable=True)

    def converted(self, result, preview_path):
        if self.closing:
            result.close()
            return
        if self.result:
            self.result.close()
        self.result = result
        self.preview_ready = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        stats = result.stats
        self.stats_label.setText(f"{stats['triangles']:,} triangles  /  {stats['voxels']:,} voxels")
        self.progress_label.setText(f"Converted in {stats['total_seconds']:.2f}s · Rendering preview…")
        self.show_preview(preview_path, result.preview)

    def update_progress(self, label, value, maximum):
        if self.closing:
            return
        self.progress_label.setText(label)
        self.progress_bar.setRange(0, maximum)
        self.progress_bar.setValue(value)
        self.statusBar().showMessage(label)

    def cancel(self):
        if self.task:
            self.task.cancelled.set()
            self.cancel_button.setEnabled(False)
            self.progress_label.setText('Cancelling after the current batch…')

    def task_failed(self, message):
        if self.closing:
            return
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        if message == 'Cancelled':
            self.progress_label.setText('Conversion cancelled. You can try again.')
            self.statusBar().showMessage('Cancelled')
        else:
            self.show_error('Operation failed', message)

    def task_finished(self):
        task, self.task = self.task, None
        task.deleteLater()
        self.cancel_button.hide()
        self.cancel_button.setEnabled(True)
        self.refresh()
        if self.closing:
            QTimer.singleShot(0, self.close)

    def show_preview(self, path, preview):
        self.preview_token = uuid.uuid4().hex
        self.previous_preview_ready = self.preview_ready
        self.preview_ready = False
        payload = dict(preview)
        if preview.get('assigned') and self.result.palette:
            atlas = palette_atlas(self.result.palette)
            atlas['url'] = self.server.base_url+'textures/block_atlas_26_2.png'
            payload['atlas'] = atlas
        self.send('preview', url=self.server.preview_url(path), token=self.preview_token, **payload)

    def assign_blocks(self):
        if self.task or self.result is None or not self.preview_ready:
            return
        palette = self.palette
        path = Path(self.workspace.name)/f'{uuid.uuid4().hex}.bin'
        grid = self.result.grid
        def operation(progress, cancelled):
            progress('Assigning Minecraft blocks…', 0, grid.shape[2])
            assignment = assign_grid(grid, palette, progress=lambda value, maximum: progress('Assigning Minecraft blocks…', value, maximum), cancelled=cancelled)
            try:
                progress('Preparing textured block preview…', 0, 0)
                preview = create_preview(grid, path, cancelled=cancelled, palette=palette, assigned_indices=assignment.values)
                return preview, assignment
            except Exception:
                assignment.close()
                raise
        self.start_task(operation, lambda result: self.blocks_assigned(palette, result[0], result[1], path), cancellable=True)

    def blocks_assigned(self, palette, preview, assignment, path):
        if self.closing:
            assignment.close()
            return
        if self.result.assignment:
            self.result.assignment.close()
        self.result.assignment = assignment
        self.result.palette = palette
        self.result.preview = preview
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_label.setText('Rendering Minecraft blocks…')
        self.show_preview(path, preview)

    def export_result(self):
        if self.task or self.result is None or not self.preview_ready:
            return
        suffix = self.export_type.currentData()
        if suffix != '.obj' and self.result.palette is None:
            return
        filters = {'.schem': 'Minecraft 26.2 schematic (*.schem)',
                   '.litematic': 'Litematica (*.litematic)', '.obj': 'Wavefront OBJ (*.obj)'}
        filename, _ = QFileDialog.getSaveFileName(self, 'Export voxel result', str(self.filename.with_suffix(suffix)), filters[suffix])
        if not filename:
            return
        path = Path(filename).with_suffix(suffix)
        if path.resolve() == self.filename:
            self.show_error('Could not export', 'Choose a different path from the input model.')
            return
        if path.exists():
            answer = QMessageBox.question(self, 'Replace file?', f'Replace {path.name}?')
            if answer != QMessageBox.StandardButton.Yes:
                return
        grid, palette = self.result.grid, self.result.assignment
        def operation(progress, cancelled):
            progress('Exporting full-resolution result…', 0, 0)
            if suffix == '.obj':
                export_obj(grid, path, overwrite=True, greedy=True)
            elif suffix == '.litematic':
                export_litematic(grid, palette, path, overwrite=True)
            else:
                export_schematic(grid, palette, path, overwrite=True)
            return str(path)
        self.start_task(operation, self.exported)

    def choose_palette(self):
        if self.task:
            return
        dialog = PaletteDialog(self.palette, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.palette = BlockPalette(selected=dialog.names())
        self.palette_label.setText(f'{len(self.palette.names)-1} blocks · Minecraft 26.2')
        if self.result:
            if self.result.assignment:
                self.result.assignment.close()
                self.result.assignment = None
            self.result.palette = None
            self.result.preview['assigned'] = False
            self.send('unassign')
            self.set_mode('voxels')
            self.progress_label.setText('Palette changed. Click Assign Minecraft blocks.')
        self.refresh()

    def initialize_size(self, lower, upper):
        self.bounds = (np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
        self.size_axis = int(np.argmax(self.bounds[1]-self.bounds[0]))
        transform = GridTransform.from_bounds(*self.bounds, [96])
        self.set_size_values(transform.shape)
        self.update_size()

    def set_size_values(self, shape):
        for axis, (spin, dimension) in enumerate(zip(self.size_inputs, shape)):
            spin.blockSignals(True)
            flat = self.bounds is not None and self.bounds[1][axis] == self.bounds[0][axis]
            spin.setRange(1, 1 if flat else max(1000000, int(dimension)))
            spin.setValue(int(dimension))
            spin.blockSignals(False)

    def update_size(self, axis=None):
        if self.bounds is None or self.task:
            return
        if axis is not None:
            self.size_axis = axis
        shape = tuple(spin.value() for spin in self.size_inputs)
        transform = transform_for_size(*self.bounds, shape, self.aspect_check.isChecked(), self.size_axis)
        self.set_size_values(transform.shape)
        width, height, length = transform.shape
        self.size_label.setText(f'L {length} × B {width} × H {height} blocks')
        self.size_label.setToolTip(f'Bounding volume: {width*height*length:,} cells. Occupied block count is calculated after voxelization.')
        if self.result:
            self.result.close()
            self.result = None
            self.preview_ready = False
            self.preview_token = None
            self.send('clear-preview')
            self.set_mode('original')
            self.stats_label.setText('Size changed · Voxelize again')
        dimensions = ((self.bounds[1]-self.bounds[0])*transform.scale).tolist()
        self.send('resize-model', dimensions=dimensions)
        self.progress_label.setText('Size ready. Click Voxelize mesh.')
        self.refresh()

    def exported(self, filename):
        if not self.closing:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_label.setText(f'Saved {Path(filename).name}')
            self.statusBar().showMessage(f'Saved {filename}')

    def show_error(self, title, message):
        self.progress_label.setText(message)
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, title, message)

    def closeEvent(self, event: QCloseEvent):
        if self.task:
            self.closing = True
            self.task.cancelled.set()
            self.statusBar().showMessage('Waiting for the current operation to stop…')
            self.refresh()
            event.ignore()
            return
        if not self.cleaned_up:
            self.cleaned_up = True
            self.view.stop()
            self.channel.deregisterObject(self.bridge)
            if self.result:
                self.result.close()
            self.server.close()
            self.workspace.cleanup()
        event.accept()


def main():
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    application = QApplication(sys.argv)
    application.setApplicationName('Voxelizer Studio')
    application.setStyle('Fusion')
    application.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == '__main__':
    raise SystemExit(main())
