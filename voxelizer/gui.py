import json
import os
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import CancelledError
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, QObject, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from .assign import BlockPalette
from .export import export_obj, export_schematic
from .grid import VoxelGrid
from .loader import GLBReader
from .pipeline import voxelize
from .preview import Conversion, create_preview
from .preprocess import GridTransform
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


def convert_model(filename, preview_path, progress, cancelled):
    started = time.perf_counter()
    progress('Reading geometry…', 0, 0)
    with GLBReader(filename) as reader:
        transform = GridTransform.from_bounds(*reader.bounds(), [96])
        if cancelled():
            raise CancelledError()
        total = reader.triangle_count()
        grid = VoxelGrid(transform.shape, memory_mb=256)
        try:
            progress('Voxelizing… First run may compile the engine.', 0, total)
            stats = voxelize(reader, grid, transform, workers=min(4, os.cpu_count() or 1),
                             progress=lambda count: progress('Voxelizing…', count, total),
                             cancelled=cancelled)
            progress('Preparing voxel and Minecraft previews…', 0, 0)
            preview = create_preview(grid, preview_path, cancelled=cancelled)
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
        self.result = None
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
        body.addWidget(self.view, 1)
        panel = QWidget()
        panel.setObjectName('panel')
        side = QVBoxLayout(panel)
        side.setContentsMargins(22, 22, 22, 20)
        side.setSpacing(9)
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
        self.section(side, '02  /  VIEW MODE')
        self.modes = QButtonGroup(self)
        self.mode_buttons = {}
        for mode, text in [('original', '01    Original mesh'), ('voxels', '02    Colored voxels'), ('minecraft', '03    Minecraft blocks')]:
            button = QPushButton(text)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, name=mode: self.set_mode(name))
            self.modes.addButton(button)
            self.mode_buttons[mode] = button
            side.addWidget(button)
        self.mode_buttons['original'].setChecked(True)
        self.mode_hint = QLabel('Original materials and textures')
        self.mode_hint.setObjectName('muted')
        self.mode_hint.setWordWrap(True)
        side.addWidget(self.mode_hint)
        self.separator(side)
        self.section(side, '03  /  CONVERT')
        self.convert_button = QPushButton('Voxelize model  →')
        self.convert_button.setObjectName('primary')
        self.convert_button.clicked.connect(self.convert)
        side.addWidget(self.convert_button)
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
        self.cancel_button = QPushButton('Cancel conversion')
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
        self.open_button.setEnabled(self.renderer_ready and not busy)
        self.convert_button.setEnabled(self.model_ready and self.renderer_ready and not busy)
        self.export_button.setEnabled(self.result is not None and not busy)
        for mode, button in self.mode_buttons.items():
            button.setEnabled(self.renderer_ready and (self.model_ready if mode == 'original' else self.preview_ready))

    @Slot(str, str)
    def receive(self, kind, payload):
        data = json.loads(payload)
        if kind == 'ready':
            self.renderer_ready = True
            self.statusBar().showMessage('Ready · Open a GLTF or GLB model')
        elif kind == 'model' and data.get('token') == self.model_token:
            self.model_ready = True
            self.stats_label.setText(f"{data['triangles']:,} triangles  /  — voxels")
            self.progress_label.setText('Ready to voxelize.')
            self.statusBar().showMessage('Model loaded · Drag to orbit, scroll to zoom')
        elif kind == 'preview':
            self.preview_ready = True
            if self.result:
                self.progress_label.setText(f"Converted in {self.result.stats['total_seconds']:.2f}s · Ready")
            self.set_mode('voxels')
            self.statusBar().showMessage('Voxelization complete · Switch view modes to compare')
        elif kind == 'error' and data.get('token') == self.model_token:
            self.model_ready = False
            self.show_error('Could not open model', data['message'])
        elif kind == 'preview-error':
            self.preview_ready = False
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
        self.mode_buttons[mode].setChecked(True)
        hints = {'original': 'Original materials and textures', 'voxels': 'Colors sampled from the original surface',
                 'minecraft': 'Assigned block colors · Click a block to inspect its name'}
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
        if self.task or not self.model_ready:
            return
        preview_path = Path(self.workspace.name) / f'{uuid.uuid4().hex}.bin'
        filename = self.filename
        self.start_task(lambda progress, cancelled: convert_model(filename, preview_path, progress, cancelled),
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
        self.send('preview', url=self.server.preview_url(preview_path), **result.preview)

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

    def export_result(self):
        if self.task or self.result is None:
            return
        filename, selected = QFileDialog.getSaveFileName(self, 'Export voxel result', str(self.filename.with_suffix('.schem')),
                                                        'Minecraft schematic (*.schem);;Legacy schematic (*.schematic);;Wavefront OBJ (*.obj)')
        if not filename:
            return
        suffix = '.schematic' if '*.schematic' in selected else '.obj' if '*.obj' in selected else '.schem'
        path = Path(filename)
        if path.suffix.lower() not in ('.obj', '.schem', '.schematic'):
            path = path.with_suffix(suffix)
        if path.resolve() == self.filename:
            self.show_error('Could not export', 'Choose a different path from the input model.')
            return
        if path.exists():
            answer = QMessageBox.question(self, 'Replace file?', f'Replace {path.name}?')
            if answer != QMessageBox.StandardButton.Yes:
                return
        grid = self.result.grid
        def operation(progress, cancelled):
            progress('Exporting full-resolution result…', 0, 0)
            if path.suffix.lower() == '.obj':
                export_obj(grid, path, overwrite=True, greedy=True)
            else:
                legacy = path.suffix.lower() == '.schematic'
                export_schematic(grid, BlockPalette(legacy=legacy), path, legacy=legacy, overwrite=True)
            return str(path)
        self.start_task(operation, self.exported)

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
