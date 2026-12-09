import argparse
import json
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication

from voxelizer.gui import MainWindow, STYLE


def main():
    parser = argparse.ArgumentParser(description='Exercise desktop loading, conversion, and all three render modes.')
    parser.add_argument('model', type=Path, nargs='?', default=Path('meshes/kettle.glb'))
    parser.add_argument('--screenshots', type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    success = False

    def capture(name):
        if args.screenshots:
            window.grab().save(str(args.screenshots / f'{name}.png'))

    def fail(title, message):
        print(f'{title}: {message}', flush=True)
        app.quit()

    def finish():
        def inspected(value):
            nonlocal success
            state = json.loads(value) if value else {}
            print(json.dumps(state, indent=2), flush=True)
            success = bool(state.get('original') and state.get('voxels') and state.get('mode') == 'minecraft')
            capture('minecraft')
            window.close()
            app.quit()
        window.page.runJavaScript('JSON.stringify(window.viewerState())', inspected)

    def event(kind, payload):
        if kind == 'ready':
            QTimer.singleShot(0, lambda: window.load_model(args.model))
        elif kind == 'model':
            QTimer.singleShot(600, lambda: capture('original'))
            QTimer.singleShot(900, window.convert)
        elif kind == 'preview':
            QTimer.singleShot(600, lambda: capture('voxels'))
            QTimer.singleShot(900, lambda: window.set_mode('minecraft'))
            QTimer.singleShot(1500, finish)
        elif kind in ('renderer-error', 'error', 'preview-error'):
            fail(kind, payload)

    window.show_error = fail
    window.bridge.received.connect(event)
    QTimer.singleShot(120000, lambda: fail('Timeout', 'GUI smoke test did not complete'))
    app.exec()
    if window.task:
        window.task.cancelled.set()
        window.task.wait()
        if not success:
            window.task = None
    window.close()
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
