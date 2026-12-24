"""Exercise the published desktop updater against actual candidate release archives."""
import argparse
import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Thread

from PyQt6.QtCore import QCoreApplication, QEventLoop, QTimer


def _record(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'name': path.name, 'size': path.stat().st_size, 'digest': 'sha256:' + digest.hexdigest()}


def _wait_for(signal, action, terminal):
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    result = []

    def receive(*args):
        if args[0] in terminal:
            result.extend(args)
            loop.quit()

    signal.connect(receive)
    try:
        if action() is False:
            raise RuntimeError('The published updater refused to start')
        if not result:
            timer.start(180_000)
            loop.exec()
        if not result:
            raise RuntimeError('The published updater did not reach a terminal state')
        return result[0]
    finally:
        timer.stop()
        signal.disconnect(receive)


def run(source, installed, full, patch, reconstructed):
    sys.path.insert(0, str(source))
    try:
        from ui.qt_runtime import install_qt_bridges
    except ImportError:
        pass
    else:
        install_qt_bridges()
    from constants import app_display_version
    from controllers.update_manager import STATE_CANCELLED, STATE_FAILED, STATE_READY, UpdateManager
    from utils import release_delta, self_update, updater

    manifest = release_delta.read_manifest(patch)
    base, target, platform = (manifest[key] for key in ('from', 'to', 'platform'))
    if 'v' + app_display_version() != base or release_delta.platform_key() != platform:
        raise ValueError('The published updater version or host does not match the delta base')
    executable = release_delta.EXECUTABLES[platform]
    expected = next(entry['sha256'] for entry in manifest['entries'] if entry['path'] == executable)
    kind, _ = updater.platform_asset_kinds()
    delta_route = f'/download/releases/{target}/delta/{base}/{platform}'
    full_route = f'/download/releases/{target}/{kind}'
    files = {delta_route: patch, full_route: full}
    delta_record = {**_record(patch), 'name': release_delta.delta_name(target, base, platform),
                    'from': base, 'platform': platform}
    metadata = {'tag': target, 'assets': {kind: _record(full)}, 'deltas': [delta_record]}
    requests = []

    class Mirror(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if self.path == '/api/updates?channel=stable':
                body = json.dumps(metadata).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            path = files.get(self.path)
            if path is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Length', str(path.stat().st_size))
            self.end_headers()
            with path.open('rb') as stream:
                shutil.copyfileobj(stream, self.wfile, 1024 * 1024)

        def log_message(self, *_args):
            pass

    scratch = reconstructed.parent / 'updater-scratch'
    scratch.mkdir()
    tempfile.tempdir = str(scratch)
    os.environ['OPENFOCUS_DATA_DIR'] = str(scratch / 'profile')
    os.environ['NO_PROXY'] = '127.0.0.1'
    # Run the tagged desktop updater against the extracted portable installation.
    sys.frozen = True
    sys.executable = str(installed / executable)
    app = QCoreApplication([])
    manager = UpdateManager(None)
    manager.set_auto_download(False)
    errors = []
    manager.error.connect(lambda _title, detail: errors.append(detail))

    def check(delta_expected):
        state = _wait_for(manager.check_finished, manager.check, {'update', 'latest', 'error'})
        offer = manager._offer
        if (state != 'update' or offer is None or offer.tag != target or
                offer.digest != metadata['assets'][kind]['digest']):
            raise RuntimeError(f'The published updater did not select the {target} full package')
        if delta_expected:
            if (offer.delta is None or offer.delta.name != delta_record['name'] or
                    offer.delta.digest != delta_record['digest']):
                raise RuntimeError(f'The published updater did not select the {base} delta')
        elif offer.delta is not None:
            raise RuntimeError('The published updater selected an unadvertised delta')
        return offer

    def stage(case, planned_requests, *, retain_tree=False):
        requests.clear()
        offer = check(True)
        errors.clear()
        state = _wait_for(manager.state_changed, lambda: manager.download(offer.tag, offer.url),
                          {STATE_READY, STATE_FAILED, STATE_CANCELLED})
        staging = Path(self_update.staging_root_for(target))
        tree = staging / installed.name
        if state != STATE_READY or requests[1:] != planned_requests:
            raise RuntimeError(f'{case}: {state}; requests={requests}; errors={errors}')
        manager._stage.wait()
        if _record(tree / executable)['digest'] != 'sha256:' + expected:
            raise ValueError(f'{case}: staged executable differs from the target')
        if retain_tree:
            tree.rename(reconstructed)
        self_update.discard_staging(target)
        Path(self_update.full_package_path(target)).unlink(missing_ok=True)
        print(f'{platform} {base} -> {target}: {case}, ready via {planned_requests}', flush=True)

    with ThreadingHTTPServer(('127.0.0.1', 0), Mirror) as server:
        origin = f'http://127.0.0.1:{server.server_port}'
        updater.RELEASES_API_URL = origin + '/api/updates'
        updater.RELEASE_DOWNLOAD_URL = origin + '/download/releases'
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            stage('matching base', [delta_route], retain_tree=True)
            del files[delta_route]
            stage('delta unavailable (404)', [delta_route, full_route])
            files[delta_route] = patch
            with (installed / executable).open('r+b') as stream:
                first = stream.read(1)
                stream.seek(0)
                stream.write(bytes([first[0] ^ 1]))
            stage('installed base mismatch', [delta_route, full_route])
            metadata['deltas'] = []
            check(False)
            print(f'{platform} {base} -> {target}: absent delta metadata selects the full package', flush=True)
        finally:
            server.shutdown()
            worker.join()
            manager.shutdown()
            app.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ('source', 'installed', 'full', 'patch', 'reconstructed'):
        parser.add_argument(parameter, type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.installed.resolve(), args.full.resolve(), args.patch.resolve(),
        args.reconstructed.resolve())


if __name__ == '__main__':
    main()
