"""Loopback-only workbench. Run with .venv-sim/python -m workbench.server."""
import argparse
import base64
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import secrets
import subprocess
import threading
from urllib.parse import parse_qs, quote, urlsplit
import uuid
import webbrowser

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / 'static'
PREFERRED = 'runs/reconstructed_scenes/L2_multiview_20261120_v1/scene.json'
REPLAY_CONFIG = 'configs/ve_recovery_L2_multiview_expanded.json'
TOKEN = secrets.token_urlsafe(32)
MAX_BODY = 40 * 1024 * 1024


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def inside(value, allowed=('runs',)):
    if not isinstance(value, str) or not value:
        raise ValueError('缺少有效路径')
    path = (PROJECT / value).resolve()
    if not any(path.is_relative_to((PROJECT / folder).resolve()) for folder in allowed):
        raise ValueError('只能访问项目中的场景和实验文件')
    return path


def relative(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()


def asset(path):
    try:
        path = inside(str(path), ('runs', 'docs'))
        return '/asset?path=' + quote(relative(path), safe='') if path.is_file() else None
    except (ValueError, OSError):
        return None


def scene_record(path):
    data = read(path)
    geo = data.get('geometry') or read(inside(data['geometry_path']))
    objects = geo.get('objects', {})
    if not objects:
        raise ValueError('场景没有物品')
    photos = []
    views = geo.get('segmentation_views', [])
    if geo.get('segmentation_path'):
        views = [{'path': geo['segmentation_path']}]
    for view in views:
        try:
            metadata = read(inside(view['path']))
            capture = inside(metadata['capture'])
            photos.append({'name': capture.name, 'url': asset(capture / 'rgb.png')})
        except (ValueError, KeyError, OSError):
            continue
    validation = path.parent / 'simulation_check/validation.json'
    check = read(validation) if validation.exists() else {}
    checked = check.get('initial_modeled_scene_passed') is True
    return {'id': relative(path), 'name': data.get('scene_id', path.parent.name),
            'objects': [{'name': name, 'points': item.get('measured_surface_points'),
                         'shape': item.get('shape', ''), 'label': item.get('visual_label', index + 1)}
                        for index, (name, item) in enumerate(objects.items())],
            'photos': photos, 'preview': asset(path.parent / 'pointcloud_preview.png'),
            'reprojection': asset(path.parent / 'reprojection_check.png'),
            'has_cloud': bool(asset(data.get('pointcloud_path', ''))),
            'fusion': bool(geo.get('segmentation_views')), 'checked': checked,
            'observation_ranking_supported': bool(geo.get('registration') and geo.get('fusion_report')),
            'validation': asset(validation), 'target': data.get('target'),
            'replay': relative(path) == PREFERRED and (PROJECT / REPLAY_CONFIG).exists()}


def run_record(path):
    data = read(path)
    config_path = path.parent / 'config.json'
    config = read(config_path) if config_path.exists() else {}
    status = data.get('status', 'unknown')
    # A historical "running" file is not evidence of a live process.
    owned = next((j for j in JOBS.list() if j.get('output') == relative(path.parent)), None)
    if status == 'running' and (not owned or owned['status'] != 'running'):
        status = owned['status'] if owned and owned['status'] in ('interrupted', 'cancelled', 'failed') else 'unconfirmed'
    steps = data.get('steps', [])
    audit_path = path.parent / 'audit.json'
    audit = read(audit_path) if audit_path.exists() else {}
    return {'id': relative(path), 'name': path.parent.name, 'status': status,
            'scene': config.get('scene'), 'steps': steps,
            'kind': '固定方案回放' if 've_recovery' in path.parts else '自动清障搜索',
            'elapsed': data.get('elapsed_seconds'), 'animation': asset(path.parent / 'sequence.gif'),
            'overview': asset(path.parent / 'sequence_overview.png'),
            'report': asset(path.parent / 'report.md'), 'summary': asset(path),
            'observation_ranking': asset(path.parent / 'observation_ranking.json'),
            'experimental_methods': data.get('experimental_methods', {}),
            'audit': asset(audit_path), 'verified': bool(audit.get('passed')),
            'metrics': audit.get('executions', []), 'mtime': path.stat().st_mtime}


def catalog():
    scenes, captures, runs, warnings = [], [], [], []
    for path in (PROJECT / 'runs/reconstructed_scenes').rglob('scene.json'):
        try:
            scenes.append(scene_record(path))
        except (ValueError, KeyError, OSError) as exc:
            warnings.append(f'{path.parent.name}：{exc}')
    for path in sorted((PROJECT / 'runs/gemini_static').glob('*/report.json')):
        try:
            report = read(path)
            captures.append({'id': relative(path.parent), 'name': path.parent.name,
                             'photo': asset(path.parent / 'rgb.png'),
                             'valid': report.get('quality', {}).get('valid_fraction'),
                             'frames': report.get('quality', {}).get('frames_used')})
        except (ValueError, OSError) as exc:
            warnings.append(f'{path.parent.name}：{exc}')
    for group in ('automatic_clearing', 've_recovery'):
        for path in (PROJECT / 'runs' / group).glob('*/summary.json'):
            try:
                runs.append(run_record(path))
            except (ValueError, OSError, KeyError) as exc:
                warnings.append(f'{path.parent.name}：{exc}')
    scenes.sort(key=lambda s: (s['id'] != PREFERRED, s['name']))
    runs.sort(key=lambda r: r['mtime'], reverse=True)
    environments = {name: (PROJECT / f'.venv-{name}/Scripts/python.exe').exists()
                    for name in ('sim', 'vision', 'camera')}
    return {'scenes': scenes, 'captures': captures, 'runs': runs, 'warnings': warnings,
            'environments': environments, 'token': TOKEN,
            'project': str(PROJECT), 'jobs': JOBS.list()}


def cloud(scene):
    data = read(inside(scene))
    path = inside(data['pointcloud_path'])
    # This project writes measured PLY through a single documented reader.
    from simulation.measured_visuals import load_measured_ply
    xyz, rgb, labels = load_measured_ply(path, include_labels=True)
    keep = np.linspace(0, len(xyz) - 1, min(len(xyz), 16000), dtype=int)
    return {'xyz': np.round(xyz[keep], 5).tolist(), 'rgb': rgb[keep].tolist(),
            'labels': labels[keep].tolist(), 'total': len(xyz), 'displayed': len(keep)}


def import_capture(payload):
    name = payload.get('name', '').strip()
    if not name or len(name) > 60 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('场景名称请使用 1–60 个字母、数字、下划线或短横线')
    allowed = {'rgb.png', 'depth_m.npy', 'report.json', 'valid_mask.npy', 'valid_count.npy'}
    required = {'rgb.png', 'depth_m.npy', 'report.json'}
    incoming = payload.get('files', {})
    if not isinstance(incoming, dict) or not required <= incoming.keys() or incoming.keys() - allowed:
        raise ValueError('需要 rgb.png、depth_m.npy、report.json；仅接收采集格式文件')
    blobs = {key: base64.b64decode(value, validate=True) for key, value in incoming.items()}
    report = json.loads(blobs['report.json'].decode('utf-8-sig'))
    if not isinstance(report, dict) or report.get('depth_unit') != 'm':
        raise ValueError('采集报告必须声明深度单位为米（depth_unit: m）')
    intrinsic = report.get('aligned_depth_intrinsic', {})
    if not all(isinstance(intrinsic.get(k), (float, int)) and np.isfinite(intrinsic[k]) for k in ('fx', 'fy', 'cx', 'cy')) or min(intrinsic['fx'], intrinsic['fy']) <= 0:
        raise ValueError('报告缺少有效的对齐深度相机内参')
    depth = np.load(io.BytesIO(blobs['depth_m.npy']), allow_pickle=False)
    if not isinstance(depth, np.ndarray):
        raise ValueError('深度必须是单个 NPY 数组')
    with Image.open(io.BytesIO(blobs['rgb.png'])) as im:
        if im.format != 'PNG' or depth.ndim != 2 or im.size != depth.shape[::-1] or depth.size > 16_000_000:
            raise ValueError('彩色图片与深度尺寸不一致或过大')
        im.verify()
    if depth.dtype.kind not in 'fu' or not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError('深度必须是有限的非负数，单位为米')
    for key in incoming.keys() - required:
        arr = np.load(io.BytesIO(blobs[key]), allow_pickle=False)
        if not isinstance(arr, np.ndarray) or arr.shape != depth.shape:
            raise ValueError('深度辅助文件的尺寸不一致')
    folder = PROJECT / 'runs/gemini_static' / name
    folder.mkdir(exist_ok=False)
    for key, data in blobs.items():
        (folder / key).write_bytes(data)
    return {'id': relative(folder), 'message': '已导入，原文件保持不变'}


class Jobs:
    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.RLock()
        self.records = {}
        self.process = None
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.glob('*/job.json'):
            try:
                job = read(path)
                if job['status'] == 'running':
                    job['status'] = 'interrupted'
                    job['message'] = '工作台已重启；未接管先前进程，请确认原进程已退出再启动任务。'
                self.records[job['id']] = job
            except (ValueError, OSError, KeyError):
                pass

    def list(self):
        with self.lock:
            return [dict(job) for job in reversed(list(self.records.values()))]

    def save(self, job):
        (self.folder / job['id'] / 'job.json').write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding='utf-8')

    def start(self, request):
        with self.lock:
            if any(j['status'] == 'running' for j in self.records.values()):
                raise ValueError('已有任务运行中，请先完成或停止当前任务')
            action = request.get('action')
            env, args, title, output = 'vision', [], '', None
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
            if action == 'segment':
                capture = inside(request.get('capture'))
                if not (capture / 'rgb.png').exists():
                    raise ValueError('请先选择采集场景')
                args, title = ['segment_objects.py', '--capture', str(capture)], '物品分割窗口'
            elif action == 'reconstruct':
                args, title = ['reconstruction_window.py'], '场景重建窗口'
            elif action in ('camera', 'capture'):
                env = 'camera'
                args = ['view_gemini2.py'] if action == 'camera' else ['capture_gemini_static.py', '--frames', '20']
                title = '相机预览' if action == 'camera' else '静态采集 20 帧'
            elif action == 'replay':
                if request.get('scene') != PREFERRED:
                    raise ValueError('当前已验证的回放仅对应 L2 双视角场景')
                env, title = 'sim', 'L2 已验证方案回放'
                output = f'runs/ve_recovery/studio_{stamp}'
                args = ['-m', 'simulation.sequential_recovery', '--config', REPLAY_CONFIG, '--output', output]
            elif action in ('prepare', 'automatic'):
                selected = request.get('scene')
                known = {s['id']: s for s in catalog()['scenes']}
                if selected not in known:
                    raise ValueError('请选择已重建的场景')
                names = {item['name'] for item in known[selected]['objects']}
                if request.get('target') not in names:
                    raise ValueError('目标不属于所选场景')
                count = request.get('count', 64)
                if type(count) is not int or count not in (64, 200):
                    raise ValueError('候选预算必须为 64 或 200')
                env, title = 'sim', '生成抓取候选' if action == 'prepare' else '自动清障与抓取'
                output = f'runs/automatic_clearing/studio_{stamp}'
                config = {'scene': selected, 'goal_targets': [request['target']], 'candidate_count': count,
                          'parking_grid_m': .15, 'parking_clearance_m': .05, 'max_parking_positions': 20,
                          'max_previews_per_round': 60, 'preview_timeout_seconds': 180, 'max_moves': 5}
                for key in ('observation_ranking', 'lookahead'):
                    enabled = request.get(key, False)
                    if type(enabled) is not bool:
                        raise ValueError('实验功能开关必须为布尔值')
                    config[key] = {'enabled': enabled}
                if config['observation_ranking']['enabled'] and not known[selected].get('observation_ranking_supported'):
                    raise ValueError('观测可信度排序需要带相机配准与采集来源的融合场景')
                config['lookahead']['candidate_limit'] = count
                config_path = self.folder / f'config_{stamp}.json'
                config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
                args = ['-m', 'simulation.automatic_clearing', '--config', str(config_path), '--output', output]
                if action == 'prepare':
                    args.append('--prepare-only')
            else:
                raise ValueError('不支持的任务')
            python = PROJECT / f'.venv-{env}/Scripts/python.exe'
            if not python.exists():
                raise ValueError(f'缺少 {env} 运行环境，请先完成项目环境安装')
            ident = uuid.uuid4().hex
            folder = self.folder / ident
            folder.mkdir()
            job = {'id': ident, 'action': action, 'title': title, 'status': 'running',
                   'started': datetime.now().isoformat(timespec='seconds'), 'output': output,
                   'message': '请在弹出的窗口中操作，关闭窗口后返回工作台。' if action in ('segment', 'reconstruct', 'camera') else '任务已启动；实际进度以运行日志为准。'}
            log = (folder / 'output.log').open('wb')
            try:
                self.process = subprocess.Popen([str(python), '-u', *args], cwd=PROJECT, stdout=log,
                                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            finally:
                log.close()
            self.records[ident] = job
            self.save(job)
            threading.Thread(target=self.finish, args=(job, self.process), daemon=True).start()
            return dict(job)

    def finish(self, job, process):
        code = process.wait()
        if code == 0 and job['action'] == 'replay' and job['status'] == 'running':
            with (self.folder / job['id'] / 'output.log').open('ab') as log:
                audit = subprocess.run([str(PROJECT / '.venv-sim/Scripts/python.exe'), '-m',
                                        'simulation.audit_recovery_sequence', job['output']],
                                       cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                job['audit_passed'] = audit.returncode == 0
        with self.lock:
            if job['status'] == 'running':
                job['status'] = 'completed' if code == 0 else 'failed'
                if job.get('audit_passed') is False:
                    job['status'] = 'needs_review'
                if job['output'] and (PROJECT / job['output'] / 'summary.json').exists():
                    try:
                        job['result_status'] = read(PROJECT / job['output'] / 'summary.json').get('status')
                        if job['result_status'] in ('needs_review', 'prepared_scene_invalid'):
                            job['status'] = 'needs_review'
                    except (ValueError, OSError):
                        pass
                job['message'] = '程序已结束。请查看生成结果；窗口退出本身不代表已保存分割或重建。' if job['action'] in ('segment', 'reconstruct', 'camera') else '任务已结束，请查看结果和日志。'
            job.update(exit_code=code, finished=datetime.now().isoformat(timespec='seconds'))
            self.save(job)

    def stop(self, ident):
        with self.lock:
            job = self.records.get(ident)
            if not job or job['status'] != 'running' or self.process is None:
                raise ValueError('该任务当前没有运行')
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(self.process.pid), '/T', '/F'], check=True,
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.process.terminate()
            job.update(status='cancelled', message='已停止。部分输出保留，不计为完成实验。')
            self.save(job)
            return dict(job)

    def log(self, ident):
        if ident not in self.records:
            raise ValueError('任务不存在')
        with (self.folder / ident / 'output.log').open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 24000))
            return stream.read().decode('utf-8', errors='replace')


JOBS = Jobs(PROJECT / '.cache/workbench')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        if args and ('/api/jobs' in str(args[0])):
            return
        super().log_message(format, *args)

    def send(self, data, code=200, kind='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def allowed_host(self):
        return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

    def do_GET(self):
        if not self.allowed_host():
            return self.send({'error': '只接受本机访问'}, 403)
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == '/api/catalog':
                return self.send(catalog())
            if url.path == '/api/cloud':
                return self.send(cloud(query.get('scene', [''])[0]))
            if url.path == '/api/jobs':
                return self.send({'jobs': JOBS.list()})
            if url.path == '/api/log':
                return self.send({'text': JOBS.log(query.get('id', [''])[0])})
            if url.path == '/favicon.ico':
                return self.send(b'', 204, 'image/x-icon')
            if url.path == '/asset':
                path = inside(query.get('path', [''])[0], ('runs', 'docs'))
                if path.suffix.lower() not in ('.png', '.jpg', '.gif', '.json', '.md', '.ply', '.npy', '.npz'):
                    raise ValueError('不支持的文件类型')
                kind = 'text/plain; charset=utf-8' if path.suffix == '.md' else mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            else:
                name = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}.get(url.path)
                if not name:
                    return self.send({'error': '页面不存在'}, 404)
                path = STATIC / name
                kind = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8'}[path.suffix]
            return self.send(path.read_bytes(), kind=kind)
        except ConnectionError:
            return
        except (ValueError, OSError, KeyError) as exc:
            return self.send({'error': str(exc)}, 400)

    def do_POST(self):
        if not self.allowed_host() or self.headers.get('X-Workbench-Token') != TOKEN:
            return self.send({'error': '请求验证失败，请刷新工作台'}, 403)
        origin = self.headers.get('Origin')
        if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'):
            return self.send({'error': '不接受外部网站发起的操作'}, 403)
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= MAX_BODY:
                raise ValueError('请求为空或超过 40 MB')
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError('请求必须为对象')
            if self.path == '/api/import':
                return self.send(import_capture(data), 201)
            if self.path == '/api/jobs':
                return self.send(JOBS.start(data), 201)
            if self.path == '/api/stop':
                return self.send(JOBS.stop(data.get('id')))
            return self.send({'error': '操作不存在'}, 404)
        except ConnectionError:
            return
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            return self.send({'error': str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Grasp Studio: http://127.0.0.1:{server.server_port}', flush=True)
    if args.open:
        webbrowser.open(f'http://127.0.0.1:{server.server_port}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in JOBS.list():
            if job['status'] == 'running':
                JOBS.stop(job['id'])
        server.server_close()


if __name__ == '__main__':
    main()
