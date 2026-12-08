import datetime as dt
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import urlsplit


OBSERVE_JS = r"""() => {
    const all = [];
    function visit(root) {
        for (const el of root.querySelectorAll('*')) {
            all.push(el);
            if (el.shadowRoot) visit(el.shadowRoot);
        }
    }
    visit(document);
    const visible = el => !!(el.getBoundingClientRect().width && el.getBoundingClientRect().height);
    const label = el => [el.innerText, el.getAttribute('aria-label'), el.getAttribute('title'),
        el.getAttribute('data-tooltip')].filter(Boolean).join(' ').trim();
    const host = document.querySelector('colab-connect-button');
    const connect = host?.shadowRoot?.querySelector('colab-toolbar-button#connect');
    const dialogs = all.filter(el =>
        (visible(el) && el.getAttribute('role') === 'dialog') ||
        (['md-dialog', 'mwc-dialog'].includes(el.tagName.toLowerCase()) && el.open));
    return {
        connect: connect ? label(connect) : '',
        disabled: connect ? (connect.disabled || connect.getAttribute('aria-disabled') === 'true') : true,
        dialogs: dialogs.map(el => label(el).slice(0, 4000)),
        state: host?.connectState || '',
        actual: host?.runtime?.getAcceleratorModel?.() ?? null,
        selected: host?.notebook?.getNotebookModel?.()?.getAcceleratorModel?.() ?? null,
    };
}"""

BUSY = re.compile(r'no backends available|no backend with GPU available|'
                  r'GPU.*(?:繁忙|不可用)|没有可用.*(?:GPU|后端)|资源不足', re.I)
QUOTA = re.compile(r'usage limit|compute units|quota|使用量限制|使用限制|计算单元|配额', re.I)


def colab_url(url):
    try:
        parsed = urlsplit(url)
        return parsed.scheme == 'https' and parsed.netloc == 'colab.research.google.com'
    except ValueError:
        return False


def notebook_url(url):
    return colab_url(url) and urlsplit(url).path.startswith(('/drive/', '/github/', '/notebooks/', '/gist/'))


def choose_notebook(entries, target=None):
    candidates = [entry for entry in entries if entry['notebook']]
    if target is not None:
        return next((entry for entry in candidates if entry['page'] is target), None)
    if len(candidates) == 1:
        return candidates[0]
    visible = [entry for entry in candidates if entry['visible']]
    return visible[0] if len(visible) == 1 else None


def classify(observation):
    dialogs = observation.get('dialogs', [])
    if any(QUOTA.search(text) for text in dialogs):
        return 'quota'
    if any(BUSY.search(text) for text in dialogs):
        return 'busy'
    if dialogs:
        return 'dialog'
    state = observation.get('state', '')
    if state == 'connected':
        return 'connected'
    if state in ('connecting', 'restarting'):
        return 'connecting'
    if state == 'disconnected' and not observation.get('disabled', True):
        return 'disconnected'
    return 'unknown'


class RetryPolicy:
    def __init__(self, interval=180, max_attempts=40):
        self.interval = interval
        self.max_attempts = max_attempts
        self.attempts = 0
        self.last_attempt = None
        self.finished = False

    def remaining(self, now):
        if self.last_attempt is None:
            return 0
        return max(0, math.ceil(self.interval - (now - self.last_attempt)))

    def due(self, now):
        return not self.finished and self.attempts < self.max_attempts and self.remaining(now) == 0

    def record(self, now):
        self.attempts += 1
        self.last_attempt = now


def browser_profile():
    return Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'GpuMonitorColab' / 'LoginProfile'


def launch_login_browser():
    candidates = [Path(os.environ.get(key, '')) / 'Microsoft/Edge/Application/msedge.exe'
                  for key in ('PROGRAMFILES(X86)', 'PROGRAMFILES', 'LOCALAPPDATA')]
    edge = next((path for path in candidates if path.is_file()), None)
    if edge is None:
        raise FileNotFoundError('Microsoft Edge is not installed')
    profile = browser_profile()
    profile.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([str(edge), '--user-data-dir=' + str(profile),
                             '--no-first-run', '--new-window', 'https://colab.research.google.com/'])


class ColabWatcher:
    def __init__(self, interval=180, max_attempts=40):
        self.policy = RetryPolicy(interval, max_attempts)
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.armed = threading.Event()
        self.lock = threading.Lock()
        self.state = dict(status='正在打开 Edge', attempts=0, detail='请在独立 Edge 窗口登录 Colab。')
        self.thread = threading.Thread(target=self.run, name='colab-watch', daemon=True)

    def update(self, status, detail='', **extra):
        with self.lock:
            self.state = dict(status=status, detail=detail, attempts=self.policy.attempts,
                              checked_at=dt.datetime.now().astimezone().isoformat(timespec='seconds'), **extra)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=12)

    def run(self):
        try:
            from playwright.sync_api import Error as playwright_error, sync_playwright
            profile = browser_profile()
            profile.mkdir(parents=True, exist_ok=True)
            with sync_playwright() as playwright:
                context = playwright.chromium.launch_persistent_context(
                    str(profile), channel='msedge', headless=False,
                    no_viewport=True, args=['--start-maximized'])
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    page.goto('https://colab.research.google.com/', wait_until='domcontentloaded', timeout=60000)
                    self.update('等待设置 A100', '登录并打开一个笔记本，选择 A100 后，回终端输入 A100。')
                    self.ready.set()
                    while not self.stop_event.is_set() and not self.armed.wait(0.5):
                        pass
                    target = None
                    identity = None
                    connecting_since = None
                    while not self.stop_event.is_set():
                        entries = []
                        for candidate in context.pages:
                            if not colab_url(candidate.url):
                                continue
                            try:
                                info = candidate.evaluate("""() => ({
                                    notebook: !!document.querySelector('colab-connect-button'),
                                    visible: document.visibilityState === 'visible'
                                })""")
                            except playwright_error:
                                if candidate.is_closed():
                                    continue
                                self.update('等待页面加载', '页面正在跳转，稍后重新识别。')
                                continue
                            entries.append(dict(page=candidate, **info))
                        selected = choose_notebook(entries, target)
                        if selected is None:
                            count = sum(entry['notebook'] for entry in entries)
                            self.update('等待笔记本' if count == 0 else '等待选择笔记本',
                                        f'已识别 {count} 个笔记本、{len(entries)} 个 Colab 标签；'
                                        '请切到需要观察的笔记本标签。')
                            self.stop_event.wait(2)
                            continue
                        page = selected['page']
                        current_identity = urlsplit(page.url).path
                        if identity is not None and identity != current_identity:
                            self.update('已暂停', '笔记本发生变化，请退出监控后重新选择 A100。')
                            break
                        target, identity = page, current_identity
                        observation = page.evaluate(OBSERVE_JS)
                        state = classify(observation)
                        now = time.monotonic()
                        if state == 'connected':
                            first_connection = not self.policy.finished
                            self.policy.finished = True
                            gpu = str(observation.get('actual') or '').upper()
                            if gpu == 'A100':
                                self.update('A100 已连接', '已停止重试，请立即回 Colab 使用。', gpu=gpu)
                            elif gpu:
                                self.update('已连接其他型号', f'实际分配 {gpu}；已停止重试，请检查 Colab。', gpu=gpu)
                            else:
                                self.update('已连接，型号待核实', '已停止重试；实际型号读取失败，请在 Colab 运行 nvidia-smi。')
                            if first_connection and os.name == 'nt':
                                import winsound
                                winsound.PlaySound('SystemExclamation', winsound.SND_ALIAS | winsound.SND_ASYNC)
                            self.stop_event.wait(2)
                            continue
                        if self.policy.finished:
                            self.update('连接已变化，未重新申请', '之前的连接已中断或需要处理；请回 Colab 检查。')
                            break
                        if state in ('quota', 'dialog'):
                            self.update('已暂停', 'Colab 显示配额/计算单元提示，请手动处理后重开监控。'
                                        if state == 'quota' else '存在未识别弹窗，请手动处理后重开监控。')
                            break
                        if state == 'busy':
                            connecting_since = None
                            if self.policy.attempts >= self.policy.max_attempts:
                                self.update('重试次数已用完', f'最多尝试 {self.policy.max_attempts} 次；需要继续时重开监控。')
                                break
                            if self.policy.last_attempt is None:
                                self.policy.last_attempt = now
                            self.update('A100 暂时无法分配', '等待下次重试。', retry_in=self.policy.remaining(now))
                            if self.policy.due(now):
                                dialog = page.get_by_role('dialog').filter(has_text=BUSY)
                                buttons = dialog.get_by_role('button', name=re.compile(r'^(?:OK|Cancel|Close|确定|好|取消|关闭)$', re.I))
                                if buttons.count() != 1:
                                    self.update('已暂停', '无法安全关闭繁忙提示，请手动关闭后重开监控。')
                                    break
                                buttons.click(timeout=3000)
                        elif state == 'disconnected':
                            connecting_since = None
                            if self.policy.attempts >= self.policy.max_attempts:
                                self.update('重试次数已用完', f'最多尝试 {self.policy.max_attempts} 次；需要继续时重开监控。')
                                break
                            if str(observation.get('selected') or '').upper() != 'A100':
                                self.update('等待选择 A100', '请在 Colab 更改运行时类型，选中 A100 并保存。')
                                self.stop_event.wait(2)
                                continue
                            self.update('等待重试', f'每 {self.policy.interval:g} 秒尝试连接；Ctrl+C 退出。', retry_in=self.policy.remaining(now))
                            if self.policy.due(now):
                                button = page.locator('colab-connect-button colab-toolbar-button#connect')
                                if button.count() != 1:
                                    self.update('已暂停', '连接按钮发生变化，无法继续自动操作。')
                                    break
                                self.policy.record(now)
                                button.click(timeout=3000)
                                connecting_since = now
                                self.update('正在申请运行时', '等待 Colab 返回结果。')
                        else:
                            if connecting_since is not None and now - connecting_since > 120:
                                self.update('已暂停', '连接等待超过 2 分钟，请检查页面或登录状态。')
                                break
                            self.update('等待页面状态', '登录、选择运行时或连接中；不会在未知状态下点击。')
                        self.stop_event.wait(2)
                    if not self.stop_event.is_set():
                        while not self.stop_event.wait(1):
                            pass
                finally:
                    context.close()
        except Exception:
            self.update('浏览器观察已停止', '请检查 Edge、网络和 playwright；关闭独立 Edge 后重开监控。')
        finally:
            self.ready.set()
