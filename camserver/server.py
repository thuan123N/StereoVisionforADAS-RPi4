"""Live view of the Pi's two cameras over HTTP (MJPEG streams).

Each camera runs only while someone is watching, and stops 10 s after the last viewer leaves.
Start:  nohup python3 ~/camserver/server.py > ~/camserver/server.log 2>&1 &
"""
import glob
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8000
WIDTH, HEIGHT, FPS = 1280, 720, 20
CSI_WIDTH, CSI_HEIGHT = 1920, 1080  # IMX219 stream size; the webcam keeps WIDTH x HEIGHT
CSI_ROTATION = 180  # the IMX219 is mounted upside down; set 0 to undo
IDLE_STOP = 10      # seconds without viewers before a camera is stopped
STEREO_BIN = os.path.expanduser('~/stereo/stereovisionforadas')
KITTI_DIR = os.path.expanduser('~/stereo/out')


def usb_device():
    found = sorted(glob.glob('/dev/v4l/by-id/*-video-index0'))
    return found[0] if found else '/dev/video1'


COMMANDS = {
    'csi': lambda: ['rpicam-vid', '-n', '-t', '0', '--codec', 'mjpeg', '-q', '80',
                    '--width', str(CSI_WIDTH), '--height', str(CSI_HEIGHT), '--framerate', str(FPS),
                    '--rotation', str(CSI_ROTATION), '-o', '-'],
    # The webcam already sends MJPEG: copy it, adding the Huffman tables browsers need.
    'usb': lambda: ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'v4l2',
                    '-input_format', 'mjpeg', '-video_size', f'{WIDTH}x{HEIGHT}',
                    '-framerate', str(FPS), '-i', usb_device(),
                    '-c:v', 'copy', '-bsf:v', 'mjpeg2jpeg', '-f', 'mjpeg', '-'],
    # Stereo ADAS simulation: IMX219 as the left eye, webcam as the right (not a calibrated pair).
    'stereo': lambda: [STEREO_BIN, '--live', f'http://127.0.0.1:{PORT}/stream/csi',
                       f'http://127.0.0.1:{PORT}/stream/usb'],
}


class Camera:
    def __init__(self, name):
        self.name = name
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.proc = None
        self.frame = None
        self.seq = 0
        self.clients = 0
        self.last_used = 0.0
        self.fps = 0.0
        self.error = ''

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def acquire(self):
        with self.lock:
            self.clients += 1
            self.last_used = time.time()
            if not self.running():
                self.error = ''
                self.proc = subprocess.Popen(COMMANDS[self.name](), stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE, bufsize=0)
                threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
                threading.Thread(target=self._log, args=(self.proc,), daemon=True).start()

    def release(self):
        with self.lock:
            self.clients -= 1
            self.last_used = time.time()

    def stop_if_idle(self):
        with self.lock:
            if self.clients == 0 and self.running() and time.time() - self.last_used > IDLE_STOP:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                self.fps = 0.0

    def _read(self, proc):
        buf, count, t0 = b'', 0, time.time()
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                start = buf.find(b'\xff\xd8')
                if start < 0:
                    buf = buf[-1:]
                    break
                end = buf.find(b'\xff\xd9', start + 2)
                if end < 0:
                    buf = buf[start:]
                    break
                with self.cond:
                    self.frame = buf[start:end + 2]
                    self.seq += 1
                    self.cond.notify_all()
                buf = buf[end + 2:]
                count += 1
                if time.time() - t0 >= 2:
                    self.fps, count, t0 = count / (time.time() - t0), 0, time.time()
        self.fps = 0.0
        with self.cond:
            self.cond.notify_all()

    def _log(self, proc):
        for line in proc.stderr:
            text = line.decode(errors='replace').strip()
            if text and any(w in text.lower() for w in ('error', 'fail', 'no such', 'busy', 'not found')):
                self.error = text[-200:]

    def next_frame(self, after, timeout=8):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != after or not self.running(), timeout=timeout)
            return self.seq, (self.frame if self.seq != after else None)


CAMERAS = {name: Camera(name) for name in COMMANDS}


def reaper():
    while True:
        time.sleep(2)
        for cam in CAMERAS.values():
            cam.stop_if_idle()


PAGE = '''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pi 4 · 2 camera</title>
<style>
body{margin:0;background:#0e1012;color:#e8eaeb;font:15px system-ui,sans-serif}
header{padding:14px 18px;border-bottom:1px solid #23272a;display:flex;justify-content:space-between;align-items:center}
h1{font-size:17px;margin:0}#clock{color:#8a9499;font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;padding:14px}
section{background:#16191b;border:1px solid #23272a;border-radius:8px;overflow:hidden}
.bar{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:9px 12px}
.name{font-weight:600}.st{font-size:13px;color:#8a9499}.live{color:#ff4d4f}
.view{position:relative;background:#000;aspect-ratio:16/9}
.view img{width:100%;height:100%;object-fit:contain;display:block}
.msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#8a9499}
.tools{display:flex;gap:8px;padding:9px 12px;border-top:1px solid #23272a}
button{font:inherit;font-size:13px;padding:7px 12px;border:1px solid #33393d;border-radius:6px;background:#1d2124;color:#e8eaeb;cursor:pointer}
button:hover{border-color:#5b666c}
section.wide{grid-column:1/-1}
section.wide .view{aspect-ratio:1242/750}
header a{color:#8ab4f8;margin-left:14px;font-size:14px}
@media(max-width:480px){main{grid-template-columns:1fr}}
</style>
<header><h1>Raspberry Pi 4 · 2 camera<a href="/kitti/">Kết quả KITTI</a></h1><span id="clock"></span></header>
<main>
 <section data-cam="csi"><div class="bar"><span class="name">Camera CSI · IMX219</span><span class="st">Đang kết nối…</span></div>
  <div class="view"><img alt="Camera CSI"><div class="msg">Đang mở camera…</div></div>
  <div class="tools"><button data-act="snap">Chụp ảnh</button><button data-act="full">Toàn màn hình</button></div></section>
 <section data-cam="usb"><div class="bar"><span class="name">Webcam USB</span><span class="st">Đang kết nối…</span></div>
  <div class="view"><img alt="Webcam USB"><div class="msg">Đang mở camera…</div></div>
  <div class="tools"><button data-act="snap">Chụp ảnh</button><button data-act="full">Toàn màn hình</button></div></section>
 <section class="wide" data-cam="stereo"><div class="bar"><span class="name">Stereo ADAS · mô phỏng (trái: IMX219, phải: webcam USB)</span><span class="st">Đang kết nối…</span></div>
  <div class="view"><img alt="Stereo ADAS"><div class="msg">Đang khởi động thuật toán…</div></div>
  <div class="tools"><button data-act="snap">Chụp ảnh</button><button data-act="full">Toàn màn hình</button></div></section>
</main>
<script>
const clock=document.getElementById('clock');
setInterval(()=>clock.textContent=new Date().toLocaleString('vi-VN'),1000);
const cards={};
document.querySelectorAll('section[data-cam]').forEach(sec=>{
  const cam=sec.dataset.cam,img=sec.querySelector('img'),msg=sec.querySelector('.msg'),st=sec.querySelector('.st');
  cards[cam]={img,msg,st,ok:false};
  const connect=()=>{img.src='/stream/'+cam+'?t='+Date.now()};
  img.onload=()=>{cards[cam].ok=true;msg.hidden=true};
  img.onerror=()=>{cards[cam].ok=false;msg.hidden=false;msg.textContent='Mất kết nối, đang thử lại…';setTimeout(connect,2000)};
  sec.querySelector('[data-act=snap]').onclick=()=>{const a=document.createElement('a');
    a.href='/snap/'+cam+'.jpg?t='+Date.now();a.download=cam+'-'+new Date().toISOString().replace(/[:.]/g,'-')+'.jpg';a.click()};
  sec.querySelector('[data-act=full]').onclick=()=>sec.querySelector('.view').requestFullscreen?.();
  connect();
});
async function poll(){
  try{const s=await (await fetch('/status',{cache:'no-store'})).json();
    for(const [cam,c] of Object.entries(s)){const k=cards[cam];if(!k)continue;
      if(c.fps>0){k.st.innerHTML='<span class="live">● LIVE</span> '+c.fps.toFixed(0)+' fps'}
      else{k.st.textContent=c.error?('Lỗi: '+c.error):'Đang kết nối…'}}
  }catch(e){}
  setTimeout(poll,2000);
}
poll();
</script></html>'''.encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, ctype, body):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/':
            return self.send(200, 'text/html; charset=utf-8', PAGE)
        if path == '/status':
            data = {n: {'running': c.running(), 'clients': c.clients, 'fps': round(c.fps, 1),
                        'error': c.error} for n, c in CAMERAS.items()}
            return self.send(200, 'application/json', json.dumps(data).encode())
        if path in ('/kitti', '/kitti/') or re.fullmatch(r'/kitti/\d{10}\.jpg', path):
            name = 'index.html' if path.rstrip('/') == '/kitti' else path.rsplit('/', 1)[1]
            try:
                with open(os.path.join(KITTI_DIR, name), 'rb') as f:
                    body = f.read()
            except OSError:
                return self.send(404, 'text/plain', b'not found')
            if path == '/kitti':
                self.send_response(301); self.send_header('Location', '/kitti/'); self.end_headers(); return
            return self.send(200, 'text/html; charset=utf-8' if name.endswith('.html') else 'image/jpeg', body)
        parts = path.strip('/').split('/')
        if len(parts) == 2 and parts[0] == 'stream' and parts[1] in CAMERAS:
            return self.stream(CAMERAS[parts[1]])
        if len(parts) == 2 and parts[0] == 'snap' and parts[1].removesuffix('.jpg') in CAMERAS:
            return self.snap(CAMERAS[parts[1].removesuffix('.jpg')])
        self.send(404, 'text/plain', b'not found')

    def snap(self, cam):
        cam.acquire()
        try:
            _, frame = cam.next_frame(cam.seq, timeout=10)
        finally:
            cam.release()
        if frame:
            return self.send(200, 'image/jpeg', frame)
        self.send(503, 'text/plain; charset=utf-8', (cam.error or 'camera not ready').encode())

    def stream(self, cam):
        cam.acquire()
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            seq = cam.seq
            while True:
                seq, frame = cam.next_frame(seq, timeout=10)
                if frame is None:
                    break  # camera stopped or stalled; the page reconnects
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                 + str(len(frame)).encode() + b'\r\n\r\n' + frame + b'\r\n')
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            cam.release()


if __name__ == '__main__':
    threading.Thread(target=reaper, daemon=True).start()
    ThreadingHTTPServer(('0.0.0.0', PORT), Handler).serve_forever()
