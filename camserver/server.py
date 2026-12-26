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
from urllib.parse import parse_qs, urlparse

PORT = 8000
WIDTH, HEIGHT, FPS = 1280, 720, 20
CSI_WIDTH, CSI_HEIGHT = 1920, 1080  # IMX219 stream size; the webcam keeps WIDTH x HEIGHT
CSI_ROTATION = 180  # the IMX219 is mounted upside down; set 0 to undo
IDLE_STOP = 10      # seconds without viewers before a camera is stopped
STEREO_BIN = os.path.expanduser('~/stereo/stereovisionforadas')
KITTI_DIR = os.path.expanduser('~/stereo/out')
# offline results served as /<name>/ : the page index.html plus numbered frames
RESULT_DIRS = {'kitti': KITTI_DIR, 'yt': os.path.expanduser('~/stereo/yt/out')}
CALIB_FILE = os.path.expanduser('~/stereo/calib/stereo.yml')  # written by calib.py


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
    # Stereo ADAS: the webcam is the left eye and the IMX219 the right, as mounted.
    # Uses the chessboard calibration once /calib has produced one.
    'stereo': lambda: [STEREO_BIN, '--live', f'http://127.0.0.1:{PORT}/stream/usb',
                       f'http://127.0.0.1:{PORT}/stream/csi']
                      + (['--calib', CALIB_FILE] if os.path.exists(CALIB_FILE) else []),
}
LEFT, RIGHT = 'usb', 'csi'  # camera names of the left and right eye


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
.msg[hidden]{display:none}
.tools{display:flex;gap:8px;padding:9px 12px;border-top:1px solid #23272a}
button{font:inherit;font-size:13px;padding:7px 12px;border:1px solid #33393d;border-radius:6px;background:#1d2124;color:#e8eaeb;cursor:pointer}
button:hover{border-color:#5b666c}
section.wide{grid-column:1/-1}
section.wide .view{aspect-ratio:1242/750}
header a{color:#8ab4f8;margin-left:14px;font-size:14px}
@media(max-width:480px){main{grid-template-columns:1fr}}
</style>
<header><h1>Raspberry Pi 4 · 2 camera<a href="/kitti/">Kết quả KITTI</a><a href="/yt/">Video thử</a><a href="/calib">Hiệu chỉnh stereo</a></h1><span id="clock"></span></header>
<main>
 <section data-cam="csi"><div class="bar"><span class="name">Camera CSI · IMX219</span><span class="st">Đang kết nối…</span></div>
  <div class="view"><img alt="Camera CSI"><div class="msg">Đang mở camera…</div></div>
  <div class="tools"><button data-act="snap">Chụp ảnh</button><button data-act="full">Toàn màn hình</button></div></section>
 <section data-cam="usb"><div class="bar"><span class="name">Webcam USB</span><span class="st">Đang kết nối…</span></div>
  <div class="view"><img alt="Webcam USB"><div class="msg">Đang mở camera…</div></div>
  <div class="tools"><button data-act="snap">Chụp ảnh</button><button data-act="full">Toàn màn hình</button></div></section>
 <section class="wide" data-cam="stereo"><div class="bar"><span class="name">Stereo ADAS · mô phỏng (trái: webcam USB, phải: IMX219)</span><span class="st">Đang kết nối…</span></div>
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
      // some in-app browsers never fire onload for an MJPEG stream, so frames flowing is enough
      if(c.fps>0){k.st.innerHTML='<span class="live">● LIVE</span> '+c.fps.toFixed(0)+' fps';k.msg.hidden=true}
      else{k.st.textContent=c.error?('Lỗi: '+c.error):'Đang kết nối…'}}
  }catch(e){}
  setTimeout(poll,2000);
}
poll();
</script></html>'''.encode()


CALIB_PAGE = '''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Hiệu chỉnh stereo</title>
<style>
body{margin:0;background:#0e1012;color:#e8eaeb;font:15px system-ui,sans-serif}
header{padding:14px 18px;border-bottom:1px solid #23272a;display:flex;gap:16px;align-items:center}
h1{font-size:17px;margin:0}a{color:#8ab4f8}
main{padding:14px;display:grid;gap:14px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.views figure{margin:0;background:#000;border:1px solid #23272a;border-radius:6px;overflow:hidden}
.views img,#preview{width:100%;display:block}
figcaption{padding:6px 10px;font-size:13px;color:#8a9499}
.panel{background:#16191b;border:1px solid #23272a;border-radius:8px;padding:12px 14px}
label{margin-right:14px;font-size:14px}input{width:56px;font:inherit;background:#0e1012;color:#e8eaeb;border:1px solid #33393d;border-radius:4px;padding:3px 6px}
button{font:inherit;font-size:14px;padding:8px 14px;margin:6px 6px 0 0;border:1px solid #33393d;border-radius:6px;background:#1d2124;color:#e8eaeb;cursor:pointer}
button.primary{background:#2d7ff9;border-color:#2d7ff9}button:disabled{opacity:.5;cursor:wait}
#msg{margin-top:10px;min-height:20px}.ok{color:#5fd38d}.bad{color:#ff7b72}
ol{margin:6px 0 0;padding-left:20px;line-height:1.6;color:#c4cacd}
</style>
<header><h1>Hiệu chỉnh stereo bằng bàn cờ</h1><a href="/">← Camera</a><a href="/calib/board" target="_blank">Mở bàn cờ</a></header>
<main>
 <div class="panel"><b>Cách làm</b><ol>
  <li>Mở <a href="/calib/board" target="_blank">bàn cờ</a> toàn màn hình trên laptop hoặc điện thoại, rồi dùng thước đo cạnh <b>một ô vuông</b> (mm).</li>
  <li>Cầm bàn cờ sao cho <b>cả hai camera</b> thấy trọn bàn cờ, giữ yên rồi bấm <b>Chụp cặp ảnh</b>.</li>
  <li>Đổi vị trí và góc nghiêng (gần, xa, trái, phải, nghiêng) rồi chụp tiếp. Nên có 15-25 cặp.</li>
  <li>Bấm <b>Tính hiệu chỉnh</b>. Ở ảnh nắn thẳng, cùng một điểm phải nằm trên cùng một đường ngang xanh ở cả hai bên.</li>
 </ol></div>
 <div class="views">
  <figure><img src="/stream/usb" alt="Camera trái"><figcaption>Trái · webcam USB</figcaption></figure>
  <figure><img src="/stream/csi" alt="Camera phải"><figcaption>Phải · IMX219</figcaption></figure>
 </div>
 <div class="panel">
  <label>Góc trong (cột) <input id="cols" type="number" value="9" min="3"></label>
  <label>Góc trong (hàng) <input id="rows" type="number" value="6" min="3"></label>
  <label>Cạnh ô (mm) <input id="sq" type="number" value="25" step="0.1" min="1"></label><br>
  <button class="primary" id="cap">Chụp cặp ảnh</button>
  <button id="comp">Tính hiệu chỉnh</button>
  <button id="clr">Xóa hết ảnh đã chụp</button>
  <div id="msg"></div>
 </div>
 <div class="panel" id="prevbox" hidden><b>Ảnh đã nắn thẳng (trái | phải)</b><img id="preview" alt="Ảnh nắn thẳng"></div>
</main>
<script>
const $=id=>document.getElementById(id),msg=$('msg');
function say(t,cls){msg.className=cls||'';msg.textContent=t}
function q(){return `cols=${$('cols').value}&rows=${$('rows').value}&square=${$('sq').value}`}
async function call(path,btn){btn.disabled=true;try{const r=await fetch(path+'?'+q(),{method:'POST'});return await r.json()}
 catch(e){return {error:String(e)}}finally{btn.disabled=false}}
function showPreview(){$('prevbox').hidden=false;$('preview').src='/calib/preview.jpg?t='+Date.now()}
$('cap').onclick=async()=>{say('Đang chụp và tìm bàn cờ…');const r=await call('/calib/capture',$('cap'));
 if(r.error)return say('Lỗi: '+r.error,'bad');
 if(r.saved)say(`Đã lưu cặp thứ ${r.count}.`,'ok');
 else if(r.duplicate)say(`Chưa lưu: bàn cờ gần như ở đúng chỗ của một ảnh đã chụp. Hãy di chuyển/nghiêng nó rồi chụp lại. Đã có ${r.count} cặp.`,'bad');
 else say(`Chưa lưu: ${r.left_found?'trái thấy':'trái KHÔNG thấy'} bàn cờ, ${r.right_found?'phải thấy':'phải KHÔNG thấy'}. Đã có ${r.count} cặp.`,'bad')};
$('comp').onclick=async()=>{say('Đang tính, có thể mất vài chục giây…');const r=await call('/calib/compute',$('comp'));
 if(!r.ok)return say('Lỗi: '+(r.error||'không rõ'),'bad');
 say(`Xong: ${r.pairs} cặp, sai số ${r.rms_stereo} px (tốt nếu dưới 1), khoảng cách 2 camera ${r.baseline_cm} cm, tiêu cự ${r.focal_px} px.`
   +(r.swapped?' CẢNH BÁO: trái và phải có vẻ bị đảo.':''),r.rms_stereo<1&&!r.swapped?'ok':'bad');showPreview()};
$('clr').onclick=async()=>{if(!confirm('Xóa hết các cặp ảnh đã chụp?'))return;const r=await call('/calib/clear',$('clr'));say(`Đã xóa. Còn ${r.count} cặp.`)};
fetch('/calib/status').then(r=>r.json()).then(s=>{say(`Đã có ${s.count} cặp ảnh.`+(s.calibration?` Đang dùng hiệu chỉnh: ${s.calibration.pairs} cặp, sai số ${s.calibration.rms_stereo} px, B=${s.calibration.baseline_cm} cm.`:' Chưa có hiệu chỉnh.'));
 if(s.calibration)showPreview()});
</script></html>'''.encode()

BOARD_PAGE = '''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Bàn cờ 10x7</title>
<style>html,body{margin:0;height:100%;background:#fff}body{display:flex;align-items:center;justify-content:center;cursor:pointer}
#b{display:grid;grid-template-columns:repeat(10,1fr);width:min(88vw,125.7vh);aspect-ratio:10/7}
p{position:fixed;bottom:6px;left:0;right:0;text-align:center;font:13px system-ui;color:#999;margin:0}</style>
<div id="b"></div><p>Bàn cờ 10x7 ô (9x6 góc trong). Bấm để vào toàn màn hình. Đo cạnh một ô bằng thước, tính bằng mm.</p>
<script>const b=document.getElementById('b');for(let r=0;r<7;r++)for(let c=0;c<10;c++){const d=document.createElement('div');
 if((r+c)%2==0)d.style.background='#000';else d.style.background='#fff';b.appendChild(d)}
document.body.onclick=()=>document.documentElement.requestFullscreen?.();</script></html>'''.encode()


def grab_pair():
    """Newest frame from each eye, taken one right after the other."""
    cams = (CAMERAS[LEFT], CAMERAS[RIGHT])
    for cam in cams:
        cam.acquire()
    try:
        frames = [cam.next_frame(cam.seq, timeout=10)[1] for cam in cams]
    finally:
        for cam in cams:
            cam.release()
    if not all(frames):
        raise RuntimeError('a camera did not send a frame')
    return frames


def restart_stereo():
    """Stops the stereo program so viewers reconnect to one that reads the new calibration."""
    cam = CAMERAS['stereo']
    with cam.lock:
        if cam.running():
            cam.proc.terminate()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, data, code=200):
        self.send(code, 'application/json', json.dumps(data, ensure_ascii=False).encode())

    def do_POST(self):
        url = urlparse(self.path)
        args = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            import calib
            cols, rows = int(args.get('cols', 9)), int(args.get('rows', 6))
            if url.path == '/calib/capture':
                return self.send_json(calib.capture(*grab_pair(), cols, rows))
            if url.path == '/calib/compute':
                result = calib.compute(cols, rows, float(args.get('square', 25)) / 1000)
                if result.get('ok'):
                    restart_stereo()
                return self.send_json(result)
            if url.path == '/calib/clear':
                return self.send_json(calib.clear())
        except Exception as e:  # report to the page instead of dropping the connection
            return self.send_json({'ok': False, 'error': f'{type(e).__name__}: {e}'}, 500)
        self.send(404, 'text/plain', b'not found')

    def calib_get(self, path):
        import calib
        if path == '/calib/status':
            return self.send_json({'count': calib.pair_count(), 'calibration': calib.summary()})
        if path == '/calib/preview.jpg':
            try:
                return self.send(200, 'image/jpeg', calib.rectified_preview(*grab_pair()))
            except Exception as e:
                return self.send(503, 'text/plain; charset=utf-8', str(e).encode())
        self.send(404, 'text/plain', b'not found')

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
        if path == '/calib':
            return self.send(200, 'text/html; charset=utf-8', CALIB_PAGE)
        if path == '/calib/board':
            return self.send(200, 'text/html; charset=utf-8', BOARD_PAGE)
        if path.startswith('/calib/'):
            return self.calib_get(path)
        m = re.fullmatch(r'/(\w+)(/(\d{10}\.jpg)?)?', path)
        if m and m.group(1) in RESULT_DIRS:
            if m.group(2) is None:
                self.send_response(301); self.send_header('Location', path + '/'); self.end_headers(); return
            name = m.group(3) or 'index.html'
            try:
                with open(os.path.join(RESULT_DIRS[m.group(1)], name), 'rb') as f:
                    body = f.read()
            except OSError:
                return self.send(404, 'text/plain', b'not found')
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
