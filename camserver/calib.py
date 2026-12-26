"""Stereo calibration with a chessboard, for the two cameras of the camera server.

Both images are brought to SIZE first, so cameras with different resolutions can be paired.
Pairs are saved under ~/stereo/calib/pairs; the result goes to ~/stereo/calib/stereo.yml,
which the C++ program reads with --calib.
"""
import glob
import os
import threading

import cv2
import numpy as np

SIZE = (1280, 720)  # width, height every frame is resized to before calibration
CALIB_DIR = os.path.expanduser('~/stereo/calib')
PAIRS_DIR = os.path.join(CALIB_DIR, 'pairs')
RESULT = os.path.join(CALIB_DIR, 'stereo.yml')
MIN_PAIRS = 10

_lock = threading.Lock()
_DETECT_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


def _decode(jpg):
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('could not decode a camera frame')
    if (img.shape[1], img.shape[0]) != SIZE:
        img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    return img


def _detect(img, pattern):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=_DETECT_FLAGS)
    return corners if found else None


def pair_count():
    return len(glob.glob(os.path.join(PAIRS_DIR, '*.npz')))


def capture(left_jpg, right_jpg, cols, rows):
    """Saves the pair if the board is found in both images. Returns a JSON-able dict."""
    pattern = (cols, rows)
    left, right = _decode(left_jpg), _decode(right_jpg)
    cl, cr = _detect(left, pattern), _detect(right, pattern)
    result = {'left_found': cl is not None, 'right_found': cr is not None, 'saved': False}
    if cl is not None and cr is not None:
        with _lock:
            os.makedirs(PAIRS_DIR, exist_ok=True)
            if _is_duplicate(cl, cols, rows):
                result['duplicate'] = True
                result['count'] = pair_count()
                return result
            n = max([int(os.path.basename(p)[:3]) for p in glob.glob(os.path.join(PAIRS_DIR, '*.npz'))] + [0]) + 1
            base = os.path.join(PAIRS_DIR, f'{n:03d}')
            cv2.imwrite(base + '_L.jpg', left, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(base + '_R.jpg', right, [cv2.IMWRITE_JPEG_QUALITY, 95])
            np.savez(base + '.npz', left=cl, right=cr, cols=cols, rows=rows)
        result['saved'] = True
    result['count'] = pair_count()
    return result


DUP_PX = 20  # mean corner shift below this counts as the same pose


def _is_duplicate(corners, cols, rows):
    """True if a saved pair already has the board in about the same place (left image)."""
    c = corners.reshape(-1, 2)
    for path in glob.glob(os.path.join(PAIRS_DIR, '*.npz')):
        d = np.load(path)
        if int(d['cols']) == cols and int(d['rows']) == rows:
            if np.abs(d['left'].reshape(-1, 2) - c).mean() < DUP_PX:
                return True
    return False


def clear():
    with _lock:
        for path in glob.glob(os.path.join(PAIRS_DIR, '*')):
            os.remove(path)
    return {'count': 0}


def compute(cols, rows, square_m):
    """Calibrates each camera, then the pair, and saves the rectification to RESULT."""
    with _lock:
        files = sorted(glob.glob(os.path.join(PAIRS_DIR, '*.npz')))
        loaded = [(f, np.load(f)) for f in files]
        loaded = [(f, d) for f, d in loaded if int(d['cols']) == cols and int(d['rows']) == rows]
        files_used = [f for f, _ in loaded]
        data = [d for _, d in loaded]
        if len(data) < MIN_PAIRS:
            return {'ok': False, 'error': f'cần ít nhất {MIN_PAIRS} cặp ảnh với bàn cờ {cols}x{rows}, mới có {len(data)}'}

        grid = np.zeros((cols * rows, 3), np.float32)
        grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
        obj = [grid] * len(data)
        pts_l = [d['left'].astype(np.float32) for d in data]
        pts_r = [d['right'].astype(np.float32) for d in data]

        rms_l, k1, d1, rv_l, tv_l = cv2.calibrateCamera(obj, pts_l, SIZE, None, None)
        rms_r, k2, d2, rv_r, tv_r = cv2.calibrateCamera(obj, pts_r, SIZE, None, None)

        # The two cameras are not triggered together, so a pair taken while the board
        # (or the rig) was moving disagrees with the others about where one camera sits
        # relative to the other. Keep the pairs that agree with the median.
        rel = []
        for a, b, c, d in zip(rv_l, tv_l, rv_r, tv_r):
            ra, rb = cv2.Rodrigues(a)[0], cv2.Rodrigues(c)[0]
            rel.append((d - rb @ ra.T @ b).ravel())
        rel = np.array(rel)
        dev = np.linalg.norm(rel - np.median(rel, axis=0), axis=1)
        limit = 0.15 * np.linalg.norm(np.median(rel, axis=0))
        keep = [i for i in range(len(data)) if dev[i] <= limit]
        if len(keep) < MIN_PAIRS:
            keep = sorted(np.argsort(dev)[:MIN_PAIRS].tolist())
        dropped = [os.path.basename(files_used[i])[:3] for i in range(len(data)) if i not in keep]
        obj_k = [obj[i] for i in keep]
        pts_lk = [pts_l[i] for i in keep]
        pts_rk = [pts_r[i] for i in keep]

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        rms, k1, d1, k2, d2, r, t_full, _, _ = cv2.stereoCalibrate(
            obj_k, pts_lk, pts_rk, k1, d1, k2, d2, SIZE, criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
        # One camera may sit a few cm in front of the other. Rectifying with that forward
        # offset turns the image planes far away from the cameras and blows the images up,
        # so rectify as if both lenses were in one plane. Good enough for a simulation.
        t = t_full.copy()
        t[2, 0] = 0.0
        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(k1, d1, k2, d2, SIZE, r, t, alpha=0)

        fs = cv2.FileStorage(RESULT, cv2.FILE_STORAGE_WRITE)
        fs.write('width', SIZE[0])
        fs.write('height', SIZE[1])
        for name, value in (('K1', k1), ('D1', d1), ('K2', k2), ('D2', d2), ('R', r), ('T', t), ('T_full', t_full),
                            ('R1', r1), ('R2', r2), ('P1', p1), ('P2', p2), ('Q', q)):
            fs.write(name, value)
        fs.write('rms_stereo', float(rms))
        fs.write('pairs', len(keep))
        fs.release()

        baseline = float(np.linalg.norm(t))
        return {
            'ok': True,
            'pairs': len(keep),
            'dropped': dropped,
            'forward_offset_cm': round(float(t_full[2, 0]) * 100, 1),
            'rms_left': round(float(rms_l), 3),
            'rms_right': round(float(rms_r), 3),
            'rms_stereo': round(float(rms), 3),
            'baseline_cm': round(baseline * 100, 1),
            'focal_px': round(float(p1[0, 0]), 1),
            # with the left camera on the left, the right camera sits at negative x in its frame
            'swapped': bool(t[0, 0] > 0),
        }


def summary():
    if not os.path.exists(RESULT):
        return None
    fs = cv2.FileStorage(RESULT, cv2.FILE_STORAGE_READ)
    t, p1 = fs.getNode('T').mat(), fs.getNode('P1').mat()
    out = {'baseline_cm': round(float(np.linalg.norm(t)) * 100, 1), 'focal_px': round(float(p1[0, 0]), 1),
           'rms_stereo': round(fs.getNode('rms_stereo').real(), 3), 'pairs': int(fs.getNode('pairs').real())}
    fs.release()
    return out


def rectified_preview(left_jpg, right_jpg):
    """Side-by-side rectified pair with horizontal guide lines, as JPEG bytes."""
    fs = cv2.FileStorage(RESULT, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError('chưa có file hiệu chỉnh')
    m = {k: fs.getNode(k).mat() for k in ('K1', 'D1', 'K2', 'D2', 'R1', 'R2', 'P1', 'P2')}
    fs.release()
    maps = [cv2.initUndistortRectifyMap(m['K' + i], m['D' + i], m['R' + i], m['P' + i], SIZE, cv2.CV_16SC2)
            for i in ('1', '2')]
    imgs = [cv2.remap(_decode(jpg), mx, my, cv2.INTER_LINEAR) for jpg, (mx, my) in zip((left_jpg, right_jpg), maps)]
    both = cv2.hconcat(imgs)
    for y in range(20, SIZE[1], 40):
        cv2.line(both, (0, y), (both.shape[1], y), (0, 255, 0), 1)
    both = cv2.resize(both, (both.shape[1] // 2, both.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', both, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
