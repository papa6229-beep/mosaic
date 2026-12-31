"""
모자이크 덧대기 생성기 (로컬 웹 화면)
 - 영상 업로드(또는 경로 입력) -> Lada v4 fast로 원본 모자이크 위치 탐지
 - 영상 전체 위치를 시간순으로 다듬기 (점멸/크기 흔들림 방지)
 - 주변 피부색으로 채운 뒤 부드러운 블러로 덮기 -> 원본과 같은 형식(압축 방식·화질·소리 트랙)으로 저장
"""
import sslfix  # noqa: F401  (인증서 확인을 윈도우 방식으로 — 맨 먼저)
import os, collections, sys, json, time, uuid, threading, subprocess, traceback, urllib.request, urllib.parse, hashlib, shutil, re
import numpy as np
import cv2
from flask import Flask, request, jsonify, send_file, Response, redirect

BASE = os.path.dirname(os.path.abspath(__file__))
# 모델·캐시는 전부 생성기 폴더(D드라이브 등) 안에 — C드라이브 사용자 폴더(.cache)에 쌓이지 않게. 받아쓰기 프로그램에도 그대로 물려줌
CACHE = os.path.join(BASE, "cache")
for _k, _v in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch"), ("MODELSCOPE_CACHE", "modelscope"), ("XDG_CACHE_HOME", "")):
    os.environ[_k] = os.path.join(CACHE, _v) if _v else CACHE

import cover
import media

JOBS = os.path.join(BASE, "jobs")
MODEL_PATH = os.path.join(BASE, "models", "lada_mosaic_detection_model_v4_fast.pt")
MODEL_URL = "https://huggingface.co/ladaapp/lada/resolve/main/lada_mosaic_detection_model_v4_fast.pt"
FAKE = os.environ.get("MOSAIC_FAKE") == "1"   # 개발용 테스트 모드
os.makedirs(JOBS, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = None
state = {}            # job_id -> dict
class _FifoLock:
    """먼저 줄 선 작업부터 차례로 (새로 만들기·수정본 만들기가 섞여도 넣은 순서대로)"""

    def __init__(self):
        self.c = threading.Condition()
        self.q = collections.deque()
        self.busy = False

    def __enter__(self):
        me = object()
        with self.c:
            self.q.append(me)
            while self.busy or self.q[0] is not me:
                self.c.wait()
            self.q.popleft()
            self.busy = True
        return self

    def __exit__(self, *a):
        with self.c:
            self.busy = False
            self.c.notify_all()

    def locked(self):
        return self.busy


run_lock = _FifoLock()
_model = None


# ---------------- 도구 준비 ----------------
import queue, platform
from fractions import Fraction


def det_size(W, H):
    """위치 찾기용 크기: 탐지 모델은 어차피 640(노출은 320)으로 줄여서 보므로, 큰 영상은 가로 960 근처로 줄여 풀어서 넘김
    (모델이 보는 그림은 거의 같고, 풀어서 넘기고·바꾸고·모델 앞뒤 처리하는 양이 4K 기준 1080p로 넘길 때의 1/4)"""
    if W <= 1280:
        return W, H
    k = W / 960.0
    return int(round(W / k / 2)) * 2, int(round(H / k / 2)) * 2


def frames(src, depth=16, table=None, size=None, ana=None):
    """영상 프레임을 다른 일과 동시에 미리 읽어 둠 (읽는 시간만큼 빨라짐).
    그리기 단계와 똑같이 ffmpeg로 풀고, 프레임마다 시간을 table에 기록 (다른 단계에서 프레임 번호를 정확히 맞추는 데 씀)"""
    info = media.probe(src)
    W, H = size or (info["W"], info["H"])
    small = (W, H) != (info["W"], info["H"])
    gs = small and _hw_for(src)                         # 줄이기도 그래픽카드 안에서 (4K 프레임을 CPU로 내려받지 않음)
    vf = (f"scale_cuda={W}:{H}:interp_algo=lanczos,hwdownload,format=nv12" if gs else f"scale={W}:{H}:flags=area") if small else None
    q = queue.Queue(maxsize=depth)

    def reader():
        d = Dec(src, 0, 10 ** 9, W, H, info["fps"], seek=False, threads=max(2, min(8, (os.cpu_count() or 4) // 2)), mi=info, vf=vf, hwout=gs)   # 혼자 읽으니까 CPU를 넉넉히
        while True:
            got = d.read()
            if got is None:
                break
            if table is not None:
                table.append(got[2])
            q.put(np.frombuffer(got[1], np.uint8).reshape(H, W, 3).copy())
        d.close()
        q.put(None)

    def reader_ana():
        """1080p로 풀어서 그대로(색 변환 없이) 분석용 사본에 쓰고, 찾기용 작은 크기로 줄여서 넘김"""
        Wa, Ha = ana.w, ana.h
        gsa = _hw_for(src)
        vfa = f"scale_cuda={Wa}:{Ha}:interp_algo=lanczos,hwdownload,format=nv12" if gsa else f"scale={Wa}:{Ha}:flags=area"
        d = Dec(src, 0, 10 ** 9, Wa, Ha, info["fps"], "yuv420p", Wa * Ha * 3 // 2, seek=False,
                threads=max(2, min(8, (os.cpu_count() or 4) // 2)), vf=vfa, hwout=gsa)
        conv = _BT709_FIX if (info.get("matrix_tagged") and info.get("matrix") == "bt709") else False
        while True:
            got = d.read()
            if got is None:
                break
            if table is not None:
                table.append(got[2])
            raw = got[1]
            ana.put(raw)
            a = np.frombuffer(raw, np.uint8)
            Y = a[:Wa * Ha].reshape(Ha, Wa)
            U = a[Wa * Ha:Wa * Ha * 5 // 4].reshape(Ha // 2, Wa // 2)
            V = a[Wa * Ha * 5 // 4:].reshape(Ha // 2, Wa // 2)
            i420 = np.vstack([cv2.resize(Y, (W, H), interpolation=cv2.INTER_AREA),
                              cv2.resize(U, (W // 2, H // 2), interpolation=cv2.INTER_AREA).reshape(H // 4, W),
                              cv2.resize(V, (W // 2, H // 2), interpolation=cv2.INTER_AREA).reshape(H // 4, W)])
            b = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
            if conv is not False:
                b = cv2.transform(b, conv)
            q.put(b)
        d.close()
        q.put(None)
    threading.Thread(target=reader_ana if ana is not None else reader, daemon=True).start()
    while True:
        f = q.get()
        if f is None:
            return
        yield f


def fmt_sec(s):
    s = int(max(0, s))
    return f"{s // 60}분 {s % 60}초" if s >= 60 else f"{s}초"


_enc = None


_enc_note = ""


def encoder_args():
    """그래픽카드 인코더(NVENC)가 되면 그걸로, 안 되면 CPU(x264)로 저장. 실패 이유는 _enc_note에 남김"""
    global _enc, _enc_note
    if _enc is None:
        test = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=1920x1080:d=0.3",
                "-pix_fmt", "yuv420p", "-c:v", "h264_nvenc", "-preset", "p4", "-f", "null", "-"]
        try:
            r = subprocess.run(test, capture_output=True, timeout=60)
            ok = r.returncode == 0
            if not ok:
                _enc_note = r.stderr.decode("utf-8", "ignore").strip()[-300:]
        except Exception as e:
            ok = False
            _enc_note = str(e)[:300]
        _enc = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "17", "-b:v", "0"], "그래픽카드(NVENC)") if ok \
            else (["-c:v", "libx264", "-crf", "16", "-preset", "veryfast"], "CPU(x264)")
    return _enc


def sysinfo():
    info = {"os": platform.platform(), "cpu": platform.processor() or platform.machine(), "cores": os.cpu_count()}
    try:   # Windows: CPU 제품명
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["vram_gb"] = round(p.total_memory / 1e9, 1)
        else:
            info["gpu"] = "없음 (CPU로 탐지 — 느림)"
    except Exception:
        info["gpu"] = "확인 불가"
    info["encoder"] = encoder_args()[1]
    return info
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def ensure_model(job):
    if FAKE or os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    tmp = MODEL_PATH + ".part"
    job["msg"] = "Lada 탐지 모델 내려받는 중 (처음 한 번만)"

    def hook(n, bs, total):
        if total > 0:
            job["msg"] = f"Lada 탐지 모델 내려받는 중 {min(100, n * bs * 100 // total)}% (처음 한 번만)"
    urllib.request.urlretrieve(MODEL_URL, tmp, hook)
    os.replace(tmp, MODEL_PATH)


def get_model(job=None):
    global _model
    if _model is None:
        if job is not None:
            job["msg"] = "탐지 모델 불러오는 중 (처음 한 번은 30초~1분 걸려요)"
        from ultralytics import YOLO
        _model = YOLO(MODEL_PATH)
    return _model


# ---------------- 1단계: 위치 탐지 ----------------
def detect_fake(frames):
    out = []
    for f in frames:
        m = (f.astype(np.int32).sum(2) < 120).astype(np.uint8)
        ys, xs = np.nonzero(m)
        out.append(None if len(xs) < 30 else [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
    return out


def predict_safe(model, frames, dev):
    """그래픽카드 메모리가 모자라면 한 번에 넣는 장 수를 줄여 다시 시도, 그래도 안 되면 그 묶음만 CPU로"""
    import torch
    step = len(frames)
    while True:
        try:
            out = []
            for s in range(0, len(frames), step):
                out += model.predict(frames[s:s + step], imgsz=640, conf=0.25, verbose=False, device=dev, half=(dev == 0))
            return out
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or dev == "cpu":
                raise
            torch.cuda.empty_cache()
            if step > 1:
                step = max(1, step // 2)
            else:
                dev = "cpu"


def detect_lada(frames):
    """반환: 프레임마다 (가장 큰 모자이크 상자, 찾은 모자이크 전부 [x1,y1,x2,y2,확신도,윤곽])"""
    import torch
    model = get_model()
    dev = 0 if torch.cuda.is_available() else "cpu"
    res = predict_safe(model, frames, dev)
    out = []
    for r in res:
        if r.boxes is None or len(r.boxes) == 0:
            out.append((None, []))
            continue
        b = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        polys = []
        eps = max(0.5, 2.0 * r.orig_shape[1] / 1920)    # 윤곽 단순화 정도 (넘겨준 그림 크기에 맞춰 원본 기준 정밀도는 예전과 같게)
        try:                                   # 모자이크의 실제 윤곽 (있으면)
            for p in r.masks.xy:
                p = cv2.approxPolyDP(np.asarray(p, np.float32).reshape(-1, 1, 2), eps, True)
                polys.append(p.reshape(-1, 2).round().astype(int).tolist())
        except Exception:
            polys = []
        allb = []
        for k in range(len(b)):
            allb.append([round(float(v), 1) for v in b[k]] + [round(float(conf[k]), 3), polys[k] if k < len(polys) else None])
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        out.append(([float(v) for v in b[int(area.argmax())]], allb))   # 가장 큰 모자이크 + 전부
    return out


def detect_fake_all(frames):
    return [(b, [b + [1.0, None]] if b else []) for b in detect_fake(frames)]


class ProxyWriter:
    """위치 찾기 단계에서 읽는 프레임으로 검수용 미리보기 영상도 같이 만듦 (영상을 한 번 더 읽지 않게)"""

    def __init__(self, path, W, H, fps_str):
        self.path, self.h = path, 540
        self.w = max(2, int(round(W * 540 / H / 2)) * 2)
        self.q = queue.Queue(maxsize=32)
        self.p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{self.w}x{self.h}", "-r", fps_str, "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                                   "-crf", "26", "-g", "15", "-pix_fmt", "yuv420p", "-threads", "2", "-an", path + ".part.mp4"],
                                  stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.ok = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            if not self.ok:
                continue
            try:
                self.p.stdin.write(cv2.resize(f, (self.w, self.h), interpolation=cv2.INTER_AREA).tobytes())
            except Exception:
                self.ok = False

    def put(self, f):
        self.q.put(f)

    def close(self):
        self.q.put(None)
        self.t.join()
        try:
            self.p.stdin.close()
        except Exception:
            pass
        if self.p.wait() == 0 and self.ok:
            os.replace(self.path + ".part.mp4", self.path)
            return True
        return False


ANA_GOP = 15      # 분석용 사본의 키 간격: 짧게 해서 검수 화면 미리보기로도 씀 (재생선을 옮길 때 바로 그 장면이 나오게)


class AnaWriter(ProxyWriter):
    """4K 같은 큰 영상: 위치 찾기 때 그래픽카드가 1080p로 줄여 푼 프레임을 '분석용 사본'으로 같이 저장 (색 변환 없이 그대로, 거의 손실 없는 화질).
    훑기와 저장 단계의 블러 재료 계산은 4K 원본을 다시 풀지 않고 이 사본을 읽음 → 4K 원본 풀기가 4번 → 2번"""

    def __init__(self, path, W, H, fps_str, info):
        self.path, self.w, self.h = path, W, H
        self.q = queue.Queue(maxsize=32)
        m = info.get("matrix", "bt709")
        cs = "bt709" if m == "bt709" else "smpte170m"
        tags = (["-colorspace", cs] if info.get("matrix_tagged") else []) + ["-color_range", "tv"]
        self.p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                                   "-s", f"{W}x{H}", "-r", fps_str, "-i", "-",
                                   "-c:v", "libx264", "-preset", "superfast", "-crf", "17", "-g", str(ANA_GOP), "-pix_fmt", "yuv420p",
                                   *tags, "-threads", "6", "-an", path + ".part.mp4"],
                                  stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.ok = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            if not self.ok:
                continue
            try:
                self.p.stdin.write(f)
            except Exception:
                self.ok = False


def _ana_info(d, n):
    """작업 폴더의 분석용 사본: (경로, 가로, 세로) — 없거나 장수가 안 맞으면 None (그때는 원본을 직접 풂)"""
    try:
        a = json.load(open(os.path.join(d, "ana.json")))
        p_ = os.path.join(d, "ana.mp4")
        if a.get("n") == n and os.path.exists(p_):
            return p_, int(a["W"]), int(a["H"])
    except Exception:
        pass
    return None


def _make_ana(src, d):
    """큰 영상이면 분석용 사본 쓰개를 만듦 (안 맞는 영상이면 None → 예전처럼 원본을 직접 풂)"""
    import cover2
    try:
        mi0 = media.probe(src)
        ok = (cover2.FAST_SCAN and os.environ.get("MOSAIC_ANA") != "0" and mi0.get("range") != "pc"
              and str(mi0.get("pix_fmt", "")).startswith("yuv"))
        asz = _ana_size(mi0["W"], mi0["H"]) if ok else None
        return AnaWriter(os.path.join(d, "ana.mp4"), *asz, mi0["fps_str"], mi0) if asz else None
    except Exception:
        traceback.print_exc()
        return None


def _finish_ana(ana, d, n2):
    if ana is None:
        return False
    try:
        if ana.close() and _count_frames(os.path.join(d, "ana.mp4")) == n2:
            json.dump({"n": n2, "W": ana.w, "H": ana.h, "g": ANA_GOP}, open(os.path.join(d, "ana.json"), "w"))
            return True
        print("  분석용 사본을 못 만들어서 원본을 직접 풀어요", flush=True)
    except Exception:
        traceback.print_exc()
    return False


def _ana_size(W, H):
    """분석용 사본 크기 (빠른 훑기 크기와 같음, 1080p). 작은 영상은 사본을 안 만듦(None)"""
    s = _scan_scale(W, H)
    if s <= 1:
        return None
    return int(round(W / s / 2)) * 2, int(round(H / s / 2)) * 2


NUDE_EVERY = 3   # 얼굴·노출 찾기는 3프레임마다 (모자이크 옆 노출·얼굴 위치만 쓰므로 충분)


def detect_all(src, job, n, proxy=None, table=None, ana=None, skip=None):
    """skip = [(시작, 끝)] 원본 프레임 (끝 포함): 컷 편집에서 뺀 구간 — 영상은 읽지만 원본 모자이크·노출 찾기는 안 함"""
    skf = None
    if skip:
        sk = sorted(skip)
        skf = lambda i: any(a <= i <= b for a, b in sk)
    detect = detect_fake_all if FAKE else detect_lada
    if not FAKE:
        get_model(job)
    try:
        import torch
        how = "그래픽카드" if torch.cuda.is_available() else "CPU (느림: 그래픽카드를 못 쓰는 상태)"
    except Exception:
        how = "CPU"
    job["det_how"] = how
    boxes, all_boxes, exps, batch, i = {}, {}, {}, [], 0
    nude = None
    if not FAKE:
        try:                                             # 얼굴·노출 찾기도 여기서 같이 (그래픽카드가 있으면 그래픽카드로)
            import cover2
            nude = cover2.NudeBatch()
            job["nude_how"] = nude.how
        except Exception:
            traceback.print_exc()
            nude = None
    last_e = {"must": [], "faces": []}
    t0 = time.time()
    inf_ = media.probe(src)
    Wd, Hd = det_size(inf_["W"], inf_["H"])
    k_ = inf_["W"] / Wd                                  # 줄여서 찾은 위치를 원래 크기로 되돌리는 배율
    sb = (lambda b: [v * k_ for v in b[:4]] + list(b[4:])) if k_ != 1 else (lambda b: b)
    sp = (lambda p: [[round(x * k_), round(y * k_)] for x, y in p] if p else p) if k_ != 1 else (lambda p: p)
    it = frames(src, table=table, size=(Wd, Hd), ana=ana)
    step = analysis_step(inf_.get("fps"))              # 1초에 60장 영상은 두 장에 한 장만 찾고 사이 장은 앞 장 결과를 그대로 씀
    bidx, total = [], 0                                # 이번 묶음에 든 프레임 번호들, 지금까지 읽은 프레임 수
    last_b, last_a = None, []

    def fill_to(upto):                                 # upto 앞까지 아직 결과가 없는 프레임은 바로 앞 결과로
        nonlocal i
        while i < upto:
            if str(i) not in boxes:
                boxes[str(i)] = last_b
                all_boxes[str(i)] = last_a
                if nude is not None:
                    exps[str(i)] = last_e
            i += 1
    while True:
        f = next(it, None)
        if f is not None:
            if proxy is not None:
                proxy.put(f)
            if total % step == 0 and not (skf and skf(total)):
                batch.append(f)
                bidx.append(total)
            total += 1
        if batch and (len(batch) == 8 or f is None):
            for k, (b, allb) in enumerate(detect(batch)):
                fi = bidx[k]
                fill_to(fi)
                last_b = sb(b) if b else b
                last_a = [sb(a[:5]) + [sp(a[5]) if len(a) > 5 else None] for a in allb] if k_ != 1 else allb
                boxes[str(fi)], all_boxes[str(fi)] = last_b, last_a
                if nude is None:
                    i = fi + 1
            if nude is not None:
                try:
                    sel = [k for k in range(len(batch)) if bidx[k] % (NUDE_EVERY * step) == 0]
                    res = dict(zip(sel, nude.detect([batch[k] for k in sel]))) if sel else {}
                    if k_ != 1:
                        res = {kk: {"must": [sb(b) for b in e["must"]], "faces": [(c, sb(b)) for c, b in e["faces"]]} for kk, e in res.items()}
                    for k in range(len(batch)):
                        if k in res:
                            last_e = res[k]
                        exps[str(bidx[k])] = last_e
                    i = bidx[-1] + 1
                except Exception:
                    traceback.print_exc()
                    nude = None
                    exps = {}
            batch, bidx = [], []
            job["pct"] = int(total * 50 / max(n, 1))
            el = time.time() - t0
            left = el / max(total, 1) * (n - total)
            job["msg"] = f"원본 모자이크 위치·노출 찾는 중 {total}/{n} 프레임 · {how}{' · 두 장에 한 장' if step > 1 else ''} · 이 단계 남은 시간 약 {fmt_sec(left)}"
        elif skf and f is not None and total % 300 == 0:   # 뺀 구간을 지나는 중에도 진행 표시
            job["pct"] = int(total * 50 / max(n, 1))
            job["msg"] = f"뺀 구간 건너뛰는 중 {total}/{n} 프레임 (찾기 안 함)"
        if f is None:
            break
    fill_to(total)
    if skf:                                            # 뺀 구간은 '아무것도 없음'으로 (앞 결과가 이어 붙지 않게)
        for k in range(total):
            if skf(k):
                boxes[str(k)], all_boxes[str(k)] = None, []
                if str(k) in exps:
                    exps[str(k)] = {"must": [], "faces": []}
    return boxes, all_boxes, exps if (nude is not None and len(exps) == total) else None, total


def analysis_step(fps):
    """찾기·훑기를 몇 장마다 할지: 1초에 40장 넘는 영상(60fps)은 2장마다 (30fps 영상과 같은 촘촘함)"""
    try:
        return 2 if float(fps) > 40 and os.environ.get("MOSAIC_FULLRATE") != "1" else 1
    except Exception:
        return 1


def out_step(fps):
    """결과 영상을 몇 장마다 한 장씩 남길지: 방송본부 납품은 30프레임 → 1초에 40장 넘는 영상(60fps)은 2장에 1장 (해상도·형식은 그대로)"""
    try:
        return 2 if float(fps) > 40 and os.environ.get("MOSAIC_KEEP_FPS") != "1" else 1
    except Exception:
        return 1


def _out_fr(fps_str, D):
    """결과 영상의 초당 장수 글자 (60000/1001 → 30000/1001)"""
    f = Fraction(fps_str) / D
    return f"{f.numerator}/{f.denominator}"


def _halve_enc(enc, D, info):
    """장수를 줄여 저장할 때 압축 설정 맞추기: 장면 묶음(-g)은 같은 초 길이로, DNxHD(옛 방식)는 초당 장수에 맞는 비트레이트로"""
    if D == 1:
        return list(enc)
    enc = list(enc)
    for i_ in range(len(enc) - 1):
        if enc[i_] == "-g":
            enc[i_ + 1] = str(max(1, int(enc[i_ + 1]) // D))
    if (info.get("codec") or "").lower() == "dnxhd" and "-b:v" in enc:
        i_ = enc.index("-b:v")
        enc[i_ + 1] = str(int(enc[i_ + 1]) // D)
    return enc


def _save_enc(src):
    """결과 저장 설정 (원본과 같은 압축 방식·화질, 60fps면 30fps) → (정보, 픽셀 형식, 압축 인자, 설명, 그래픽카드 압축, D, 결과 초당 장수)"""
    info = media.probe(src)
    fmt = media.compose_fmt(info)
    enc, desc = media.encode_args(info, fmt)
    genc = media.gpu_encode_args(info, fmt)             # 원본이 H.264/H.265면 그래픽카드로 압축 (같은 비트레이트)
    if genc:
        enc, desc = genc, desc + " · 그래픽카드 압축"
    elif media.GPU_ENC_WHY:
        desc += " · CPU 압축 (" + media.GPU_ENC_WHY + ")"
    D = out_step(Fraction(info["fps_str"]))              # 60fps 원본은 30fps로 저장 (방송본부 납품 기준, 해상도·형식은 그대로)
    enc = _halve_enc(enc, D, info)
    ofr = _out_fr(info["fps_str"], D)
    return info, fmt, enc, desc, genc, D, ofr


# ---------------- 2단계: 덮기 + 저장 ----------------
PART = 600    # 저장 조각 하나의 프레임 수 (약 20초). 수정본은 바뀐 조각만 다시 만듦
WARMUP = 30   # 조각 앞부분에서 미리 돌려 두는 프레임 수 (앞 조각과 블러가 자연스럽게 이어지게)


def _bt_fix():
    """BT.601로 바꾼 BGR → BT.709로 바꾼 BGR (같은 YUV를 두 공식으로 바꾼 결과 사이의 관계, BGR 순서)"""
    def T(kr, kb):
        kg = 1 - kr - kb
        return np.array([[kr, kg, kb], [-kr / (2 * (1 - kb)), -kg / (2 * (1 - kb)), 0.5], [0.5, -kg / (2 * (1 - kr)), -kb / (2 * (1 - kr))]])
    C = np.linalg.inv(T(0.2126, 0.0722)) @ T(0.299, 0.114)
    return np.ascontiguousarray(C[::-1, ::-1]).astype(np.float32)


_BT709_FIX = _bt_fix()


class Dec:
    """영상의 start번째 프레임부터 count장을 정확히 풀어 읽음.
    시간으로 건너뛰면 영상 형식에 따라 1~2프레임 어긋날 수 있어서, 1초 앞에서부터 풀고 각 프레임의 시간을 보고 번호를 맞춤.
    table(위치 찾기 단계에서 기록한 프레임별 시간)이 있으면 그걸로 번호를 찾음 (시간이 고르지 않은 영상도 정확)"""

    def __init__(self, src, start, count, W, H, fps, pix_fmt="bgr24", fsz=None, t0=0.0, table=None, seek=True, threads=2, mi=None, vf=None, hwout=False):
        self.src, self.start, self.end, self.fps, self.t0 = src, start, start + count, fps, t0
        self.vf, self.hwout = vf, hwout
        self.pix_fmt, self.fsz = pix_fmt, fsz or W * H * 3
        self.W, self.H, self.conv = W, H, None
        # BGR이 필요할 때: ffmpeg에서 BGR로 바꿔 넘기면 한 장이 6MB라 윈도우에서 넘기는 통로가 막힘 →
        # 절반 크기(YUV 4:2:0)로 넘겨받고 여기서 바꿈 (ffmpeg가 바꾸던 것과 같은 색 공식)
        if pix_fmt == "bgr24" and mi and mi.get("range") != "pc" and W % 2 == 0 and H % 2 == 0 \
                and str(mi.get("pix_fmt", "")).startswith("yuv"):
            self.pix_fmt, self.fsz = "yuv420p", W * H * 3 // 2
            self.conv = _BT709_FIX if (mi.get("matrix_tagged") and mi.get("matrix") == "bt709") else False
        self.table, self.threads = table, threads
        self.lut = {round(t * 1000, 1): k for k, t in enumerate(table)} if table else None
        self.order = 0
        self.last = None
        if not seek or start <= 0:
            ss = 0.0
        elif table and start < len(table):
            ss = max(0.0, table[start] - table[0] - 1.0)
        else:
            ss = max(0.0, start / fps - 1.0)
        self._open(ss)

    def _open(self, ss):
        self.ss = ss
        self.p = subprocess.Popen([ffmpeg_exe(), "-hide_banner", "-nostats", "-loglevel", "info", "-threads", str(self.threads),
                                   "-filter_threads", str(max(1, self.threads)), "-copyts",
                                   *(["-hwaccel", "cuda"] + (["-hwaccel_output_format", "cuda"] if self.hwout else []) if _hw_for(self.src) else []),   # 그래픽카드로 풀기 (CPU로 푼 것과 같은 걸 확인한 영상만)
                                   *(["-ss", f"{ss:.6f}"] if ss > 0 else []), "-i", self.src, "-map", "0:v:0",
                                   "-vf", (self.vf + "," if self.vf else "") + "showinfo=checksum=0", "-fps_mode", "passthrough",   # 프레임을 복제·생략하지 않고 풀린 그대로
                                   "-f", "rawvideo", "-pix_fmt", self.pix_fmt, "-"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.fsz * 4)
        self.tq = queue.Queue()

        def rd(p=self.p, tq=self.tq):
            for line in iter(p.stderr.readline, b""):
                k = line.find(b"pts_time:")
                if k >= 0:
                    try:
                        tq.put(float(line[k + 9:].split()[0]))
                    except Exception:
                        tq.put(None)
            tq.put("end")
        threading.Thread(target=rd, daemon=True).start()
        self.first = True

    def _index(self, t):
        if self.ss == 0 and not self.lut:                 # 처음부터 순서대로 읽는 중이면 순서가 곧 번호
            return self.order
        if self.lut:
            k = self.lut.get(round(t * 1000, 1))
            if k is not None:
                return k
            if self.last is not None:                     # 시간표에 없는 시간이면 바로 앞 프레임 다음 번호로
                return self.last + 1
            return int(round((t - self.table[0]) * self.fps))
        return int(round((t - self.t0) * self.fps))

    def read(self):
        """→ (프레임 번호, 바이트(또는 BGR 배열), 프레임 시간) 또는 None(끝)"""
        got = self._read()
        if got is None or self.conv is None:
            return got
        idx, buf, t = got
        b = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(self.H * 3 // 2, self.W), cv2.COLOR_YUV2BGR_I420)
        if self.conv is not False:
            b = cv2.transform(b, self.conv)
        return idx, b, t

    def _read(self):
        while True:
            buf = self.p.stdout.read(self.fsz)
            if len(buf) < self.fsz:
                return None
            t = self.tq.get(timeout=120)
            if t == "end":
                return None
            idx = self._index(t if t is not None else 0.0)
            self.order += 1
            self.last = idx
            if self.first:
                self.first = False
                if idx > self.start and self.ss > 0:       # 건너뛰기가 너무 멀리 갔으면 처음부터 다시 (느리지만 정확)
                    self.close()
                    self.order, self.last = 0, None
                    self._open(0.0)
                    continue
            if idx < self.start:
                continue
            if idx >= self.end:
                return None
            return idx, buf, t

    def close(self):
        try:
            self.p.kill()
        except Exception:
            pass
        try:
            self.p.stdout.close()
        except Exception:
            pass


def _hw_for(src):
    return os.environ.get("MOSAIC_HWDEC_ON") == "1" and os.environ.get("MOSAIC_HWDEC_SRC") == src


def _set_hw(src, job=None):
    """이 영상을 그래픽카드로 풀어도 되는지 한 번 확인해서 일꾼들에게 알려 둠 (환경 변수로 물려줌)"""
    if job is not None:
        job["msg"] = "그래픽카드로 영상을 풀 수 있는지 확인하는 중"
    try:
        ok = media.hw_decode_ok(src, media.probe(src))
    except Exception:
        ok = False
    os.environ["MOSAIC_HWDEC_SRC"] = src
    os.environ["MOSAIC_HWDEC_ON"] = "1" if ok else "0"
    return ok


def _low_priority():
    """생성 작업은 낮은 우선순위로 (작업 중에도 컴퓨터를 쓸 수 있게). ffmpeg 같은 하위 작업도 그대로 물려받음.
    또 일꾼 하나는 CPU 하나만 쓰게 함: 그림 계산 도구(cv2)는 원래 혼자서 CPU를 전부 쓰려고 해서,
    8개가 동시에 그러면 서로 자리를 뺏느라 8배가 아니라 1.7배밖에 안 빨라짐 (속도 점검으로 확인)"""
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    if os.environ.get("MOSAIC_FULL") == "1":          # 밤샘 모드: 보통 우선순위로 CPU를 다 씀
        return
    try:
        import psutil
        pr = psutil.Process()
        if os.name == "nt":
            pr.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            pr.nice(10)
    except Exception:
        pass


def _mem_free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return 99


def _is_mem_err(e):
    t = str(e)
    return "MemoryError" in t or "Unable to allocate" in t or "out of memory" in t.lower()


def _mem_workers(K, W, H):
    """남은 메모리(RAM)에 맞춰 동시에 할 수를 줄임 (4K는 일꾼 하나가 프레임 몇 장씩 들고 계산해서 메모리를 많이 씀)"""
    try:
        import psutil
        avail = psutil.virtual_memory().available
    except Exception:
        return K
    per = W * H * 3 * 40 + 300e6                         # 일꾼 하나에 필요한 대략의 메모리 (4K ≈ 1.3GB, FHD ≈ 0.55GB)
    return max(1, min(K, int(avail * 0.7 / per)))


def _cpu_workers(n, cap=8):
    """동시에 쓸 CPU 수: 작업 중에도 컴퓨터를 쓸 수 있게 둘은 항상 비워 둠 (최대 cap개)"""
    cores = os.cpu_count() or 2
    if os.environ.get("MOSAIC_FULL") == "1":          # 밤샘 모드: 비워 두는 CPU 없이 (최대 16개)
        return max(1, min(cores, 16, n // 60))
    return max(1, min(cores - 2, cap, n // 60))


def _scan_scale(W, H):
    """빠른 훑기: 이 배만큼 줄이면 1080p 크기 (작은 영상은 1 = 그대로)"""
    return max(1.0, min(W / 1920, H / 1080)) if W > 2000 else 1.0


def _scale_in(entries, ex, k):
    """원본 크기 좌표(모자이크 상자·윤곽, 노출 상자) → 줄인 크기"""
    out = []
    for e in entries:
        e = list(e)
        e[1] = [v * k for v in e[1]]
        if e[2]:
            e[2] = [[x * k, y * k] for x, y in e[2]]
        out.append(tuple(e))
    if ex is not None:
        ex = {"must": [[v * k for v in b] for b in ex.get("must", [])],
              "faces": [(c, [v * k for v in b]) for c, b in ex.get("faces", [])]}
    return out, ex


def _scale_out(r, s):
    """줄인 크기에서 찾은 '덮을 곳' → 원본 크기 좌표"""
    return {"req": {k: [[x * s, y * s] for x, y in v] for k, v in r["req"].items()},
            "loose": [[v * s for v in b] for b in r["loose"]], "cut": r["cut"]}


def _scan_worker(src, start, count, W, H, fps, mi, table, entries, exps, params, outp, counter, q):
    """1단계(훑기): 이 조각의 프레임마다 '반드시 덮을 곳'을 모아 파일로 저장"""
    _low_priority()
    try:
        import cover2, pickle
        for k, v in params.items():
            (k in cover2.FIXED) or setattr(cover2, k, v)
        w0 = max(0, start - WARMUP)
        total = start + count - w0
        s = _scan_scale(W, H) if params.get("FAST_SCAN") else 1.0   # 빠른 훑기: 큰 영상은 1080p 크기로 줄여서 훑음
        W2, H2 = (int(round(W / s / 2)) * 2, int(round(H / s / 2)) * 2) if s > 1 else (W, H)
        ana = params.get("_ana")
        if ana and s > 1 and (ana[1], ana[2]) == (W2, H2):   # 위치 찾기 때 만든 1080p 분석용 사본을 읽음 (4K 원본을 다시 풀지 않음)
            dec = Dec(ana[0], w0, total, W2, H2, fps, t0=0.0, table=None, mi=media.probe(ana[0]))
        else:
            gscale = s > 1 and _hw_for(src)                 # 줄이기도 그래픽카드 안에서 (4K 프레임을 CPU로 내려받지 않음)
            dec = Dec(src, w0, total, W2, H2, fps, t0=mi.get("t0", 0.0), table=table, mi=mi,
                      vf=(f"scale_cuda={W2}:{H2}:interp_algo=lanczos,hwdownload,format=nv12" if gscale else f"scale={W2}:{H2}:flags=area") if s > 1 else None,
                      hwout=gscale)
        A = cover2.Analyzer()
        res = [None] * count
        step = analysis_step(fps)                         # 60fps 영상: 두 장에 한 장만 훑고 사이 장은 앞 장 결과 그대로
        prev_r = None
        while True:
            got = dec.read()
            if got is None:
                break
            i, buf, _ = got
            if step > 1 and i % step and prev_r is not None:
                if i >= start:
                    res[i - start] = prev_r
                    with counter.get_lock():
                        counter.value += 1
                continue
            j = i - w0
            f = np.frombuffer(buf, np.uint8).reshape(H2, W2, 3)
            ent = entries[j] if j < len(entries) else []
            ex = exps[j] if exps is not None and j < len(exps) else None
            if s > 1:
                ent, ex = _scale_in(ent, ex, 1 / s)
            r = A.analyze(f, i, ent, ex)
            if s > 1:
                r = _scale_out(r, s)
            prev_r = r
            if i >= start:
                res[i - start] = r
                with counter.get_lock():
                    counter.value += 1
        dec.close()
        pickle.dump(res, open(outp, "wb"))
        q.put((start, len(res), None))
    except Exception:
        q.put((start, 0, traceback.format_exc()[-800:]))


def _paint_worker(src, runs, count, W, H, fps, params, mi, subs, counter, q):
    """3단계(그리기): 원본을 원본 픽셀 형식(YUV) 그대로 풀고, 계획된 블러만 섞어서, 원본과 같은 압축 방식으로 조각 저장.
    runs: [(시작, 프레임 수, 블러, 윤곽, [(조각번호, 조각시작, 조각길이, 파일)])] — 이어진 구간은 한 번에 풀고 조각마다 따로 압축
    (조각은 남겨 둬서, 검수 뒤 수정본을 만들 때 안 바뀐 조각은 다시 만들지 않음). 블러가 없는 곳의 픽셀은 원본 그대로"""
    _low_priority()
    try:
        import cover2
        for k, v in params.items():
            (k in cover2.FIXED) or setattr(cover2, k, v)
        fmt = mi["compose"]
        fsz = media.frame_bytes(fmt, W, H)
        ov = None
        if subs and subs.get("cues"):                   # 자막 입히기
            import subrender
            ov = subrender.Overlay(subs["cues"], W, H, fps, subs.get("style"))
        made = {}
        tm = {"read": 0.0, "paint": 0.0, "write": 0.0}         # 어디서 시간이 드는지 (영상 풀기 / 블러 그리기 / 압축에 넘기기)
        D = mi.get("D", 1)                                     # 결과는 D장에 한 장만 (60fps → 30fps)
        for start, cnt, ells, polys, parts in runs:
            w0 = max(0, start - WARMUP)
            dec = Dec(src, w0, start + cnt - w0, W, H, fps, fmt, fsz, t0=mi["t0"], table=mi.get("table"))
            P = cover2.Painter()
            st = {"pi": 0, "out": None, "expect": start}

            def finish():
                o = st["out"]
                o.stdin.close()
                err = o.stderr.read().decode("utf-8", "ignore")
                if o.wait() != 0:
                    raise RuntimeError("조각 저장 실패: " + err[-300:])
                idx, ps, pc, path = parts[st["pi"]]
                os.replace(path + ".tmp", path)
                made[idx] = pc
                st["out"] = None
                st["pi"] += 1

            def put(b_):
                if st["out"] is None:
                    path = parts[st["pi"]][3]
                    if path.endswith(".ts"):              # 이어 붙이기용 조각: 영상 전체 기준 시각을 붙여 두면 파일을 그대로 이어도 됨
                        ofs = 10 + float(parts[st["pi"]][1] / Fraction(mi["fps_str"]))
                        cont = ["-output_ts_offset", f"{ofs:.9f}", "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts"]
                    else:
                        cont = ["-f", "nut"]
                    st["out"] = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt,
                                                  "-s", f"{W}x{H}", "-r", mi.get("ofr", mi["fps_str"]), *mi["inp"], "-i", "-", *mi["enc"], "-threads", "2",
                                                  *cont, path + ".tmp"], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    if st["expect"] % D == 0:                 # 결과에 남는 장만 압축기에 넘김
                        st["out"].stdin.write(b_)
                except (BrokenPipeError, OSError):
                    raise RuntimeError("조각 저장 실패: " + st["out"].stderr.read().decode("utf-8", "ignore")[-400:])
                st["expect"] += 1
                with counter.get_lock():
                    counter.value += 1
                _, ps, pc, _ = parts[st["pi"]]
                if st["expect"] >= ps + pc:
                    finish()
            data = None                                  # 조각마다 정확히 정해진 장수를 순서대로 씀 (혹시 빠지면 앞 프레임으로 채움)
            while st["expect"] < start + cnt:
                _t = time.time()
                got = dec.read()
                tm["read"] += time.time() - _t
                if got is None:
                    break
                i, buf, _ = got
                j = i - w0
                if i >= start and i < st["expect"]:           # 같은 프레임이 또 나오면 건너뜀
                    continue
                if i >= start + cnt:
                    break
                if i >= start and i % D and i + 1 < start + cnt:   # 결과에서 빠지는 장은 그리지 않음 (빈자리 채우기용으로만 남김)
                    data = buf if data is None else data
                    continue
                _t = time.time()
                yf = media.YuvFrame(buf, fmt, W, H, mi["matrix"], mi["range"])
                changed = P.paint_yuv(yf, ells[j] if j < len(ells) else [], polys[j] if j < len(polys) else [])
                if ov is not None and i >= start and ov.apply(yf, i):
                    changed = True
                cur_ = (yf.tobytes() if changed else buf) if i >= start else None
                tm["paint"] += time.time() - _t
                if i >= start:
                    _t = time.time()
                    while st["expect"] < i:
                        put(data if data is not None else cur_)
                    put(cur_)
                    tm["write"] += time.time() - _t
                    data = cur_
            dec.close()
            if data is None:
                raise RuntimeError(f"{start}번 프레임부터 영상을 읽지 못했어요")
            while st["expect"] < start + cnt:
                put(data)
        q.put((0, sum(made.values()), made, tm, None))
    except Exception:
        q.put((0, 0, {}, {}, traceback.format_exc()[-800:]))


# 덮기 방식: 원본은 그래픽카드로 풀고 → 덮기는 ffmpeg가 CPU에서(블러 범위만) → 그래픽카드로 압축 ("cpu").
# 덮기까지 그래픽카드에서 하는 방식들은 태준님 PC(RTX 4060, 드라이버 621)에서 필터·압축기가 받아 주지 않아서 기본은 끔
# (MOSAIC_OVL_GPU=1 이면 앞에서부터 시도). 실측: 4K60 H.264 저장 13.4장/초(예전) → 50.7장/초("cpu")
OVL_MODES = ("g_yuv", "g_nv12", "g_dl", "cpu") if os.environ.get("MOSAIC_OVL_GPU") == "1" else ("cpu",)
OVL_NAMES = {"g_yuv": "그래픽카드 덮기", "g_nv12": "그래픽카드 덮기(nv12)", "g_dl": "그래픽카드 덮기 + 내려받아 압축", "cpu": "CPU 덮기"}


def _ovl_cmd(src, ps, pc, mi, W, H, box, mode, path):
    """원본을 그래픽카드로 풀어 그대로 압축하면서, 블러 덮개(작은 범위 yuva 그림)만 생성기에서 받아 덮는 ffmpeg 명령.
    mode: g_yuv / g_nv12 = 풀기→덮기→압축 전부 그래픽카드 안에서 (4K 프레임이 밖으로 안 나옴)
          g_dl = 그래픽카드에서 풀고 덮은 뒤 내려받아 압축기에 넘김
          cpu  = 원본을 CPU 쪽으로 내려 덮은 뒤 압축"""
    fr = mi["fps_str"]
    fps = float(Fraction(fr))
    table = mi.get("table")
    if table and ps < len(table):
        T0, ss = table[ps] - 0.5 / fps, max(0.0, table[ps] - table[0] - 1.0)
    else:
        T0, ss = mi["t0"] + (ps - 0.5) / fps, max(0.0, ps / fps - 1.0)
    hw = _hw_for(src)
    gpu = mode != "cpu"
    on_gpu = mode in ("g_yuv", "g_nv12")              # 압축기에 그래픽카드 프레임을 바로 넘김
    D = mi.get("D", 1)
    ofr = mi.get("ofr", fr)                            # 결과 초당 장수 (60fps 원본 → 30fps)
    oc = (pc + D - 1) // D                             # 이 조각에서 결과에 남는 장 수
    enc = list(mi["enc"])
    if on_gpu:
        i_ = 0
        while i_ < len(enc) - 1:                    # 그래픽카드 프레임을 바로 압축 (픽셀 형식 지정 빼기)
            if enc[i_] == "-pix_fmt":
                del enc[i_:i_ + 2]
            else:
                i_ += 1
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-copyts",
           *(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if gpu else (["-hwaccel", "cuda"] if hw else [])),
           *(["-ss", f"{ss:.6f}"] if ss > 0 else []), "-i", src]
    otb = "/".join(reversed(ofr.split("/"))) if "/" in ofr else f"1/{ofr}"
    # 시각은 정수로 (N/(30000/1001)/TB 같은 소수 계산은 가끔 1 모자라게 잘려서 덮개가 한 장씩 밀렸음)
    main = f"[0:v]trim=start={T0:.6f}" + (f",select=not(mod(n\\,{D}))" if D > 1 else "") + f",settb={otb},setpts=N"
    tail = {"g_yuv": "", "g_nv12": ",scale_cuda=format=nv12", "g_dl": ",hwdownload,format=yuv420p", "cpu": ""}[mode]
    if box is None:                                   # 이 조각엔 블러가 없음: 그대로 다시 압축만
        fc = main + ({"g_dl": ",hwdownload,format=nv12"}.get(mode, "")) + "[v]"
    else:
        x0, y0, x1, y1 = box
        cmd += ["-f", "rawvideo", "-pix_fmt", "yuva420p", "-s", f"{x1 - x0}x{y1 - y0}", "-r", ofr, "-i", "-"]
        if gpu:
            fc = (main + ",scale_cuda=format=yuv420p[m];[1:v]settb=" + otb + ",setpts=N,hwupload_cuda[o];"
                  f"[m][o]overlay_cuda=x={x0}:y={y0}{tail}[v]")
        else:
            fc = (main + ",format=yuv420p[m];[1:v]settb=" + otb + ",setpts=N[o];"
                  f"[m][o]overlay=x={x0}:y={y0}:format=yuv420:alpha=straight:eof_action=repeat[v]")
    ofs = 10 + float(ps / Fraction(fr))
    cont = ["-output_ts_offset", f"{ofs:.9f}", "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts"] if path.endswith(".ts") else ["-f", "nut"]
    enc, vf = media.split_vf(enc)                     # 인터레이스 원본: setfield는 그래프 끝에 (-vf와 -filter_complex 동시 사용 불가)
    if vf:
        fc = fc[:-3] + "[vpre];[vpre]" + vf + "[v]" if fc.endswith("[v]") else fc
    cmd += ["-filter_complex", fc, "-map", "[v]", "-frames:v", str(oc), "-fps_mode", "passthrough", *enc, *cont, path + ".tmp"]
    return cmd


def _ovl_paint_worker(src, parts, count, W, H, fps, params, mi, gpu, counter, q):
    """새 저장 방식: 원본 4K는 ffmpeg(그래픽카드)가 풀어 바로 압축하고, 생성기는 작게 풀어 블러 덮개만 계산해 넘김.
    parts: [(조각번호, 조각시작, 조각길이, 파일, 블러들, 윤곽들, 블러앞여유)] — 블러들/윤곽들은 (조각시작-여유)부터"""
    _low_priority()
    try:
        import cover2
        import numpy as np
        ana = params.get("_ana")
        for k, v in params.items():
            if not k.startswith("_"):
                (k in cover2.FIXED) or setattr(cover2, k, v)
        sc = min(1.0, 960.0 / W)                      # 블러 재료를 계산할 작은 크기 (4K → 960x540)
        Wl, Hl = max(2, int(round(W * sc / 2)) * 2), max(2, int(round(H * sc / 2)) * 2)
        sx_, sy_ = Wl / W, Hl / H
        fszl = Wl * Hl * 3 // 2
        if _hw_for(src):
            vf_l, extra = f"scale_cuda={Wl}:{Hl}:interp_algo=lanczos,hwdownload,format=nv12", True
        else:
            vf_l, extra = f"scale={Wl}:{Hl}:flags=area", False
        made, tm = {}, {"read": 0.0, "paint": 0.0, "write": 0.0}
        modes = list(OVL_MODES if gpu else ("cpu",))     # 되는 방식이 나올 때까지 앞에서부터
        D = mi.get("D", 1)                               # 결과는 D장에 한 장만 (60fps → 30fps)

        def scale_e(e):
            c = [e[0][0] * sx_, e[0][1] * sy_]
            A = np.asarray(e[1], float)
            S = np.diag([1 / sx_, 1 / sy_])
            return (c, (S @ A @ S).tolist(), *e[2:])

        for idx, ps, pc, path, ells, polys, w0 in parts:
            # 이 조각에서 블러가 닿는 전체 범위 (원본 크기, 짝수로)
            xs, ys = [], []
            for k in range(ps - w0, ps - w0 + pc):
                for e in (ells[k] if k < len(ells) else []):
                    a, b_, c, d = cover2.ell_reach(e, H=H)
                    xs += [a, c]; ys += [b_, d]
            box = None
            if xs:
                x0, y0 = max(0, int(min(xs)) // 2 * 2), max(0, int(min(ys)) // 2 * 2)
                x1, y1 = min(W, (int(max(xs)) + 2) // 2 * 2), min(H, (int(max(ys)) + 2) // 2 * 2)
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    box = (x0, y0, x1, y1)
            while True:
                use_mode = modes[0]
                cmd = _ovl_cmd(src, ps, pc, mi, W, H, box, use_mode, path)
                enc = subprocess.Popen(cmd, stdin=subprocess.PIPE if box else subprocess.DEVNULL, stderr=subprocess.PIPE)
                err = []
                threading.Thread(target=lambda e_=enc: err.append(e_.stderr.read()), daemon=True).start()
                broken = False
                if box:
                    bw, bh = box[2] - box[0], box[3] - box[1]
                    lx0, ly0 = int(box[0] * sx_) // 2 * 2, int(box[1] * sy_) // 2 * 2
                    lx1, ly1 = min(Wl, -(-int(box[2] * sx_ + 1) // 2) * 2), min(Hl, -(-int(box[3] * sy_ + 1) // 2) * 2)
                    pbuf = np.zeros(bw * bh * 5 // 2, np.uint8)  # 덮개 한 장 (Y, U, V, 투명도) — 블러가 닿는 곳만 매번 고쳐 씀
                    pY = pbuf[:bw * bh].reshape(bh, bw)
                    pU = pbuf[bw * bh:bw * bh * 5 // 4].reshape(bh // 2, bw // 2)
                    pV = pbuf[bw * bh * 5 // 4:bw * bh * 3 // 2].reshape(bh // 2, bw // 2)
                    pA = pbuf[bw * bh * 3 // 2:].reshape(bh, bw)
                    dirty_r = None                              # 지난 장에 그린 범위 (다음 장 전에 지움)
                    ovc = {k_: np.zeros(sh_, np.float32) for k_, sh_ in (("Y", (Hl, Wl)), ("A", (Hl, Wl)), ("U", (Hl // 2, Wl // 2)),
                                                                        ("V", (Hl // 2, Wl // 2)), ("Ac", (Hl // 2, Wl // 2)), ("Ac2", (Hl // 2, Wl // 2)))}
                    if ana:                                     # 블러 재료는 1080p 분석용 사본에서 (4K 원본을 한 번 더 풀지 않음)
                        dec = Dec(ana[0], w0, ps + pc - w0, Wl, Hl, fps, "yuv420p", fszl, t0=0.0, table=None,
                                  vf=f"scale={Wl}:{Hl}:flags=area")
                    else:
                        dec = Dec(src, w0, ps + pc - w0, Wl, Hl, fps, "yuv420p", fszl, t0=mi["t0"],
                                  table=mi.get("table"), vf=vf_l, hwout=extra)
                    P = cover2.Painter(px=sx_)
                    expect = ps

                    def send():
                        if expect % D == 0:                     # 결과에 남는 장의 덮개만 넘김
                            enc.stdin.write(memoryview(pbuf))
                        with counter.get_lock():
                            counter.value += 1

                    while expect < ps + pc:
                        _t = time.time()
                        got = dec.read()
                        tm["read"] += time.time() - _t
                        if got is None:
                            break
                        i, buf, _ = got
                        if i < expect and i >= ps:
                            continue
                        if i >= ps + pc:
                            break
                        if i >= ps and i % D:                    # 결과에서 빠지는 장은 덮개를 계산하지 않음
                            continue
                        _t = time.time()
                        j = i - w0
                        es = ells[j] if j < len(ells) else []
                        yf = media.YuvFrame(buf, "yuv420p", Wl, Hl, mi["matrix"], mi["range"])
                        live = bool(es) and i >= ps
                        if live:
                            for v_ in ovc.values():
                                v_.fill(0)
                            yf.ovl = ovc
                        P.paint_yuv(yf, [scale_e(e) for e in es],
                                    [(np.asarray(p_, float) * (sx_, sy_)).tolist() for p_ in (polys[j] if j < len(polys) else []) if p_ is not None and len(p_) >= 3])
                        tm["paint"] += time.time() - _t
                        if i < ps:
                            continue
                        _t = time.time()
                        try:
                            while expect < i:                   # 빠진 장은 앞 덮개 그대로
                                send(); expect += 1
                        except (BrokenPipeError, OSError):
                            broken = True
                            break
                        tm["write"] += time.time() - _t
                        _t = time.time()
                        if dirty_r is not None:                 # 지난 장 덮개 지우기
                            a0, b0, a1, b1 = dirty_r
                            pY[b0:b1, a0:a1] = 0; pA[b0:b1, a0:a1] = 0
                            pU[b0 // 2:b1 // 2, a0 // 2:a1 // 2] = 0; pV[b0 // 2:b1 // 2, a0 // 2:a1 // 2] = 0
                            dirty_r = None
                        if live:
                            nz = cv2.findNonZero((ovc["A"] > 1e-4).astype(np.uint8))
                            if nz is not None:
                                rx, ry, rw, rh = cv2.boundingRect(nz)
                                # 작은 크기에서 블러가 닿은 범위 (짝수로) → 원본 크기 덮개 안의 자리
                                l0, t0_ = max(0, rx - 2) // 2 * 2, max(0, ry - 2) // 2 * 2
                                l1, t1 = min(Wl, (rx + rw + 3) // 2 * 2), min(Hl, (ry + rh + 3) // 2 * 2)
                                F0 = (int(round(l0 / sx_)) // 2 * 2, int(round(t0_ / sy_)) // 2 * 2)
                                F1 = (min(W, int(round(l1 / sx_)) // 2 * 2), min(H, int(round(t1 / sy_)) // 2 * 2))
                                # 덮개 범위(box)와 겹치는 부분만
                                a0, b0 = max(F0[0], box[0]), max(F0[1], box[1])
                                a1, b1 = min(F1[0], box[2]), min(F1[1], box[3])
                                if a1 - a0 >= 2 and b1 - b0 >= 2:
                                    Ay = ovc["A"][t0_:t1, l0:l1]
                                    Yc = ovc["Y"][t0_:t1, l0:l1] / np.maximum(Ay, 1e-3)
                                    Ac = ovc["Ac"][t0_ // 2:t1 // 2, l0 // 2:l1 // 2]
                                    Uc = ovc["U"][t0_ // 2:t1 // 2, l0 // 2:l1 // 2] / np.maximum(Ac, 1e-3)
                                    Vc = ovc["V"][t0_ // 2:t1 // 2, l0 // 2:l1 // 2] / np.maximum(Ac, 1e-3)
                                    q8 = lambda x: np.clip(x + 0.5, 0, 255).astype(np.uint8)
                                    fw, fh = F1[0] - F0[0], F1[1] - F0[1]
                                    # 작은 크기에서 진짜 색으로 바꾼 뒤 원본 크기로 (8비트로 키워서 빠르게)
                                    Yf = cv2.resize(q8(Yc), (fw, fh), interpolation=cv2.INTER_LINEAR)
                                    Af = cv2.resize(q8(np.clip(Ay, 0, 1) * 255), (fw, fh), interpolation=cv2.INTER_LINEAR)
                                    Uf = cv2.resize(q8(Uc), (fw // 2, fh // 2), interpolation=cv2.INTER_LINEAR)
                                    Vf = cv2.resize(q8(Vc), (fw // 2, fh // 2), interpolation=cv2.INTER_LINEAR)
                                    ox, oy = a0 - F0[0], b0 - F0[1]
                                    px0, py0 = a0 - box[0], b0 - box[1]
                                    pY[py0:py0 + (b1 - b0), px0:px0 + (a1 - a0)] = Yf[oy:oy + (b1 - b0), ox:ox + (a1 - a0)]
                                    pA[py0:py0 + (b1 - b0), px0:px0 + (a1 - a0)] = Af[oy:oy + (b1 - b0), ox:ox + (a1 - a0)]
                                    pU[py0 // 2:(py0 + b1 - b0) // 2, px0 // 2:(px0 + a1 - a0) // 2] = Uf[oy // 2:(oy + b1 - b0) // 2, ox // 2:(ox + a1 - a0) // 2]
                                    pV[py0 // 2:(py0 + b1 - b0) // 2, px0 // 2:(px0 + a1 - a0) // 2] = Vf[oy // 2:(oy + b1 - b0) // 2, ox // 2:(ox + a1 - a0) // 2]
                                    dirty_r = (px0, py0, px0 + (a1 - a0), py0 + (b1 - b0))
                        tm["paint"] += time.time() - _t
                        _t = time.time()
                        try:
                            send(); expect += 1
                        except (BrokenPipeError, OSError):
                            broken = True
                            break
                        tm["write"] += time.time() - _t
                    dec.close()
                    try:
                        while not broken and expect < ps + pc:
                            send(); expect += 1
                        enc.stdin.close()
                    except (BrokenPipeError, OSError):
                        broken = True
                rc = enc.wait()
                time.sleep(0.05)
                e_txt = (err[0] if err else b"").decode("utf-8", "ignore")
                ok_ = rc == 0 and not broken and os.path.exists(path + ".tmp") and _count_frames(path + ".tmp") == (pc + D - 1) // D
                if ok_:
                    os.replace(path + ".tmp", path)
                    made[idx] = pc
                    if not box:
                        with counter.get_lock():
                            counter.value += pc
                    break
                try:
                    os.remove(path + ".tmp")
                except Exception:
                    pass
                if len(modes) > 1:                    # 이 방식이 안 되면 다음 방식으로 (이 일꾼은 앞으로도 다음 방식으로)
                    print(f"  저장 방식 '{OVL_NAMES[use_mode]}' 안 됨 → '{OVL_NAMES[modes[1]]}'로:", e_txt.strip()[-600:], flush=True)
                    modes.pop(0)
                    with counter.get_lock():
                        counter.value -= min(counter.value, pc)
                    continue
                # 이 조각만 안 됨 (예: 영상 끝 장수가 안 맞음) → 이 조각은 건너뛰고 다음 조각 계속. 빠진 조각은 끝나고 예전 방식으로 만듦
                print(f"  조각 {idx}은 새 방식으로 못 만들어서 예전 방식으로 만들게요:", e_txt.strip()[-300:], flush=True)
                with counter.get_lock():
                    counter.value -= min(counter.value, pc)
                break
        tm["mode"] = modes[0]
        q.put((0, sum(made.values()), made, tm, None))
    except Exception:
        q.put((0, 0, {}, {}, traceback.format_exc()[-800:]))


def _run_parallel(job, K, n, make_args, target, label, p0=50, p1=99):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k_] = "1"                                # 일꾼(새 프로그램)들이 계산 도구를 CPU 하나로만 쓰게
    counters = [ctx.Value("i", 0) for _ in range(K)]      # 일꾼마다 따로 셈 (남은 시간을 일꾼별 속도로 계산하려고)
    q = ctx.Queue()
    procs, sizes = [], []
    for k in range(K):
        args = make_args(k)
        sizes.append(args[2])                               # 이 일꾼이 맡은 프레임 수 (src, start, count, ...)
        p = ctx.Process(target=target, args=args + (counters[k], q), daemon=True)
        p.start()
        procs.append(p)
    t0, results = time.time(), []
    first = [None] * K                                     # 일꾼마다 실제로 프레임을 내기 시작한 때 (준비 시간은 빼고 속도를 잼)
    hist = []                                              # (시각, 끝낸 프레임 수) 최근 1분
    while len(results) < K:
        try:
            results.append(q.get(timeout=1))
        except Exception:
            pass
        dn = [c.value for c in counters]
        i = sum(dn)
        now = time.time()
        el = now - t0
        for k, d in enumerate(dn):
            if d and first[k] is None:
                first[k] = (now, d)
        # 최근 1분 동안의 실제 속도로 계산 (처음 속도로 재면 일꾼들이 막 시작하는 느린 구간 때문에 3배 넘게 부풀려졌음: 42분 표시 → 실제 12분)
        hist.append((now, i))
        while len(hist) > 2 and now - hist[0][0] > 60:
            hist.pop(0)
        (ta, ia) = hist[0]
        left = None
        if i >= n:
            left = 0
        elif now - ta >= 10 and i - ia >= 10:
            rate = (i - ia) / (now - ta)
            left = (n - i) / rate
            slow = [(sz - d) * (now - first[k][0]) / max(1, d - first[k][1]) for k, (sz, d) in enumerate(zip(sizes, dn))
                    if d < sz and first[k] is not None and d - first[k][1] >= 10]
            if slow and len(slow) <= 2:                    # 끝 무렵 일꾼 한두 개만 남으면 그 일꾼 기준
                left = max(left, min(slow))
        job["msg"] = f"{label} {i}/{n} 프레임 · CPU {K}개 동시 처리 · " + \
            ("이 단계 남은 시간 계산 중" if left is None else f"이 단계 남은 시간 약 {fmt_sec(left)}")
        job["pct"] = p0 + int(i * (p1 - p0) / max(n, 1))
        if not any(p.is_alive() for p in procs) and q.empty() and len(results) < K:
            raise RuntimeError(label + " 작업 일부가 비정상 종료됐어요")
    for p in procs:
        p.join()
    errs = [r[-1] for r in results if r[-1]]
    if errs:
        raise RuntimeError(errs[0])
    return results


def render(src, boxes_json, dst, job, n, times=None, save=True):
    import cover2, pickle
    times = times if times is not None else {}
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    allp = os.path.join(os.path.dirname(boxes_json), "boxes_all.json")
    if os.path.exists(allp):
        all_boxes = json.load(open(allp))
    else:
        one = json.load(open(boxes_json))
        all_boxes = {k: ([v + [1.0, None]] if v else []) for k, v in one.items()}
    per = cover2.build_tracks(all_boxes, n, W, H)
    ep = os.path.join(os.path.dirname(boxes_json), "exposures.json")
    ex = None
    if os.path.exists(ep):
        try:
            ed = json.load(open(ep))
            ex = [ed.get(str(i), {"must": [], "faces": []}) for i in range(n)]
        except Exception:
            ex = None
    sc = _scan_scale(W, H) if cover2.FAST_SCAN else 1.0
    K = _mem_workers(_cpu_workers(n, 12), int(W / sc), int(H / sc))   # 훑기는 CPU 계산만 하는 단계라 일꾼을 12개까지 (낮은 우선순위라 다른 일은 계속 됨)
    params = {k: getattr(cover2, k) for k in ("SCALE", "BLUR_FRAC", "FEATHER_W", "FEATHER_PX", "HAIR", "HAIR_REACH", "FAST_SCAN", "FAST_SAVE")}
    d = os.path.dirname(dst)
    sparams = dict(params, _ana=_ana_info(d, n))

    # 1단계: 훑기 (덮을 곳 모으기)
    t0 = time.time()
    t0v = media.probe(src)
    table = _load_table(os.path.dirname(boxes_json))
    while True:
        bounds = [round(n * k / K) for k in range(K + 1)]
        wb = lambda k: max(0, bounds[k] - WARMUP)
        scans = [os.path.join(d, f"scan{k:02d}.pkl") for k in range(K)]
        try:
            _run_parallel(job, K, n, lambda k: (src, bounds[k], bounds[k + 1] - bounds[k], W, H, fps, t0v, table, per[wb(k):bounds[k + 1]], (ex[wb(k):bounds[k + 1]] if ex else None), sparams, scans[k]),
                          _scan_worker, "1/3 덮을 곳 훑는 중", 50, 75)
            break
        except RuntimeError as e:
            if not _is_mem_err(e) or K <= 1:
                raise
            K = max(1, K // 2)                             # 메모리가 모자라면 동시에 하는 수를 반으로 줄여 이 단계만 다시
            job["msg"] = f"메모리가 모자라서 CPU {K}개로 줄여 다시 훑는 중"
    info = []
    for sp in scans:
        info += pickle.load(open(sp, "rb"))
        os.remove(sp)
    info += [None] * (n - len(info))
    times["scan"] = round(time.time() - t0, 1)

    # 2단계: 계획 (키프레임)
    job["msg"] = "2/3 장면별 블러 크기·위치 정하는 중"
    t0 = time.time()
    engine = "v1"
    try:                                               # 새 포그 계획(1221): 위치·크기를 포그 하나 통째로 보고 한 번에. 안 되면 예전 방식
        ells, leak, segtab = cover2.plan_v2(per, info, n, W, H)
        engine = cover2.PLAN_ENGINE
    except Exception:
        traceback.print_exc()
        ells, leak, segtab = cover2.plan(per, info, n, W, H)
    times["plan"] = round(time.time() - t0, 1)
    times["engine"] = engine
    polys = [[e[2] for e in per[i]] for i in range(n)]
    try:                                               # 블러 계획 기록 (구간·위치 확인용, 나중에 편집 프로그램으로 넘길 때도 씀)
        json.dump(ells, open(os.path.join(d, "blur_plan.json"), "w"))
    except Exception:
        pass

    # 검수 화면에서 다시 쓸 수 있게 저장
    params_save = {k: getattr(cover2, k) for k in ("SCALE", "BLUR_FRAC", "FEATHER_W", "FEATHER_PX", "HAIR", "HAIR_REACH", "FEATHER_MAX", "FILL_KEEP", "FAST_SAVE", "BLUR_PX", "FEATHER_IN", "FEATHER_EXP", "POLY_KEEP")}
    try:
        json.dump(segtab, open(os.path.join(d, "segments.json"), "w"))
        json.dump(polys, open(os.path.join(d, "polys.json"), "w"), separators=(",", ":"))
        json.dump({"src": src, "W": W, "H": H, "fps": fps, "n": n, "out": os.path.basename(dst), "params": params_save, "engine": engine},
                  open(os.path.join(d, "review.json"), "w"), ensure_ascii=False)
    except Exception:
        traceback.print_exc()

    # 3단계: 그리기 + 저장 (컷 편집 먼저 한 작업은 건너뜀 — 검수 뒤 수정본으로 한 번에)
    if save:
        results, KP = paint_save(src, ells, polys, dst, job, n, W, H, fps, params, times=times)
        frames_done = sum(r[1] for r in results)
    else:
        KP, frames_done = 0, n
    miss = sum(1 for k in range(n) if not all_boxes.get(str(k)))
    covered = sum(1 for e in ells if e)
    return {"frames": frames_done, "missing": miss, "covered": covered, "leak": len(leak),
            "leak_times": [round(x / fps, 2) for x in leak[:30]], "fps": fps, "workers": KP, "times": times,
            "out_fmt": times.get("out_fmt", ""), "out_name": os.path.basename(times.get("out_path", dst))}


def _load_table(d):
    """위치 찾기 단계에서 기록한 프레임별 시간표 (없으면 None: 예전 작업)"""
    try:
        return json.load(open(os.path.join(d, "pts.json")))
    except Exception:
        return None


INTRA_CODECS = ("prores", "dnxhd")    # 장면마다 따로 저장되는 형식 (아무 장면에서나 잘라 그대로 복사해도 됨)


def _count_frames(p):
    """영상 장수 (풀지 않고 묶음 수만 셈)"""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-v", "error", "-i", p, "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"],
                       capture_output=True, text=True)
    return sum(1 for l in r.stdout.splitlines() if l and not l.startswith("#")) if r.returncode == 0 else -1


def _copy_part(src, s, c, table, fps, out, tag=None):
    """원본의 s번째 장면부터 c장을 다시 압축하지 않고 그대로 복사해 조각 파일로. 장수가 정확히 맞을 때만 True"""
    t = (table[s] - table[0]) if table and s < len(table) else s / fps
    try:
        r = subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
                            *(["-ss", f"{t + 0.25 / fps:.6f}"] if s > 0 else []), "-i", src,
                            "-map", "0:v:0", "-frames:v", str(c), "-c", "copy", *(["-tag:v", tag] if tag else []), "-f", "nut", out],
                           capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "ignore")[-200:])
        got = _count_frames(out)                           # 복사한 장수 세기 (풀지 않고 세기만)
        if got == c:
            return True
        raise RuntimeError(f"장수가 안 맞음 ({got} / {c})")
    except Exception as e:
        print("원본 그대로 복사 실패 → 다시 압축:", e, flush=True)
        try:
            os.remove(out)
        except OSError:
            pass
        return False


STREAM_MUX = os.environ.get("MOSAIC_STREAM_MUX", "1") != "0"
OVL_SAVE = os.environ.get("MOSAIC_OVL_SAVE", "1") != "0"     # 새 저장 방식 (끄려면 환경 변수 0)


class _StreamMux:
    """조각이 만들어지는 대로 순서대로 최종 파일(원본 소리 포함)에 이어 붙임. 블러 그리기와 동시에 진행돼서
    마지막에 '조각 이어 붙이기'를 따로 오래 기다리지 않음 (4K 20분: 14분 → 마지막 조각 몇 개 분량)"""

    def __init__(self, paths, src, info, out):
        self.paths, self.out, self.abort = paths, out, False
        self.ferr, self.perr, self.at = b"", "", -1       # ffmpeg가 남긴 말 / 생성기 쪽 오류 / 몇 번째 조각에서
        self.p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "mpegts", "-i", "pipe:0", "-i", src,
                                   "-map", "0:v", "-map", "1:a?", "-c", "copy", *media.mux_args(info, out), out],
                                  stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=lambda: setattr(self, "ferr", self.p.stderr.read()), daemon=True).start()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.ok = False
        self.t.start()

    @staticmethod
    def _open(p):
        """방금 다 만든 조각 열기. 백신 프로그램이 새 파일을 검사하느라 잠깐 잠가 두는 경우가 있어서 잠시 기다렸다 다시 (최대 2분)"""
        t0 = time.time()
        while True:
            try:
                return open(p, "rb")
            except OSError:
                if time.time() - t0 > 120:
                    raise
                time.sleep(0.5)

    def _run(self):
        try:
            for i, p in enumerate(self.paths):
                self.at = i
                while not os.path.exists(p):
                    if self.abort:
                        raise RuntimeError("멈춤")
                    if self.p.poll() is not None:
                        raise RuntimeError(f"이어 붙이는 프로그램이 먼저 끝남 (코드 {self.p.returncode})")
                    time.sleep(0.3)
                with self._open(p) as f:
                    while True:
                        b = f.read(8 << 20)              # 크게 읽어서 하드디스크가 덜 왔다 갔다 하게
                        if not b:
                            break
                        self.p.stdin.write(b)
            self.at = len(self.paths)
            self.p.stdin.close()
            rc = self.p.wait()
            self.ok = rc == 0
            if not self.ok:
                self.perr = f"이어 붙이는 프로그램 끝 코드 {rc}"
        except Exception as e:
            self.perr = f"{type(e).__name__}: {e}"
            try:
                self.p.kill()
            except Exception:
                pass

    def stop(self):
        self.abort = True
        try:
            self.p.kill()
        except Exception:
            pass

    def finish(self):
        self.t.join()
        try:
            self.p.wait(timeout=600)
        except Exception:
            pass
        time.sleep(0.5)                                   # ffmpeg가 남긴 말을 다 읽을 때까지
        if not self.ok:
            try:
                os.remove(self.out)
            except Exception:
                pass
        msg = f"{len(self.paths)}조각 중 {self.at + 1}번째에서 · {self.perr} · ffmpeg: " + (self.ferr or b"").decode("utf-8", "ignore")[-600:]
        return self.ok, msg


def paint_save(src, ells, polys, dst, job, n, W, H, fps, params, p0=77, p1=99, times=None, subs=None):
    """계획된 블러대로 그려서 원본과 같은 형식으로 저장 (CPU 여러 개로 나눠서) → 원본 소리 트랙 그대로 붙여 하나로.
    실제로 저장한 파일 경로를 times["out_path"]에 남김"""
    times = times if times is not None else {}
    t0 = time.time()
    info, fmt, enc, desc, genc, D, ofr = _save_enc(src)
    mi = {"compose": fmt, "enc": enc, "inp": media.input_args(info), "fps_str": info["fps_str"], "matrix": info["matrix"],
          "range": info["range"], "t0": info.get("t0", 0.0), "table": _load_table(os.path.dirname(dst)), "D": D, "ofr": ofr}
    if D > 1:
        desc += f" · 초당 {float(Fraction(ofr)):.2f}장으로 저장 (원본 {float(Fraction(info['fps_str'])):.2f}장)"
    times["out_fmt"] = desc
    d = os.path.dirname(dst)
    pd = os.path.join(d, "parts")
    os.makedirs(pd, exist_ok=True)
    bounds = [(s_, min(PART, n - s_)) for s_ in range(0, n, PART)]
    base = os.path.splitext(_final_path(d, dst))[0]          # 결과 영상은 정해 둔 저장 폴더로 (조각은 작업 폴더)
    out_main = base + media.out_ext(info)
    # H.264/H.265 를 MP4·MOV 로 저장할 때: 조각이 만들어지는 대로 바로바로 최종 파일에 이어 붙임 (마지막에 따로 기다리지 않게)
    stream = STREAM_MUX and (info.get("codec") or "").lower() in ("h264", "hevc") and any(e in enc for e in ("h264_nvenc", "hevc_nvenc", "libx264", "libx265", "h264", "hevc")) \
        and os.path.splitext(out_main)[1].lower() in (".mp4", ".m4v", ".mov")
    paths = [os.path.join(pd, f"part{k:05d}" + (".ts" if stream else ".nut")) for k in range(len(bounds))]
    pk = {k: params.get(k) for k in ("SCALE", "BLUR_FRAC", "FEATHER_W", "FEATHER_PX", "HAIR", "HAIR_REACH")}   # 그리기에 쓰는 설정 (처음 만들 때와 수정본에서 같은 것만)
    import cover2
    sig = json.dumps([re.sub(r" \(.*\)$", "", desc), enc, pk, W, H, n, PART, WARMUP, cover2.BLUR_V2, getattr(cover2, 'BLUR_V3', False), cover2.FEATHER_W, getattr(cover2, "FEATHER_PX", 0), stream, D], default=str)   # 블러 방식이 바뀌면 예전 조각을 다시 쓰지 않음

    def _j(o):
        return o.tolist() if hasattr(o, "tolist") else str(o)

    def phash(k):                                       # 이 조각에 들어가는 블러(앞 준비 구간 포함)가 같으면 같은 값
        s_, c_ = bounds[k]
        w0 = max(0, s_ - WARMUP)
        cs = [c for c in (subs or {}).get("cues", []) if c["end"] * fps >= s_ - 1 and c["start"] * fps <= s_ + c_ + 1]   # 이 조각에 걸친 자막
        return hashlib.md5(json.dumps([sig, ells[w0:s_ + c_], polys[w0:s_ + c_], cs, (subs or {}).get("style") if cs else None],
                                      default=_j).encode()).hexdigest()
    man_p = os.path.join(pd, "parts.json")
    try:
        old = json.load(open(man_p))
    except Exception:
        old = {}
    hs = [phash(k) for k in range(len(bounds))]
    dirty = [k for k in range(len(bounds)) if old.get(str(k)) != hs[k] or not os.path.exists(paths[k])]
    try:
        os.remove(man_p)                                 # 만드는 도중에 멈추면 다음에 다 다시 확인하게
    except Exception:
        pass
    for k in dirty:                                    # 다시 만들 조각의 예전 파일은 지움 (중간에 멈췄다 다시 할 때 헷갈리지 않게)
        try:
            os.remove(paths[k])
        except FileNotFoundError:
            pass
    times["parts"] = len(bounds)
    times["reused"] = len(bounds) - len(dirty)
    if params.get("FAST_SAVE") and (info.get("codec") or "").lower() in INTRA_CODECS and dirty and D == 1:   # 장수를 줄일 땐 그대로 복사가 안 됨
        # 블러 없는 조각은 다시 압축하지 않고 원본을 그대로 복사 (장면마다 따로 저장되는 형식만: 잘라도 화질·장면이 그대로)
        cues = (subs or {}).get("cues", [])
        def blank(k):
            s_, c_ = bounds[k]
            if any(ells[i] for i in range(s_, min(n, s_ + c_))):
                return False
            return not any(c["end"] * fps >= s_ - 1 and c["start"] * fps <= s_ + c_ + 1 for c in cues)
        cand = [k for k in dirty if blank(k)]
        copied = []
        for j, k in enumerate(cand):
            job["msg"] = f"블러 없는 구간은 원본 그대로 복사 중 {j + 1}/{len(cand)}"
            if _copy_part(src, *bounds[k], mi["table"], fps, paths[k],
                          "AVdn" if (info.get("codec") or "").lower() == "dnxhd" else None):   # MXF 의 DNxHD 는 이름표가 비어 있어서 붙여 줌
                copied.append(k)
        dirty = [k for k in dirty if k not in copied]
        times["copied"] = len(copied)
    total = sum(bounds[k][1] for k in dirty)
    K = max(1, min(_mem_workers(_cpu_workers(total), W, H), len(dirty), 6 if genc else 99))   # 그래픽카드 압축은 동시에 쓸 수 있는 개수가 정해져 있어서 6개까지
    KP = K
    groups, acc, w = [[] for _ in range(K)], 0, 0      # 다시 만들 조각을 일꾼마다 비슷한 양으로 (순서대로 이어지게)
    for k in dirty:
        if acc >= total * (w + 1) / K and w < K - 1:
            w += 1
        groups[w].append(k)
        acc += bounds[k][1]

    def runs_of(g):
        rs = []
        for k in g:
            if rs and rs[-1][-1] == k - 1:
                rs[-1].append(k)
            else:
                rs.append([k])
        out = []
        for r_ in rs:
            s_ = bounds[r_[0]][0]
            c_ = sum(bounds[k][1] for k in r_)
            w0 = max(0, s_ - WARMUP)
            out.append((s_, c_, ells[w0:s_ + c_], polys[w0:s_ + c_], [(k, *bounds[k], paths[k]) for k in r_]))
        return out
    sm = None
    if stream:
        sm = _StreamMux(paths, src, info, out_main)
    if dirty:
        label = "블러 그리고 저장 중" + (f" (고친 곳만 다시: {len(dirty)}/{len(bounds)}조각)" if times["reused"] else f" (원본과 같은 형식: {desc})")
        # 새 저장 방식: 원본은 ffmpeg가 (가능하면 그래픽카드 안에서) 풀어 바로 압축, 생성기는 작게 풀어 블러 덮개만 계산
        # (4K 프레임 한 장 12MB를 생성기로 들였다 내보내던 왕복이 없어짐). 안 되면 아래 예전 방식으로 이어서
        ovl_ok = OVL_SAVE and stream and fmt == "yuv420p" and not (subs and subs.get("cues"))
        if ovl_ok:
            gpu_ovl = bool(genc) and _hw_for(src)
            Ko = max(1, min(4 if gpu_ovl else K, len(dirty)))
            groups_o = [dirty[w_::Ko] for w_ in range(Ko)]

            def parts_of(g):
                out = []
                for k in g:
                    s_, c_ = bounds[k]
                    w0 = max(0, s_ - WARMUP)
                    out.append((k, s_, c_, paths[k], ells[w0:s_ + c_], polys[w0:s_ + c_], w0))
                return out
            try:
                rs_ = _run_parallel(job, Ko, total, lambda k: (src, parts_of(groups_o[k]), sum(bounds[i][1] for i in groups_o[k]), W, H, fps, dict(params, _ana=_ana_info(d, n)), mi, gpu_ovl),
                                    _ovl_paint_worker, label, p0, p1)
                tms = [r[3] for r in rs_ if len(r) > 4 and r[3]]
                used = sorted({x.get("mode") for x in tms if x.get("mode")}, key=OVL_MODES.index)
                times["save_mode"] = "새 방식 · " + (" / ".join(OVL_NAMES[m] for m in used) if used else "?")
                print("  저장 방식:", times["save_mode"], flush=True)
                if tms:
                    times["paint_parts"] = {k: round(sum(x[k] for x in tms) / len(tms), 1) for k in ("read", "paint", "write")}
                    print("  저장 단계 시간 나눔 (일꾼 평균 초):", times["paint_parts"], flush=True)
            except RuntimeError as e:
                print("  새 저장 방식 실패 → 예전 방식으로 이어서:", str(e)[-500:], flush=True)
                times["save_mode"] = "예전 방식 (새 방식 실패: " + str(e)[-200:] + ")"
            dirty = [k for k in dirty if not os.path.exists(paths[k])]
            total = sum(bounds[k][1] for k in dirty)
        while dirty:
            K = max(1, min(K, len(dirty)))
            groups, acc, w = [[] for _ in range(K)], 0, 0
            for k in dirty:
                if acc >= total * (w + 1) / K and w < K - 1:
                    w += 1
                groups[w].append(k)
                acc += bounds[k][1]
            if stream:                                  # 바로 이어 붙이려면 앞 조각부터 차례로 끝나야 함 → 일꾼마다 번갈아 맡음
                groups = [dirty[w_::K] for w_ in range(K)]
            try:
                rs_ = _run_parallel(job, K, total, lambda k: (src, runs_of(groups[k]), sum(bounds[i][1] for i in groups[k]), W, H, fps, params, mi, subs),
                                    _paint_worker, label, p0, p1)
                tms = [r[3] for r in rs_ if len(r) > 4 and r[3]]
                if tms:                                     # 일꾼 평균: 영상 풀기·블러 그리기·압축에 넘기기(압축이 밀리면 여기서 기다림) 각각 몇 초
                    times["paint_parts"] = {k: round(sum(x[k] for x in tms) / len(tms), 1) for k in ("read", "paint", "write")}
                    print("  저장 단계 시간 나눔 (일꾼 평균 초):", times["paint_parts"], flush=True)
                break
            except RuntimeError as e:
                if not _is_mem_err(e) or K <= 1:
                    if sm:
                        sm.stop()
                    raise
                K = max(1, K // 2)                         # 메모리가 모자라면 반으로 줄여 다시 (다 만든 조각은 그대로 씀)
                done_ = [k for k in dirty if os.path.exists(paths[k])]
                dirty = [k for k in dirty if k not in done_]
                total = sum(bounds[k][1] for k in dirty)
                KP = K
    json.dump({str(k): h for k, h in enumerate(hs)}, open(man_p, "w"))
    times["paint"] = round(time.time() - t0, 1)
    t0 = time.time()
    job["msg"] = "조각 이어 붙이고 원본 소리 트랙 붙이는 중"
    if sm:
        job["msg"] = "마지막 조각 이어 붙이는 중 (앞 조각들은 만들면서 이미 붙였어요)"
        ok_, err_ = sm.finish()
        if ok_:
            times["out_path"] = out_main
            _note_out(d, out_main)
            times["mux"] = round(time.time() - t0, 1)
            times["mux_stream"] = True
            return [(0, n)], KP
        print("  바로 이어 붙이기 실패 → 예전 방식으로 다시:", err_[-900:], flush=True)
        times["stream_fail"] = err_[-400:]
    lst = os.path.join(d, "parts.txt")
    fr = Fraction(info["fps_str"])
    with open(lst, "w", encoding="utf-8") as fp:      # 조각마다 길이를 적어 줌 → 이어 붙인 곳에서 시간이 1프레임씩 밀리지 않음
        for k, s_ in enumerate(paths):
            fp.write("file '" + s_.replace("\\", "/").replace("'", "'\\''") + "'\n")
            fp.write(f"duration {float(((bounds[k][1] + D - 1) // D) / Fraction(ofr)):.9f}\n")
    base = os.path.splitext(out_main)[0]                     # (위에서 정한 결과 저장 경로)
    tmpv = base + "_v.mov"
    tries = [(base + media.out_ext(info), False), (base + media.out_ext(info), True), (base + ".mov", False), (base + ".mkv", False)]
    err = ""
    for out, via in tries:
        if via:   # 바로 안 되면 영상만 먼저 이어 붙인 뒤 원본 형식으로 옮겨 담기 (H.264 MXF 등)
            r = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                                "-map", "0:v", "-c", "copy", tmpv], capture_output=True)
            vin = ["-i", tmpv]
        else:
            vin = ["-f", "concat", "-safe", "0", "-i", lst]
        r = _run_prog([ffmpeg_exe(), "-y", "-loglevel", "error", *vin, "-i", src,
                       "-map", "0:v", "-map", "1:a?", "-c", "copy",
                       *(["-r", ofr] if out.lower().endswith(".mxf") else []),   # 이어 붙인 영상의 초당 프레임을 MXF에 정확히 적음 (안 적으면 2배로 적혀 길이가 반이 됨)
                       *media.mux_args(info, out), out], float(n / fr), job, "조각 이어 붙이고 원본 소리 트랙 붙이는 중")
        if r.returncode == 0:
            break
        err = r.stderr.decode("utf-8", "ignore")[-400:]
        try:
            os.remove(out)
        except Exception:
            pass
    else:
        raise RuntimeError("영상 저장 실패: " + err)
    try:
        os.remove(tmpv)
    except Exception:
        pass
    if out != tries[0][0]:
        times["out_fmt"] = desc + f" (원본 파일 형식으로는 저장이 안 돼서 {os.path.splitext(out)[1]}로 저장: {err[-150:]})"
    times["out_path"] = out
    _note_out(d, out)
    times["mux"] = round(time.time() - t0, 1)
    try:
        os.remove(lst)
    except Exception:
        pass
    return [(0, n)], KP


def _run_prog(cmd, dur, job, label):
    """ffmpeg를 돌리면서 몇 % 했는지 화면 글자에 보여 줌 (멈춘 건지 하는 중인지 알 수 있게)"""
    cmd = cmd[:1] + ["-progress", "pipe:1", "-nostats"] + cmd[1:]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    import threading
    err = []
    th = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True); th.start()
    for ln in p.stdout:
        if ln.startswith(b"out_time_us=") and dur > 0:
            try:
                pc = min(99, int(int(ln.split(b"=")[1]) / 1e6 / dur * 100))
                job["msg"] = f"{label} (이 단계 {pc}%)"
            except ValueError:
                pass
    p.wait(); th.join()
    return subprocess.CompletedProcess(cmd, p.returncode, b"", err[0] if err else b"")


def run_job(jid, src, params):
    job = state[jid]
    if run_lock.locked():
        job["msg"] = "앞 작업이 끝나길 기다리는 중"
    with run_lock:
        while any(not v.get("sub_done") for k, v in list(sub_state.items()) if k != jid):   # 앞 영상의 자막까지 끝난 뒤에 (하나씩 차례로 — 밤새 돌려도 메모리 안 모자라게)
            job["msg"] = "앞 영상의 자막이 끝나길 기다리는 중"
            time.sleep(3)
        job["msg"] = "시작하는 중"
        try:                                           # 다른 번역 프로그램(HTML·이미지 번역기)이 창을 닫고도 남아 그래픽카드를 잡고 있으면 정리
            k_ = _kill_leftovers(only_orphans=True)
            if k_:
                print(f"  남아 있던 번역 프로그램 {k_}개를 정리했어요 (그래픽카드 메모리 비움)")
                time.sleep(2)
        except Exception:
            pass
        os.environ["MOSAIC_FULL"] = "1" if night["on"] else "0"
        try:
            import cover2
            cover2.SIZE_K = float(params.get("scale", cover2.SIZE_K))
            cover2.BLUR_FRAC = float(params.get("blur", cover2.BLUR_FRAC))
            cover2.FEATHER_W = float(params.get("feather", 0.55))
            cover2.FEATHER_PX = 200 * cover2.FEATHER_W / 0.7       # 첫 화면 '번짐 폭' 막대가 최소 폭도 같이 키우고 줄임
            cover2.HAIR = params.get("hair", "1") == "1"
            cover2.FAST_SCAN = params.get("fast", "0") == "1"
            cover2.FAST_SAVE = params.get("copy", "0") == "1"
            cover2.HAIR_REACH = float(params.get("reach", cover2.HAIR_REACH))
            ensure_model(job)
            job["hwdec"] = _set_hw(src, job)
            n = int(cv2.VideoCapture(src).get(cv2.CAP_PROP_FRAME_COUNT))
            t0 = time.time()
            try:                                       # 컷 편집 먼저 한 작업: 뺀 구간 (원본 프레임, 끝 포함)
                skip_ = [(int(a), int(b)) for a, b in json.loads(params.get("skip") or "[]")]
            except Exception:
                skip_ = []
            px = None
            if _need_proxy(src):   # 검수용 미리보기를 위치 찾기와 같이 만듦
                try:
                    mi0 = media.probe(src)
                    c_ = cv2.VideoCapture(src)
                    px = ProxyWriter(os.path.join(JOBS, jid, "proxy.mp4"), *det_size(int(c_.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                     int(c_.get(cv2.CAP_PROP_FRAME_HEIGHT))), mi0["fps_str"])
                    c_.release()
                except Exception:
                    traceback.print_exc()
                    px = None
            ana = _make_ana(src, os.path.join(JOBS, jid))
            table = []
            boxes, all_boxes, exps, n2 = detect_all(src, job, n, px, table, ana, skip=skip_)
            if n2 <= 0 and _hw_for(src):              # 그래픽카드로 한 장도 못 읽었으면 CPU로 처음부터 다시
                print("  그래픽카드로 영상을 못 읽어서 CPU로 다시 읽어요", flush=True)
                os.environ["MOSAIC_HWDEC_ON"] = "0"
                if px is not None:
                    try:
                        px.close()
                    except Exception:
                        pass
                    mi0 = media.probe(src)
                    px = ProxyWriter(os.path.join(JOBS, jid, "proxy.mp4"), *det_size(mi0["W"], mi0["H"]), mi0["fps_str"])
                if ana is not None:
                    try:
                        ana.close()
                    except Exception:
                        pass
                    ana = _make_ana(src, os.path.join(JOBS, jid))
                table = []
                boxes, all_boxes, exps, n2 = detect_all(src, job, n, px, table, ana, skip=skip_)
                job["det_how"] = (job.get("det_how") or "").replace("영상 풀기 그래픽카드", "영상 풀기 CPU")
            if n2 <= 0:
                raise RuntimeError("영상을 한 장도 읽지 못했어요 — 영상 파일이 열리는지 확인해 주세요")
            if _finish_ana(ana, os.path.join(JOBS, jid), n2):   # 4K: 검수 화면 미리보기를 1080p 고화질 사본으로 (소리 붙이기는 뒤에서)
                _start_hq(jid, src, os.path.join(JOBS, jid))
            subs_later = False
            if params.get("subs") == "1":                   # 자막은 그래픽카드가 비는 지금부터 뒤에서 같이 만듦
                if _mem_free_gb() >= 12:
                    start_subs(jid, src, params.get("profile"))
                else:                                       # 메모리가 빠듯하면 블러가 끝난 뒤에 시작
                    subs_later = True
                    sub_state[jid] = {"sub_msg": "블러가 끝나면 시작해요 (메모리가 빠듯해서 차례로)", "sub_pct": 0, "sub_done": False, "kind": "make"}
            try:
                json.dump(table, open(os.path.join(JOBS, jid, "pts.json"), "w"))
            except Exception:
                traceback.print_exc()
            if px is not None and px.close():               # 미리보기에 소리 붙이기는 뒤에서 (작업과 동시에)
                audio_state[jid] = 0
                threading.Thread(target=_audio_job, args=(jid, src, os.path.join(JOBS, jid, "proxy.mp4"),
                                                          os.path.join(JOBS, jid, "proxy_av.mp4")), daemon=True).start()
            t_detect = time.time() - t0
            n = n2 if n2 > 0 else n                          # 실제로 풀린 장수 (영상 정보의 장수는 어림값이라 몇 장 많을 수 있음)
            bj = os.path.join(JOBS, jid, "boxes.json")
            json.dump(boxes, open(bj, "w"))
            try:   # 찾은 원본 모자이크 전부 (여러 개·윤곽까지) — 다음 개선용
                json.dump(all_boxes, open(os.path.join(JOBS, jid, "boxes_all.json"), "w"), separators=(",", ":"))
            except Exception:
                traceback.print_exc()
            ep = os.path.join(JOBS, jid, "exposures.json")
            if exps is not None:
                json.dump(exps, open(ep, "w"), separators=(",", ":"))
            out = os.path.join(JOBS, jid, os.path.splitext(os.path.basename(src))[0] + "_cover" + os.path.splitext(src)[1])
            t1 = time.time()
            times = {"detect": round(t_detect, 1)}
            rep = render(src, bj, out, job, n, times, save=params.get("nosave") != "1")
            rep["t_detect"] = round(t_detect, 1)
            rep["nosave"] = params.get("nosave") == "1"
            rep["t_cover"] = round(time.time() - t1, 1)
            rep["sec"] = round(time.time() - t0, 1)
            rep["video_sec"] = round(rep["frames"] / rep["fps"], 1)
            rep["det_how"] = job.get("det_how", "") + (" · 영상 풀기 그래픽카드" if job.get("hwdec") else "")
            rep["nude_how"] = job.get("nude_how", "")
            try:
                json.dump(rep, open(os.path.join(JOBS, jid, "report.json"), "w"), ensure_ascii=False)
            except Exception:
                pass
            if subs_later:
                sub_state.pop(jid, None)
                start_subs(jid, src, params.get("profile"))
            if params.get("nosave") == "1":            # 컷 편집 먼저 한 작업: 처음 결과 영상은 안 만듦 (자른 뒤의 수정본으로 바로 저장)
                job.update(pct=100, msg="완료 — 검수 후 '수정본 만들기'로 저장해요", done=True, report=rep)
            else:
                job.update(pct=100, msg="완료", done=True, out=times.get("out_path", out), report=rep)
        except Exception as e:
            traceback.print_exc()
            try:   # 자세한 오류 기록을 작업 폴더에 남김 (화면에는 끝부분만 나와서, 원인 찾을 때 이 파일을 봄)
                open(os.path.join(JOBS, jid, "error.txt"), "w", encoding="utf-8").write(traceback.format_exc())
            except Exception:
                pass
            info = ""
            try:   # 그래픽카드 상태를 오류와 함께 보여줌 (원인 확인용)
                import torch
                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    info = (f" [그래픽카드 {torch.cuda.get_device_name(0)}: 전체 {total / 1e9:.1f}GB 중 남은 {free / 1e9:.1f}GB, "
                            f"이 프로그램이 쓰는 중 {torch.cuda.memory_reserved() / 1e9:.1f}GB · 진행 {job.get('pct', 0)}%]")
            except Exception:
                pass
            es = str(e).strip()
            if "Traceback" in es:                   # 일꾼이 보낸 긴 기록이면 실제 오류가 적힌 끝부분을 보여 줌
                ls = [l for l in es.splitlines() if l.strip()]
                es = " / ".join(ls[-3:])
            job.update(error=es[-400:] + info, done=True, msg="오류")


# ---------------- 화면 ----------------
@app.get("/sysinfo")
def sysinfo_api():
    return jsonify(sysinfo())


@app.get("/quit")
def quit_server():
    threading.Timer(0.3, _shutdown).start()
    return "bye"


# ---------- 브라우저 창을 닫으면 생성기도 완전히 꺼짐 (검은 창 없는 실행기로 켰을 때) ----------
PAGES = {}            # 열려 있는 생성기 화면들: {화면 id: 마지막으로 소식 온 시각}
PAGES_LOCK = threading.Lock()
LAST_BYE = [0.0]
PAGES_SEEN = [False]


def _shutdown():
    """생성기와 생성기가 띄운 것(일꾼·ffmpeg·자막 프로그램)을 전부 끄고 종료"""
    try:
        open(os.path.join(BASE, "logs", "closed_by_user"), "w").write(str(time.time()))
    except Exception:
        pass
    try:
        _kill_leftovers()
    except Exception:
        pass
    try:                                                # 내가 띄운 프로그램 전부 (일꾼·ffmpeg 등)
        import psutil
        for c in psutil.Process(os.getpid()).children(recursive=True):
            try:
                c.kill()
            except Exception:
                pass
    except Exception:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(os.getpid())], capture_output=True, creationflags=0x08000000, timeout=30)
            except Exception:
                pass
    os._exit(0)


@app.post("/beat")
def page_beat():
    pid = (request.get_json(silent=True) or {}).get("id") or request.args.get("id") or "?"
    with PAGES_LOCK:
        PAGES[pid] = time.time()
        PAGES_SEEN[0] = True
    return jsonify(ok=True)


@app.post("/bye")
def page_bye():
    pid = request.args.get("id") or "?"
    with PAGES_LOCK:
        PAGES.pop(pid, None)
    LAST_BYE[0] = time.time()
    return jsonify(ok=True)


STREAMS = [0, False]   # [지금 열려 있는 생성기 화면 연결 수, 한 번이라도 열린 적 있음]


@app.get("/alive")
def page_alive():
    """생성기 화면마다 하나씩 계속 열어 두는 연결. 화면·브라우저를 닫으면 연결이 끊기고, 생성기는 바로 알아챔
    (닫을 때 '닫아요' 소식을 보내는 방식은 브라우저를 통째로 닫으면 소식이 안 가서 3분 뒤에야 꺼졌음)"""
    def gen():
        with PAGES_LOCK:
            STREAMS[0] += 1
            STREAMS[1] = True
        try:
            while True:
                yield ": ok\n\n"
                time.sleep(1)
        finally:
            with PAGES_LOCK:
                STREAMS[0] -= 1
            LAST_BYE[0] = time.time()
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/alive-worker.js")
def alive_worker():
    """생성기 화면들이 함께 쓰는 연결 하나 (탭마다 연결을 열면 브라우저의 동시 연결 수(6개)를 다 써 버려서
    탭을 여러 개 열면 새 화면·영상이 한참 안 뜸 → 브라우저 전체에서 딱 하나만 열어 둠)"""
    js = 'const es = new EventSource("/alive"); onconnect = e => { e.ports[0].start(); };'
    return Response(js, mimetype="text/javascript", headers={"Cache-Control": "no-cache"})


def _watch_pages():
    """생성기 화면이 하나도 안 남으면 끔: 마지막 화면이 닫히고 5초 안에 새 화면(새로 고침·다른 화면으로 이동)이 안 열리면"""
    while True:
        time.sleep(1)
        now = time.time()
        with PAGES_LOCK:
            alive, seen, pages = STREAMS[0], STREAMS[1], len(PAGES)
        # ① 화면들이 같이 쓰는 연결이 끊김 (브라우저를 통째로 닫음)
        # ② 화면마다 '닫혀요' 소식이 와서 열린 화면이 0개 (탭만 닫음 — 브라우저가 연결을 늦게 끊는 경우 대비)
        if seen and now - LAST_BYE[0] > 5 and (alive == 0 or (PAGES_SEEN[0] and pages == 0)):
            print(f"  생성기 화면이 모두 닫혀서 생성기를 끕니다. (연결 {alive}개 · 화면 {pages}개)", flush=True)
            _shutdown()


VERSION_STATE = {"latest": None}


def _check_latest():
    """지금 판이 깃허브의 최신 판과 같은지 (인터넷이 안 되면 모름)"""
    try:
        cur = open(os.path.join(BASE, "settings", "version.txt")).read().strip()
        req = urllib.request.Request("https://api.github.com/repos/papa6229-beep/mosaic/commits/main", headers={"User-Agent": "mosaic"})
        sha = json.loads(urllib.request.urlopen(req, timeout=15).read())["sha"]
        VERSION_STATE["latest"] = (sha == cur)
    except Exception:
        VERSION_STATE["latest"] = "?"


@app.get("/version")
def version():
    try:
        ver = open(os.path.join(BASE, "ver.txt"), encoding="utf-8").read().strip()
    except Exception:
        ver = ""
    lt = VERSION_STATE["latest"]
    return jsonify(ver=ver, latest=lt if lt in (True, False) else (None if lt is None else "?"))


@app.get("/fonts/<name>")
def fonts(name):
    """자막 글꼴 (본고딕 Noto Sans KR Medium — 방송본부 자막 샘플과 같은 모양, 무료 글꼴 OFL)"""
    f = os.path.join(BASE, "fonts", os.path.basename(name))
    if not os.path.exists(f):
        return "없음", 404
    return send_file(f, mimetype="font/otf", max_age=86400)


@app.get("/")
def index():
    return Response(open(os.path.join(BASE, "index.html"), encoding="utf-8").read(), mimetype="text/html")


VIDEO_EXT = (".mp4", ".mxf", ".mov", ".mkv", ".avi", ".m4v", ".ts", ".mts", ".m2ts", ".wmv")


@app.post("/start")
def start():
    path = (request.form.get("path") or "").strip().strip('"')
    if path and os.path.isdir(path):                  # 폴더를 넣으면 안의 영상 전부를 이름 순서대로 줄 세움
        vs = sorted(f for f in os.listdir(path) if f.lower().endswith(VIDEO_EXT) and os.path.isfile(os.path.join(path, f)))
        if not vs:
            return jsonify(error="그 폴더에 영상 파일이 없어요: " + path), 400
        try:
            return jsonify(jobs=[_start_one(os.path.join(path, f)) for f in vs])
        except ValueError as e:
            return jsonify(error=str(e)), 400
    if path and not os.path.exists(path):
        return jsonify(error="그 경로에 파일이 없어요: " + path), 400
    try:
        return jsonify(job=_start_one(path or None))
    except ValueError as e:
        return jsonify(error=str(e)), 400


def _start_one(path):
    jid = uuid.uuid4().hex[:8]
    d = os.path.join(JOBS, jid)
    os.makedirs(d)
    if request.form.get("lang") in ("ja", "en"):        # 자막 원문 언어 (일본어 / 영어)
        open(os.path.join(d, "sub_lang.txt"), "w", encoding="utf-8").write(request.form["lang"])
    if path:
        src = path
    else:
        f = request.files.get("file")
        if not f:
            raise ValueError("영상 파일을 선택해 주세요")
        src = os.path.join(d, os.path.basename(f.filename) or "input.mp4")
        f.save(src)
    if request.form.get("edit") == "1":                 # 컷 편집 먼저: 아무것도 안 만들고 검수 화면(컷 편집)부터 → 다 자른 뒤 '이대로 만들기'
        try:
            info = media.probe(src)
            json.dump({"src": src, "W": info["W"], "H": info["H"], "fps": info["fps"],
                       "n": int(round(info.get("duration", 0) * info["fps"])) or int(cv2.VideoCapture(src).get(cv2.CAP_PROP_FRAME_COUNT)),
                       "out": "", "params": {}, "mode": "edit"}, open(os.path.join(d, "review.json"), "w", encoding="utf-8"), ensure_ascii=False)
        except Exception as e:
            raise ValueError("영상을 읽지 못했어요: " + str(e)[:200])
        pend = {k: v for k, v in request.form.to_dict().items() if k not in ("path", "file", "edit")}
        json.dump(pend, open(os.path.join(d, "pending.json"), "w", encoding="utf-8"), ensure_ascii=False)
        state[jid] = {"pct": 100, "msg": "컷 편집 먼저", "done": True, "name": os.path.basename(src), "added": time.time(),
                      "main": True, "mode": "edit"}
        return jid
    if request.form.get("mode") == "subs":              # 자막만: 블러 없이 자막 작업만 (검수 화면 대신 자막 화면으로)
        try:
            info = media.probe(src)
            json.dump({"src": src, "W": info["W"], "H": info["H"], "fps": info["fps"],
                       "n": int(round(info.get("duration", 0) * info["fps"])) or int(cv2.VideoCapture(src).get(cv2.CAP_PROP_FRAME_COUNT)),
                       "out": "", "params": {}, "mode": "subs"}, open(os.path.join(d, "review.json"), "w", encoding="utf-8"), ensure_ascii=False)
        except Exception as e:
            raise ValueError("영상을 읽지 못했어요: " + str(e)[:200])
        state[jid] = {"pct": 100, "msg": "자막만 만들기", "done": True, "name": os.path.basename(src), "added": time.time(),
                      "main": True, "mode": "subs"}
        start_subs(jid, src, request.form.get("profile"))
        return jid
    state[jid] = {"pct": 0, "msg": "앞 작업이 끝나길 기다리는 중", "done": False, "name": os.path.basename(src),
                  "added": time.time(), "main": True, "subs_on": request.form.get("subs") == "1"}
    threading.Thread(target=run_job, args=(jid, src, request.form.to_dict()), daemon=True).start()
    return jid


def _ins_job(src, parent):
    """검수 화면에서 끼워 넣은 영상: 따로 블러 작업을 하나 만들어 자동 블러를 돌림 (그 영상도 검수 화면에서 블러를 고칠 수 있게).
    설정은 기본값 (블러 크기 등은 검수 화면에서 고침)"""
    jid = uuid.uuid4().hex[:8]
    d = os.path.join(JOBS, jid)
    os.makedirs(d)
    json.dump({"parent": parent}, open(os.path.join(d, "parent.json"), "w"))
    params = {}
    state[jid] = {"pct": 0, "msg": "앞 작업이 끝나길 기다리는 중", "done": False, "name": os.path.basename(src) + " (끼워 넣은 영상)",
                  "added": time.time(), "main": True, "subs_on": False, "ins_of": parent}
    threading.Thread(target=run_job, args=(jid, src, params), daemon=True).start()
    return jid


night = {"on": False}     # 밤샘 모드: 켜 두면 다음 단계부터 CPU를 전부, 보통 우선순위로 씀 (컴퓨터를 안 쓸 때)


@app.route("/night", methods=["GET", "POST"])
def night_mode():
    if request.method == "POST":
        night["on"] = bool((request.get_json(silent=True) or {}).get("on"))
    return jsonify(on=night["on"])


@app.get("/queue")
def queue_list():
    """이번에 켠 뒤로 넣은 작업들 (줄 선 순서대로)"""
    out = []
    for jid, j in state.items():
        if j.get("main"):
            out.append({"jid": jid, "name": j.get("name"), "pct": j.get("pct", 0), "msg": j.get("msg", ""), "done": j.get("done"),
                        "error": j.get("error"), "added": j.get("added"), "report": j.get("report"), "subs": sub_state.get(jid),
                        "mode": j.get("mode", "blur"), "kind": j.get("kind"), "src_jid": j.get("src_jid")})
    out.sort(key=lambda x: x["added"])
    return jsonify(out)


@app.get("/status/<jid>")
def status(jid):
    j = state.get(jid)
    if not j:
        return jsonify(error="없는 작업"), 404
    return jsonify({k: v for k, v in j.items() if k != "out"} | {"subs": sub_state.get(jid)})


# ---------------- 자막 ----------------
sub_state = {}
sub_lock = threading.Lock()


def _free_gpu():
    global _model
    _model = None
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _kill_leftovers(only_orphans=False):
    """생성기 창을 닫아도 남아서 메모리를 잡고 있는 자막 프로그램(받아쓰기·번역 모델)을 끔"""
    try:
        import psutil
    except Exception:
        return 0
    n = 0
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] == me:
                continue
            cmd = " ".join(p.info.get("cmdline") or [])
            name = (p.info.get("name") or "").lower()
            orphan = False                                 # 주인(검은 창)이 꺼졌는데 혼자 남은 번역 프로그램 (HTML 번역기·이미지 번역기 것 포함)
            if name.startswith("llama-server"):
                try:
                    orphan = not psutil.pid_exists(p.ppid()) or p.ppid() in (0, 4)
                except Exception:
                    orphan = False
            if only_orphans and not orphan:
                continue
            if ("whisperjav.main" in cmd or "whisperjav" in cmd.lower() and "pass_worker" in cmd) or \
                    (name.startswith("llama-server") and ("8771" in cmd or orphan)):
                for c in p.children(recursive=True):
                    c.kill()
                p.kill()
                n += 1
        except Exception:
            pass
    return n


# ---------- 자막 화면 소리 그림: 말소리 대역(300~4000Hz) 크기를 0.05초마다 + 자막 없는데 소리 있는 곳 ----------
APP_SET = os.path.join(BASE, "settings", "app.json")


def _app_set():
    try:
        return json.load(open(APP_SET, encoding="utf-8"))
    except Exception:
        return {}


def _out_dir():
    """결과 영상 저장 폴더 (첫 화면에서 정함). 안 정했거나 지금 쓸 수 없으면 None → 작업 폴더에 저장"""
    od = (_app_set().get("out_dir") or "").strip()
    if od and os.path.isdir(od) and os.access(od, os.W_OK):
        return od
    return None


def _final_path(d, path):
    """결과 영상의 실제 저장 경로: 저장 폴더를 정했으면 그 폴더로. 다른 작업의 같은 이름 파일은 덮어쓰지 않음"""
    od = _out_dir()
    if not od:
        return path
    mine = []
    try:
        mine = json.load(open(os.path.join(d, "out_paths.json"), encoding="utf-8"))
    except Exception:
        pass
    p = os.path.join(od, os.path.basename(path))
    if os.path.exists(p) and os.path.normcase(os.path.abspath(p)) not in [os.path.normcase(x) for x in mine]:
        stem, ext = os.path.splitext(os.path.basename(path))
        p = os.path.join(od, f"{stem}_{os.path.basename(d)[:6]}{ext}")
    return p


def _note_cut(d, p, on):
    """컷 편집이 들어간 결과 영상 목록 (시간이 원본과 달라서 자막 화면 미리보기에는 안 씀)"""
    f = os.path.join(d, "cut_outs.json")
    try:
        mine = json.load(open(f, encoding="utf-8"))
    except Exception:
        mine = []
    p = os.path.abspath(p)
    mine = [x for x in mine if x != p] + ([p] if on else [])
    json.dump(mine, open(f, "w", encoding="utf-8"), ensure_ascii=False)


def _note_out(d, p):
    """이 작업이 만든 결과 영상 경로를 기억 (저장 폴더가 작업 폴더 밖이어도 검수·자막 화면이 찾게)"""
    f = os.path.join(d, "out_paths.json")
    try:
        mine = json.load(open(f, encoding="utf-8"))
    except Exception:
        mine = []
    p = os.path.abspath(p)
    if p not in mine:
        mine.append(p)
        json.dump(mine, open(f, "w", encoding="utf-8"), ensure_ascii=False)


def _share_dir():
    """작업 파일(.fog)을 주고받는 공유 폴더 (NAS). 안 정했거나 지금 못 쓰면 None"""
    sd = (_app_set().get("share_dir") or "").strip()
    return sd if sd and os.path.isdir(sd) else None


@app.get("/settings")
def get_settings():
    s_ = _app_set()
    od = (s_.get("out_dir") or "").strip()
    sd = (s_.get("share_dir") or "").strip()
    return jsonify(out_dir=od, out_ok=bool(_out_dir()) if od else True, share_dir=sd, share_ok=bool(_share_dir()) if sd else True)


@app.get("/keys.js")
def keys_js():
    return Response(open(os.path.join(BASE, "keys.js"), encoding="utf-8").read(), mimetype="application/javascript")


@app.get("/settings/keys")
def get_keys():
    """작업자(이 PC)가 바꾼 단축키 {화면: {동작: 키}}"""
    return jsonify(keys=_app_set().get("keys", {}))


@app.post("/settings/keys")
def set_keys():
    b = request.get_json(silent=True) or {}
    page = str(b.get("page") or "")
    if page not in ("review", "subs"):
        return jsonify(error="화면 이름이 이상해요"), 400
    ks = {str(k): str(v)[:40] for k, v in (b.get("keys") or {}).items()}
    s_ = _app_set()
    s_.setdefault("keys", {})[page] = ks
    os.makedirs(os.path.dirname(APP_SET), exist_ok=True)
    tmp = APP_SET + ".tmp"
    json.dump(s_, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, APP_SET)
    return jsonify(ok=True)


@app.post("/settings/share-dir")
def set_share_dir():
    return set_out_dir(key="share_dir", title="작업 파일을 주고받을 공유 폴더(NAS) 고르기")


@app.post("/settings/out-dir")
def set_out_dir(key="out_dir", title="결과 영상을 저장할 폴더 고르기"):
    b = request.get_json(silent=True) or {}
    od = b.get("path")
    if b.get("pick"):
        ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;Add-Type -AssemblyName System.Windows.Forms;"
              f"$d=New-Object System.Windows.Forms.FolderBrowserDialog;$d.Description='{title}';$d.ShowNewFolderButton=$true;"
              "$f=New-Object System.Windows.Forms.Form;$f.TopMost=$true;$f.ShowInTaskbar=$false;$f.Opacity=0;"
              "$f.StartPosition='CenterScreen';$f.Show();$f.Activate();$f.BringToFront();"
              "$r=$d.ShowDialog($f);$f.Close();if($r -eq 'OK'){[Console]::Write($d.SelectedPath)}")
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, timeout=3600)
            od = r.stdout.decode("utf-8", "ignore").strip()
        except Exception as e:
            return jsonify(error=f"폴더 고르는 창을 못 띄웠어요: {e}"), 500
        if not od:
            return jsonify(cancel=True)
    od = (od or "").strip().strip('"')
    if od and not os.path.isdir(od):
        return jsonify(error="없는 폴더예요: " + od), 400
    if od and not os.access(od, os.W_OK):
        return jsonify(error="이 폴더에는 저장할 수 없어요: " + od), 400
    s_ = _app_set()
    s_[key] = od
    os.makedirs(os.path.dirname(APP_SET), exist_ok=True)
    json.dump(s_, open(APP_SET, "w", encoding="utf-8"), ensure_ascii=False)
    return jsonify(**{key: od})


# ---------------- 작업 파일 주고받기 (팀끼리 이어서 작업) ----------------
def _put_set(s_):
    os.makedirs(os.path.dirname(APP_SET), exist_ok=True)
    tmp = APP_SET + ".tmp"
    json.dump(s_, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, APP_SET)


def _me():
    """이 PC 작업자 이름·역할 (작업 파일 이름과 의견에 들어감). 이름을 안 정했으면 컴퓨터 이름"""
    import socket
    m = _app_set().get("me") or {}
    return {"name": (m.get("name") or "").strip(), "role": m.get("role") or "", "pc": socket.gethostname()}


def _me_name():
    m = _me()
    return m["name"] or m["pc"]


def _wf_recent(p):
    """작업 파일을 열거나 저장한 곳을 기억 (목록 · 다음 저장 때 처음 보여 줄 폴더)"""
    s_ = _app_set()
    p = os.path.abspath(p)
    s_["wf_recent"] = [p] + [x for x in (s_.get("wf_recent") or []) if os.path.normcase(x) != os.path.normcase(p)][:39]
    s_["wf_hidden"] = [x for x in (s_.get("wf_hidden") or []) if os.path.normcase(x) != os.path.normcase(p)]   # 다시 열거나 저장하면 목록에 다시 보임
    s_["wf_dir"] = os.path.dirname(p)
    _put_set(s_)


def _wf_row(p):
    import workfile
    m = workfile.peek(p) or {}
    return {"file": os.path.basename(p), "path": p, "folder": os.path.dirname(p), "t": os.path.getmtime(p), "name": m.get("name", ""),
            "title": m.get("title", ""), "parts": [workfile.NAMES.get(k, k) for k in (m.get("parts") or {})], "by": m.get("by", "")}


@app.get("/workfiles")
def workfiles_list():
    """작업 파일 목록: 공유 폴더(NAS, 안쪽 폴더 3단계까지) + 최근에 열거나 저장한 것 (최근 것부터)"""
    import workfile
    sd = _share_dir()
    seen, out = set(), []
    seen.update(os.path.normcase(os.path.abspath(x)) for x in (_app_set().get("wf_hidden") or []))   # 목록에서 뺀 것
    def add(p):
        k = os.path.normcase(os.path.abspath(p))
        if k in seen or not os.path.isfile(p):
            return
        seen.add(k)
        try:
            out.append(_wf_row(p))
        except Exception:
            pass
    for p in _app_set().get("wf_recent") or []:
        add(p)
    if sd:
        base = sd.rstrip("\\/").count(os.sep)
        for root, dirs, fs in os.walk(sd):
            if root.count(os.sep) - base >= 3:
                dirs[:] = []
            for f in fs:
                if f.lower().endswith(workfile.EXT):
                    add(os.path.join(root, f))
    out.sort(key=lambda x: -x["t"])
    return jsonify(dir=sd or "", files=out[:150])


@app.post("/workfiles/hide")
def workfiles_hide():
    """작업 파일 목록에서 빼기 (이 PC의 목록에서만 — NAS의 파일은 지우지 않음)"""
    p = os.path.abspath((request.get_json(silent=True) or {}).get("path") or "")
    if not p:
        return jsonify(error="경로 없음"), 400
    s_ = _app_set()
    k = os.path.normcase(p)
    s_["wf_recent"] = [x for x in (s_.get("wf_recent") or []) if os.path.normcase(x) != k]
    s_["wf_hidden"] = ([x for x in (s_.get("wf_hidden") or []) if os.path.normcase(x) != k] + [p])[-300:]
    _put_set(s_)
    return jsonify(ok=True)


def _win_file_dialog(save, title, init_dir="", init_name="", flt="작업 파일 (*.fog)|*.fog"):
    """윈도우 파일 고르기 창 (저장: 다른 이름으로 저장 창 / 열기: 파일 열기 창). 고른 경로, 취소면 ''"""
    q = lambda v: str(v).replace("'", "''")
    kind = "SaveFileDialog" if save else "OpenFileDialog"
    ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;Add-Type -AssemblyName System.Windows.Forms;"
          f"$d=New-Object System.Windows.Forms.{kind};$d.Title='{q(title)}';$d.Filter='{q(flt)}';"
          + (f"$d.InitialDirectory='{q(init_dir)}';" if init_dir else "")
          + (f"$d.FileName='{q(init_name)}';$d.OverwritePrompt=$true;" if save else "")
          + "$f=New-Object System.Windows.Forms.Form;$f.TopMost=$true;$f.ShowInTaskbar=$false;$f.Opacity=0;"
          "$f.StartPosition='CenterScreen';$f.Show();$f.Activate();$f.BringToFront();"
          "$r=$d.ShowDialog($f);$f.Close();if($r -eq 'OK'){[Console]::Write($d.FileName)}")
    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, timeout=3600)
    return r.stdout.decode("utf-8", "ignore").strip()


@app.post("/workfile/pick-open")
def workfile_pick_open():
    """파일 열기 창으로 작업 파일 고르기 (NAS 어느 폴더든) → 경로"""
    s_ = _app_set()
    try:
        p = _win_file_dialog(False, "작업 파일 열기", s_.get("wf_dir") or _share_dir() or "")
    except Exception as e:
        return jsonify(error=f"파일 고르는 창을 못 띄웠어요: {e}"), 500
    return jsonify(path=p) if p else jsonify(cancel=True)


@app.get("/workfile/<jid>/info")
def workfile_info(jid):
    """저장 창에 보여 줄 것: 작업 이름, 지금까지 누가 했나, 내 이름·역할, 이대로 저장하면 붙을 파일 이름"""
    import workfile
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    w = workfile.work(d)
    s_ = _app_set()
    return jsonify(title=w.get("title", ""), credits={k: (v or {}).get("name", "") for k, v in (w.get("credits") or {}).items()},
                   me=_me(), roles=workfile.ROLES, name=workfile.name_for(w),
                   share_dir=_share_dir() or "", last_dir=s_.get("wf_dir") or "")


def _save_part(d, w, title, pa, pb, tmpd):
    """지금 작업에서 [pa, pb] 프레임만 남긴 파트 작업 파일 (지금 작업 폴더는 안 건드림): 구간 밖은 빼는 구간으로, 구간 밖에 끼운 영상은 뺌, 새 작업 번호"""
    import workfile
    os.makedirs(tmpd)
    for f in os.listdir(d):
        p_ = os.path.join(d, f)
        if os.path.isfile(p_) and f.lower().endswith((".json", ".txt")):
            shutil.copy2(p_, os.path.join(tmpd, f))
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    n = int(r.get("n") or 0)
    pa, pb = max(0, pa), min(n - 1, pb) if n else pb
    ep = os.path.join(tmpd, "edits.json")
    ed = json.load(open(ep, encoding="utf-8")) if os.path.exists(ep) else {"segs": {}, "added": []}
    cut = dict(ed.get("cut") or {})
    cuts = [list(x) for x in cut.get("cuts", [])]
    if pa > 0:
        cuts.append([0, pa - 1])
    if n and pb < n - 1:
        cuts.append([pb + 1, n - 1])
    cut["cuts"] = cuts
    cut["ins"] = [it for it in cut.get("ins", []) if pa <= int(it.get("at", 0)) <= pb + 1]
    ed["cut"] = cut
    json.dump(ed, open(ep, "w", encoding="utf-8"), ensure_ascii=False)
    w2 = dict(w, wid=uuid.uuid4().hex, title=title, title_at=time.time(), part=[pa, pb])
    workfile.put_work(tmpd, w2)
    data, parts = workfile.save(tmpd)
    return data, parts, workfile.name_for(w2)


@app.post("/workfile/<jid>/save")
def workfile_save(jid):
    """작업 파일 저장. 받는 것: title(작업 이름) · name·role(내 이름·역할 — 이 PC에 기억) · where:
    "pick"(다른 이름으로 저장 창 — NAS 어느 폴더든) / "share"(공유 폴더에 바로) / "path"(경로 직접) / "download"(내려받기)
    파일 이름은 방송본부 규칙대로 자동: 작업이름_포그(이름)_번역(이름)_검수(이름)"""
    import workfile
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    b = request.get_json(silent=True) or {}
    s_ = _app_set()
    if "name" in b or "role" in b:                         # 내 이름·역할은 이 PC에 기억 (다음부터 그대로)
        me = s_.get("me") or {}
        me["name"] = str(b.get("name", me.get("name", "")) or "").strip()[:30]
        if b.get("role") in workfile.ROLES or b.get("role") == "":
            me["role"] = b.get("role")
        s_["me"] = me
        _put_set(s_)
    w = workfile.work(d)
    t = workfile.clean_name(b.get("title")) if "title" in b else ""
    part = b.get("part")                                   # [시작, 끝] 본편 프레임 — 이 구간만 따로 파트로 저장 (지금 작업은 그대로)
    if part:
        try:
            pa, pb = sorted(int(x) for x in part[:2])
        except Exception:
            return jsonify(error="파트 구간이 이상해요"), 400
        if not t or t == w.get("title"):
            return jsonify(error="파트는 작업 이름을 다르게 적어 주세요 (예: …_파트1)"), 400
    elif t and t != w.get("title"):
        # 방송본부 12/23: 이름을 바꿔 저장(파트1·파트2 …)해도 작업 번호가 같아서, 나중에 열면 같은 작업으로 보고 합쳐지던 것
        # → 이름이 바뀌면 다른 작업으로 (새 작업 번호). 예전 이름으로 저장한 파일은 열면 따로 작업이 됨
        w["wid"] = uuid.uuid4().hex
        w["title"], w["title_at"] = t, time.time()
    me = _me()
    if me["role"] in workfile.ROLES:                       # 이번 저장을 한 사람을 그 역할에 적음
        w.setdefault("credits", {})[me["role"]] = {"name": me["name"] or me["pc"], "at": time.time()}
    if part:
        import tempfile
        tmpd = os.path.join(tempfile.gettempdir(), "fog_part_" + uuid.uuid4().hex[:8])
        try:
            data, parts, name = _save_part(d, w, t, pa, pb, tmpd)
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)
    else:
        workfile.put_work(d, w)
        data, parts = workfile.save(d)
        name = workfile.file_name(d)
    if not parts:
        return jsonify(error="아직 저장할 작업 내용이 없어요 (블러나 자막을 먼저 만들어 주세요)"), 400
    where = b.get("where") or ("share" if _share_dir() and request.args.get("download") != "1" else "download")
    p = None
    if where == "pick":
        try:
            p = _win_file_dialog(True, "작업 파일 저장 (NAS 폴더를 골라 주세요)", s_.get("wf_dir") or _share_dir() or "", name)
        except Exception as e:
            return jsonify(error=f"저장 창을 못 띄웠어요: {e}"), 500
        if not p:
            return jsonify(cancel=True)
        if not p.lower().endswith(workfile.EXT):
            p += workfile.EXT
    elif where == "path":
        p = str(b.get("path") or "").strip().strip('"')
        if os.path.isdir(p):
            p = os.path.join(p, name)
    elif where == "share" and _share_dir():
        p = os.path.join(_share_dir(), name)
    if p:
        if not os.path.isdir(os.path.dirname(p) or "."):
            return jsonify(error="없는 폴더예요: " + os.path.dirname(p)), 400
        with open(p + ".part", "wb") as fp:
            fp.write(data)
        os.replace(p + ".part", p)
        _wf_recent(p)
        return jsonify(saved=p, name=os.path.basename(p), parts=[workfile.NAMES[k] for k in parts])
    tmp = os.path.join(d, name)
    open(tmp, "wb").write(data)
    return jsonify(download=f"/workfile/{os.path.basename(jid)}/download?name=" + urllib.parse.quote(name), name=name,
                   parts=[workfile.NAMES[k] for k in parts])


@app.get("/workfile/<jid>/download")
def workfile_download(jid):
    d = _jdir(jid)
    name = os.path.basename(request.args.get("name", ""))
    if not d or not name or not os.path.exists(os.path.join(d, name)):
        return "없음", 404
    return send_file(os.path.join(d, name), as_attachment=True, download_name=name)


@app.post("/workfile/open")
def workfile_open():
    """작업 파일 열기 (공유 폴더의 파일 경로 또는 올린 파일). 원본을 못 찾으면 위치를 물어보고, 같은 부분이 다르면 어느 쪽을 쓸지 물어봄"""
    import workfile
    path = (request.form.get("path") or "").strip()
    try:
        if path:
            data = open(path, "rb").read()
        else:
            f = request.files.get("file")
            if not f:
                return jsonify(error="작업 파일을 골라 주세요"), 400
            data = f.read()
        meta, files = workfile.read(data)
    except Exception as e:
        return jsonify(error="작업 파일을 읽지 못했어요: " + str(e)[:200]), 400
    src = (request.form.get("src") or "").strip().strip('"').strip()
    if src:
        if os.path.isdir(src):                                # 폴더 경로를 넣었으면 그 안에서 원본을 찾음
            found = workfile.src_in_dir(src, meta)
            if not found:
                return jsonify(error=f"그 폴더에 원본 영상이 없어요: {src}\n찾는 파일: {meta.get('name')}"), 400
            src = found
        if not os.path.isfile(src):
            return jsonify(error="그 경로에 원본 영상이 없어요: " + src), 400
        if meta.get("size") and os.path.getsize(src) != meta["size"]:
            return jsonify(error=f"고른 영상이 작업 파일의 원본과 달라요 (크기가 다름). 작업 파일 원본: {meta.get('name')}"), 400
    else:
        near = []
        if path:                                              # 작업 파일이 있는 폴더 → 그 위 폴더 2단계 (예: 원본 폴더 안 '1차' 폴더에 둔 작업 파일)
            f = os.path.dirname(os.path.abspath(path))
            for _ in range(3):
                near.append(f)
                up = os.path.dirname(f)
                if not up or up == f:
                    break
                f = up
        src = workfile.find_src(JOBS, meta, near)
    if not src:
        return jsonify(need_src=True, name=meta.get("name"), size_gb=round((meta.get("size") or 0) / 1e9, 2))
    try:
        choose = json.loads(request.form.get("choose") or "{}")
    except Exception:
        choose = {}
    res = workfile.apply(JOBS, meta, files, src, choose)
    if path and res[0] != "conflict":
        try:
            _wf_recent(path)
        except Exception:
            pass
    if res[0] == "conflict":
        return jsonify(conflict=[{"part": k, "label": workfile.NAMES.get(k, k)} for k in res[1]], name=meta.get("name"), by=meta.get("by", ""))
    _, jid, info = res
    return jsonify(jid=jid, new=info["new"], took=[workfile.NAMES.get(k, k) for k in info["took"]],
                   kept=[workfile.NAMES.get(k, k) for k in info["kept"]], name=os.path.basename(src))


# ---------- 의견 (국장·검수자·작업자가 시간 위치에 남기는 메모 — 블러 화면·자막 화면 같이 씀, 작업 파일로 주고받음) ----------
def _tc_str(sec):
    """납품 파일 타임코드 (00:00:00:00부터, 1초 30칸 논드롭) — 검수 화면 시간 표시와 같은 셈"""
    N = max(0, int(round(sec * 30000 / 1001)))
    ff, t = N % 30, N // 30
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}:{ff:02d}"


def _notes_of(d):
    """의견 목록 (지운 것 빼고) + 납품 파일 타임코드. 옛 자막 화면 마커가 있으면 의견으로 한 번 옮겨 둠"""
    import workfile
    ns = workfile.notes(d)
    sp = os.path.join(d, "subs.json")
    if os.path.exists(sp):
        try:
            sj = json.load(open(sp, encoding="utf-8"))
            if sj.get("markers"):
                for m in sj["markers"]:
                    ns.append({"id": uuid.uuid4().hex[:12], "t": float(m.get("t", 0)), "memo": m.get("memo", ""), "by": m.get("by", ""),
                               "at": time.time()})
                workfile.put_notes(d, ns)
                sj.pop("markers")
                json.dump(sj, open(sp + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
                os.replace(sp + ".tmp", sp)
        except Exception:
            traceback.print_exc()
    mp = None
    try:
        import cutedit
        r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
        cut = (json.load(open(os.path.join(d, "edits.json"), encoding="utf-8")).get("cut") or {})
        if cutedit.has_cut(cut, r["n"]):
            fs = media._fps_str(r["fps"]); D = out_step(r["fps"])
            mp = cutedit.time_map(cut, r["n"], fs, D, _out_fr(fs, D))
    except Exception:
        pass
    out = []
    for n in ns:
        if n.get("del"):
            continue
        n = dict(n)
        if n.get("t") is not None:
            o = mp(n["t"]) if mp else n["t"]
            n["tc"] = _tc_str(o) if o is not None else "(잘라 낸 곳)"
        else:
            n["tc"] = _tc_str(n.get("o") or 0)
        out.append(n)
    out.sort(key=lambda n: (n.get("t") if n.get("t") is not None else 1e12, n.get("o") or 0))
    return out


_notes_lock = threading.Lock()


@app.get("/review/<jid>/notes")
def notes_get(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    with _notes_lock:
        return jsonify(notes=_notes_of(d), me=_me_name())


@app.post("/review/<jid>/notes")
def notes_post(jid):
    """op: add {t(원본 초) 또는 o(합친 결과 초), memo} / set {id, memo} / del {id}"""
    import workfile
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    b = request.get_json(silent=True) or {}
    op = b.get("op")
    with _notes_lock:
        ns = workfile.notes(d)
        now = time.time()
        if op == "add":
            n = {"id": uuid.uuid4().hex[:12], "memo": str(b.get("memo") or "")[:500], "by": _me_name(), "at": now}
            if b.get("t") is not None:
                n["t"] = round(float(b["t"]), 3)
            else:
                n["t"] = None
                n["o"] = round(float(b.get("o") or 0), 3)
            ns.append(n)
            new_id = n["id"]
        elif op in ("set", "del"):
            new_id = b.get("id")
            hit = [n for n in ns if n.get("id") == new_id]
            if not hit:
                return jsonify(error="없는 의견이에요"), 404
            if op == "set":
                hit[0]["memo"] = str(b.get("memo") or "")[:500]
            else:
                hit[0]["del"] = True
            hit[0]["at"] = now
        else:
            return jsonify(error="op?"), 400
        workfile.put_notes(d, ns)
        return jsonify(notes=_notes_of(d), id=new_id, me=_me_name())


@app.get("/wf.js")
def wf_js():
    return Response(open(os.path.join(BASE, "wf.js"), encoding="utf-8").read(), mimetype="application/javascript")


@app.get("/viewer")
def viewer_page():
    """검수·자막 화면에서 떼어낸 영상 화면을 담는 빈 창 (내용은 원래 창이 옮겨 넣음)"""
    return Response('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>영상 화면</title></head>'
                    '<body style="margin:0;background:#000"></body></html>', mimetype="text/html")


@app.get("/review/<jid>/wave")
def review_wave(jid):
    import numpy as np, wave as wv
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    cp = os.path.join(d, "wave.json")
    if os.path.exists(cp):
        t = open(cp, encoding="utf-8").read()
        if '"pk"' in t:                                       # 예전 것(실제 크기 파형 없음)은 새로 만듦
            return Response(t, mimetype="application/json")
    wav = os.path.join(d, "audio16k.wav")
    if not os.path.exists(wav):
        import subs
        r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
        subs.extract_audio(r["src"], wav)
    with wv.open(wav) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    hop = sr // 20                                             # 0.05초
    n = len(x) // hop
    fr = x[:n * hop].reshape(n, hop) * np.hanning(hop)
    sp = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(hop, 1 / sr)
    e = 10 * np.log10(sp[:, (f >= 300) & (f <= 4000)].sum(1) + 1e-10)
    floor = float(np.percentile(e, 20))
    v = np.clip((e - floor) / 40, 0, 1)                        # 바닥 소음 0, +40dB 1
    hp2 = sr // 100                                            # 실제 소리 크기 파형: 0.01초마다 가장 큰 값 → dB (-60~0 → 0~100)
    m2 = len(x) // hp2
    pk = np.abs(x[:m2 * hp2]).reshape(m2, hp2).max(1) if m2 else np.zeros(0)
    pkd = np.clip((20 * np.log10(pk + 1e-9) + 60) / 60, 0, 1)
    out = {"hop": 0.05, "v": [int(round(t * 100)) for t in v], "th": 0.3,   # th: 이 이상이면 '소리 있음' (바닥보다 12dB)
           "phop": 0.01, "pk": [int(round(t * 100)) for t in pkd]}
    json.dump(out, open(cp, "w"))
    return jsonify(out)


_pcm_lock = threading.Lock()


@app.get("/review/<jid>/pcm")
def review_pcm(jid):
    """방향키로 프레임을 옮길 때 그 구간 소리 (16kHz 한 채널 wav — 화면이 필요한 몇 초만 Range로 받아 감)"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    wav = os.path.join(d, "audio16k.wav")
    if not os.path.exists(wav):
        with _pcm_lock:
            if not os.path.exists(wav):
                import subs
                try:
                    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
                    tmp = wav + ".part.wav"
                    subs.extract_audio(r["src"], tmp)
                    os.replace(tmp, wav)
                except Exception as e:
                    return jsonify(error=str(e)[:200]), 404
    return send_file(wav, mimetype="audio/wav", conditional=True, max_age=0)


# ---------- 한 줄만 번역 (자막 화면에서 '다른 받아쓰기로 바꾸기') — 번역 모델을 띄워 두고 5분 쉬면 내림 ----------
line_tr = {"tr": None, "last": 0.0}


def _close_line_tr():
    t = line_tr.get("tr")
    line_tr["tr"] = None
    if t is not None:
        try:
            t.close()
        except Exception:
            pass


def _line_tr_idle():
    while True:
        time.sleep(30)
        if line_tr["tr"] is not None and time.time() - line_tr["last"] > 300 and sub_lock.acquire(blocking=False):
            try:
                _close_line_tr()
            finally:
                sub_lock.release()


threading.Thread(target=_line_tr_idle, daemon=True).start()


@app.post("/review/<jid>/subs/line-tr")
def review_subs_line_tr(jid):
    import subs, profiles
    b = request.get_json(silent=True) or {}
    src = (b.get("src") or "").strip()
    if not src:
        return jsonify(ko="")
    if not sub_lock.acquire(timeout=1):
        return jsonify(error="자막을 만드는 중이라 끝난 뒤에 바꿀 수 있어요"), 409
    try:
        if line_tr["tr"] is None:
            _free_gpu()
            line_tr["tr"] = subs.make_translator(None)
        line_tr["last"] = time.time()
        prof = profiles.get(b.get("profile"))
        ctx = [(c[0], c[1]) for c in (b.get("ctx") or [])][-subs.CTX:]
        import tm
        ko = line_tr["tr"].translate([subs.clean_ja(src)], ctx, subs.job_lang(_jdir(jid) or ""), profiles.prompt_part(prof) + tm.prompt_for([src]))[0]
        parts = [x.strip() for x in subs.clean_ko(profiles.apply_replace(ko, prof)).split("||") if x.strip()]
        ko = ("- " + parts[0] + "\n- " + parts[1]) if len(parts) == 2 else " ".join(parts)
        ko = ko.rstrip(".")
        if "\n" not in ko and len(ko) > subs.MAXL:
            ko = "\n".join(subs._wrap2(ko))
        line_tr["last"] = time.time()
        return jsonify(ko=ko)
    except Exception as e:
        _close_line_tr()
        return jsonify(error="번역 실패: " + str(e)[:200]), 500
    finally:
        sub_lock.release()


def _subs_skip_cut(d):
    """컷 편집으로 뺀 구간의 자막은 만들지 않음 (방송본부 12/24: 컷 편집 뒤 자막을 만들면 잘린 곳까지 자막이 생겼음).
    통째로 잘린 곳 안의 줄은 빼고, 잘린 곳에 걸친 줄은 남는 쪽으로 줄임. 받아쓴 원래 줄(lines_orig 등)은 그대로 둠"""
    try:
        import cutedit
        r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
        ep = os.path.join(d, "edits.json")
        cut = (json.load(open(ep, encoding="utf-8")).get("cut") or {}) if os.path.exists(ep) else {}
        rs = cutedit.norm(cut, r["n"])
        if not rs:
            return 0
        fps = float(r["fps"])
        cs = [(a / fps, (b + 1) / fps) for a, b in rs]
        p = os.path.join(d, "subs.json")
        sj = json.load(open(p, encoding="utf-8"))
        out, gone = [], 0
        for l in sj.get("lines") or []:
            s0, e0 = float(l["start"]), float(l["end"])
            for a, b in cs:
                if s0 >= a - 0.01 and e0 <= b + 0.01:        # 통째로 잘림
                    s0 = e0
                    break
                if a <= s0 < b:                              # 앞이 잘림 → 컷 끝부터
                    s0 = b
                if a < e0 <= b:                              # 뒤가 잘림 → 컷 시작까지
                    e0 = a
            if e0 - s0 < 0.3:
                gone += 1
                continue
            out.append(dict(l, start=round(s0, 3), end=round(e0, 3)) if (s0, e0) != (l["start"], l["end"]) else l)
        if gone or out != sj.get("lines"):
            sj["lines"] = out
            json.dump(sj, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        return gone
    except Exception:
        traceback.print_exc()
        return 0


def start_subs(jid, src, profile=None, retranslate=False, fresh=False):
    """자막 만들기를 뒤에서 시작 (한 번에 하나씩). 진행 상황은 sub_state[jid]"""
    st = sub_state.get(jid)
    if st and not st.get("sub_done"):
        return st
    st = sub_state[jid] = {"sub_msg": "대기 중 (다른 자막 작업이 끝나면 시작)", "sub_pct": 0, "sub_done": False,
                           "kind": "make"}

    def run():
        with sub_lock:
            try:
                import subs
                _close_line_tr()                # 한 줄 번역용으로 띄워 둔 번역 모델은 내림 (같은 자리 씀)
                if not any(not v.get("sub_done") for k, v in sub_state.items() if k != jid):
                    _kill_leftovers()           # 앞에서 멈춘 자막 작업이 남긴 프로그램이 메모리를 잡고 있으면 정리
                _free_gpu()                     # 탐지 모델이 차지한 그래픽카드 메모리를 비워서 받아쓰기 모델이 들어갈 자리 확보
                subs.make_subtitles(src, os.path.join(JOBS, jid, "subs.json"), st, profile, retranslate, fresh)
                if not st.get("sub_error"):
                    _subs_skip_cut(os.path.join(JOBS, jid))
            except Exception as e:
                st.update(sub_done=True, sub_error=st.get("sub_error") or str(e)[:300])
    threading.Thread(target=run, daemon=True).start()
    return st


def _busy(jid):
    j = state.get(jid)
    sj = sub_state.get(jid)
    return (j and not j.get("done")) or (sj and not sj.get("sub_done"))


@app.post("/jobs/<jid>/delete")
def job_delete(jid):
    """최근 작업 지우기: 이 작업 폴더(결과 영상·검수 기록·자막)만 지움. 경로로 넣은 원본 영상은 건드리지 않음"""
    d = os.path.join(JOBS, os.path.basename(jid))
    if not os.path.isdir(d):
        return jsonify(error="없는 작업"), 404
    if _busy(os.path.basename(jid)):
        return jsonify(error="아직 만드는 중인 작업은 지울 수 없어요"), 400
    shutil.rmtree(d, ignore_errors=True)
    return jsonify(ok=not os.path.exists(d))


@app.post("/review/<jid>/reset")
def review_reset(jid):
    """처음 상태로 되돌리기: 검수에서 고친 블러와 자막을 지우고 갓 만든 상태로"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    what = (request.get_json(silent=True) or {}).get("what", "all")
    if what in ("all", "blur"):
        try:
            os.remove(os.path.join(d, "edits.json"))
        except FileNotFoundError:
            pass
    p = os.path.join(d, "subs.json")
    if what in ("all", "subs") and os.path.exists(p):
        s_ = json.load(open(p, encoding="utf-8"))
        if s_.get("lines_orig"):
            s_["lines"] = s_.pop("lines_orig")
        s_.pop("edited", None)
        json.dump(s_, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    return jsonify(ok=True)


@app.get("/review/<jid>/subs")
def review_subs(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    import subs
    p = os.path.join(d, "subs.json")
    data = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    if data is not None:
        data["current"] = data.get("asr") == subs.asr_id(subs.job_lang(d))
        data["lang"] = subs.job_lang(d)     # 지금 받아쓰기 방식으로 만든 자막인지
        data["tr_current"] = data.get("tr") == subs.tr_id() and data.get("post", subs.POST_VER) == subs.POST_VER   # 지금 번역·정리 방식인지
        data.pop("asr_lines", None)
        data.pop("tr_lines", None)
    try:
        fps = float(json.load(open(os.path.join(d, "review.json"), encoding="utf-8")).get("fps") or 0) or None
    except Exception:
        fps = None
    return jsonify(subs=data, state=sub_state.get(jid), lang=subs.job_lang(d), fps=fps)


_tm_lock = threading.Lock()


@app.post("/review/<jid>/subs/final")
def review_subs_final(jid):
    """자막팀이 다 고친 완성 자막(SRT, 프리미어에서 고친 것도)을 올리면 → 이 영상의 자동 자막과 시간으로 짝지어
    '일본어 → 완성 한국어'를 번역 기억에 쌓음 (다음 번역부터 비슷한 줄은 이 표현으로). 완성 자막 시간이 컷 편집 뒤 시간이어도 맞춰 봄"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    f = request.files.get("srt")
    if not f:
        return jsonify(error="완성 자막(SRT) 파일을 골라 주세요"), 400
    import subs, tm, cutedit
    tmp = os.path.join(d, "final_upload.srt")
    f.save(tmp)
    fin = subs._read_srt(tmp)
    if not fin:
        return jsonify(error="자막 줄을 하나도 못 읽었어요 (SRT 파일인지 확인)"), 400
    sj = json.load(open(os.path.join(d, "subs.json"), encoding="utf-8")) if os.path.exists(os.path.join(d, "subs.json")) else {}
    auto = sj.get("lines_orig") or sj.get("lines") or []                  # 사람이 손대기 전 자동 자막
    auto = [l for l in auto if (l.get("src") or "").strip()]
    if not auto:
        return jsonify(error="이 작업에는 자동으로 만든 자막이 없어요"), 400
    cands = [auto]
    try:                                               # 완성 자막이 컷 편집 뒤 시간일 수도 있으니 그 시간으로 옮긴 것도 같이 맞춰 봄
        r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
        cut = (json.load(open(os.path.join(d, "edits.json"), encoding="utf-8")).get("cut") or {})
        if cutedit.has_cut(cut, r["n"]):
            fs = media._fps_str(r["fps"]); D = out_step(r["fps"])
            mp = cutedit.time_map(cut, r["n"], fs, D, _out_fr(fs, D))
            cands.append([dict(l, start=sp[0], end=sp[1]) for l in auto for sp in [mp.span(l["start"], l["end"])] if sp])
    except Exception:
        traceback.print_exc()

    def pair(al):
        out = []
        for x in fin:
            ov = [a for a in al if min(a["end"], x["end"]) - max(a["start"], x["start"]) > 0.3 * min(a["end"] - a["start"], x["end"] - x["start"], 5)]
            if ov:
                out.append({"ja": " ".join(a["src"].strip() for a in ov), "ko": x["src"].replace(" - ", "\n- ").strip(),
                            "ko0": " ".join((a.get("ko") or "").strip() for a in ov)})
        return out
    best = max((pair(c) for c in cands), key=len)
    if not best:
        return jsonify(error="자동 자막과 시간이 맞는 줄이 없어요 (같은 영상의 자막인지 확인)"), 400
    name = os.path.splitext(os.path.basename(f.filename or "final"))[0]
    with _tm_lock:
        tm.add_pairs("final_" + os.path.basename(jid) + "_" + name, best)
    same = sum(1 for p_ in best if p_["ko"].replace("\n", " ").replace("- ", "").strip() == p_["ko0"].strip())
    return jsonify(ok=True, n=len(best), total=len(fin), same=same)


@app.post("/review/<jid>/subs/import")
def review_subs_import(jid):
    """다른 곳에서 고친 한국어 자막(SRT)을 불러와 지금 자막을 바꿈 (방송본부 12/17: 번역 → SRT 추출 → AI 문맥 수정 → 다시 넣기).
    이 프로그램에서 받은 '편집 반영' 자막이면 원본 영상 시간으로 되돌려 맞춤. 줄마다 같은 시간의 일본어 원문을 같이 붙여 둠"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    if _locks(d)["subs"]:
        return jsonify(error="잠긴 작업이에요 (자막) — 잠금을 풀어야 불러올 수 있어요"), 423
    f = request.files.get("srt")
    if not f:
        return jsonify(error="자막(SRT) 파일을 골라 주세요"), 400
    import subs, cutedit
    tmp = os.path.join(d, "import_upload.srt")
    f.save(tmp)
    cues = subs._read_srt(tmp, keep_nl=True)
    if not cues:
        return jsonify(error="자막 줄을 하나도 못 읽었어요 (SRT 파일인지 확인)"), 400
    p = os.path.join(d, "subs.json")
    sj = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    cur = [l for l in (sj.get("lines") or []) if not l.get("del")]

    def ov(x, al):
        return [a for a in al if min(a["end"], x["end"]) - max(a["start"], x["start"]) > 0.3 * min(a["end"] - a["start"], x["end"] - x["start"], 5)]
    cands = [cues]
    try:                                               # 컷 편집 뒤 시간으로 받은 파일이면 원본 시간으로 되돌린 것도 같이 맞춰 봄
        r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
        cut = (json.load(open(os.path.join(d, "edits.json"), encoding="utf-8")).get("cut") or {})
        if cutedit.has_cut(cut, r["n"]):
            fs = media._fps_str(r["fps"]); D = out_step(r["fps"])
            mp = cutedit.time_map(cut, r["n"], fs, D, _out_fr(fs, D))
            back = []
            for x in cues:
                ts = [x["start"] + k * 0.02 for k in range(int((x["end"] - x["start"]) / 0.02) + 1)] + [x["end"] - 0.001]
                vs = [v for v in (mp.inv(t_) for t_ in ts) if v is not None]     # 디졸브·끼운 영상에 걸친 끝은 남는 부분만
                a_, b_ = (vs[0], vs[-1]) if vs else (None, None)
                if a_ is not None and b_ is not None and b_ > a_:
                    back.append(dict(x, start=round(a_, 3), end=round(b_ + 0.001, 3)))
            if back:
                cands.append(back)
    except Exception:
        traceback.print_exc()
    def fit(c):                                        # 지금 자막과 시간이 얼마나 잘 겹치는지 (줄마다 가장 잘 맞는 줄의 겹침 비율 합)
        sc = 0.0
        for x in c:
            best = 0.0
            for a in cur:
                i_ = min(a["end"], x["end"]) - max(a["start"], x["start"])
                if i_ > 0:
                    best = max(best, i_ / (max(a["end"], x["end"]) - min(a["start"], x["start"])))
            sc += best
        return sc
    use = max(cands, key=fit) if cur else cands[0]
    out = []
    for x in use:
        o = ov(x, cur)
        out.append({"start": x["start"], "end": x["end"], "ko": x["src"],
                    "src": " ".join((a.get("src") or "").strip() for a in o).strip(),
                    "lang": (o[0].get("lang") if o else None) or "ja"})
    return jsonify(ok=True, lines=out, total=len(cues), mapped=use is not cues)


@app.post("/review/<jid>/subs")
def review_subs_save(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    if _locks(d)["subs"]:
        return jsonify(error="잠긴 작업이에요 (자막) — 잠금을 풀어야 고칠 수 있어요", locked=True), 423
    body = request.get_json(silent=True) or {}
    lines = body.get("lines")
    if not isinstance(lines, list):
        return jsonify(error="자막 내용이 없어요"), 400
    p = os.path.join(d, "subs.json")
    old = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    if "lines_orig" not in old and old.get("lines"):       # 처음 손대기 전 자막을 남겨 둠 (처음 상태로 되돌리기용)
        old["lines_orig"] = old["lines"]
    def _rec(orig=old.get("lines_orig"), ls=[dict(l) for l in lines]):
        try:                                               # 고친 줄 모으기 (번역 기억 · 받아쓰기 공부 자료) — 뒤에서 (저장은 안 기다림)
            import tm
            with _tm_lock:
                tm.record(os.path.basename(jid), d, orig, ls)
        except Exception:
            traceback.print_exc()
    threading.Thread(target=_rec, daemon=True).start()
    new = {**old, "lines": lines, "edited": True}
    bx = body.get("boxes")
    if isinstance(bx, list):                               # 글 상자 (화면 속 일본어 글자 번역 — 원하는 자리에 입힘)
        new["boxes"] = [b for b in bx if isinstance(b, dict)]
    import socket
    by = socket.gethostname()
    mk = body.get("markers")
    if isinstance(mk, list):                               # 마커 (같이 작업하는 사람끼리 의견) — 처음 단 PC 이름을 남겨 둠
        out = []
        for m in mk:
            try:
                out.append({"t": round(float(m.get("t", 0)), 2), "memo": str(m.get("memo") or "")[:500], "by": str(m.get("by") or by)[:60]})
            except Exception:
                pass
        new["markers"] = sorted(out, key=lambda m: m["t"])
    tmp = p + ".tmp"
    json.dump(new, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, p)
    return jsonify(ok=True, by=by)


@app.post("/review/<jid>/subs/make")
def review_subs_make(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    b = request.get_json(silent=True) or {}
    if b.get("lang") in ("ja", "en"):
        open(os.path.join(d, "sub_lang.txt"), "w", encoding="utf-8").write(b["lang"])
    return jsonify(state=start_subs(jid, r["src"], b.get("profile"), bool(b.get("retranslate")), bool(b.get("fresh"))))


# ---------------- 처음 준비 (설치 후 한 번: 쓸 것만 미리 받아 두기) ----------------
SETUP_P = os.path.join(BASE, "settings", "setup.json")
setup_state = {"running": False, "msg": "", "pct": 0, "error": ""}


def _setup_done():
    try:
        return json.load(open(SETUP_P, encoding="utf-8"))
    except Exception:
        return {}


def _prefetch_asr_models(job):
    """받아쓰기 모델들을 미리 받음 (WhisperJAV가 첫 작업 때 받는 것과 같은 저장 위치)"""
    import subs
    py = subs.ensure_whisperjav(job)
    code = ("import sys\n"
            "for m in ('truststore', 'pip._vendor.truststore'):\n"
            "    try:\n        __import__(m); sys.modules[m].inject_into_ssl(); break\n    except Exception: pass\n"
            "from huggingface_hub import snapshot_download as s\n"
            "for m in ('jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame','Qwen/Qwen3-ForcedAligner-0.6B','litagin/anime-whisper'):\n"
            "    print('받는 중', m, flush=True); s(m)\n")
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", **subs.ssl_env())      # 회사 보안 프로그램이 끼어 있는 PC에서도 받게
    p = subprocess.Popen([py, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, encoding="utf-8", errors="ignore")
    for line in p.stdout:
        if line.startswith("받는 중"):
            subs._log(job, "받아쓰기 모델 " + line.split()[-1] + " 받는 중 (처음 한 번만, 수 GB)")
    if p.wait() != 0:
        raise RuntimeError("받아쓰기 모델을 받지 못했어요 (인터넷 연결을 확인해 주세요)")


def run_setup(what):
    st = setup_state
    st.update(running=True, error="", pct=0)
    done = _setup_done()
    try:
        if what in ("blur", "both"):
            st["msg"] = "블러 모델 받는 중"
            job = {}
            t = threading.Thread(target=ensure_model, args=(job,), daemon=True)
            t.start()
            while t.is_alive():
                st["msg"] = job.get("msg") or st["msg"]
                time.sleep(0.5)
            if not FAKE and not os.path.exists(MODEL_PATH):
                raise RuntimeError("블러 모델을 받지 못했어요")
            done["blur"] = True
            st["pct"] = 30 if what == "both" else 100
        if what in ("subs", "both"):
            import subs
            job = {}
            def watch():
                while st["running"]:
                    if job.get("sub_msg"):
                        st["msg"] = job["sub_msg"]
                    time.sleep(0.5)
            threading.Thread(target=watch, daemon=True).start()
            st["msg"] = "받아쓰기 프로그램 설치 중 (10~30분)"
            _prefetch_asr_models(job)
            st["pct"] = 70
            st["msg"] = "번역 모델 받는 중"
            subs.ensure_translator(job)
            done["subs"] = True
        st.update(pct=100, msg="준비 끝 — 바로 작업할 수 있어요")
    except Exception as e:
        traceback.print_exc()
        st["error"] = str(e)[:500]
    finally:
        done["asked"] = True
        os.makedirs(os.path.dirname(SETUP_P), exist_ok=True)
        json.dump(done, open(SETUP_P, "w", encoding="utf-8"))
        st["running"] = False


INSTALL_P = os.path.join(BASE, "settings", "install.json")


def install_mode():
    """설치할 때 고른 것: both / blur / subs (설치본이 아니면 None = 다 보임)"""
    try:
        m = json.load(open(INSTALL_P, encoding="utf-8")).get("mode")
        return m if m in ("both", "blur", "subs") else None
    except Exception:
        return None


@app.route("/setup", methods=["GET", "POST"])
def setup():
    if request.method == "POST":
        what = (request.get_json(silent=True) or {}).get("what")
        if what == "later":
            d = _setup_done(); d["asked"] = True
            os.makedirs(os.path.dirname(SETUP_P), exist_ok=True)
            json.dump(d, open(SETUP_P, "w", encoding="utf-8"))
        elif what in ("blur", "subs", "both") and not setup_state["running"]:
            threading.Thread(target=run_setup, args=(what,), daemon=True).start()
    return jsonify(done=_setup_done(), state=setup_state, install=install_mode())


# ---------------- 자막 컨셉 (팀 기준: 단어 사전·바꿔 쓰기·말투 메모·받아쓰기 힌트·SRT 예시) ----------------
@app.get("/subtitle-style")
def page_profiles():
    return Response(open(os.path.join(BASE, "profiles.html"), encoding="utf-8").read(), mimetype="text/html")


@app.route("/models", methods=["GET", "POST"])
def models_cfg():
    """자막 모델 고르기 (번역·받아쓰기·목소리 걸러내기) + 모은 훈련 자료 수"""
    import models, tm, subs
    if request.method == "POST":
        b = request.get_json(silent=True) or {}
        if not (b.get("claude_key") or "").strip() and not b.get("claude_key_clear"):
            b.pop("claude_key", None)            # 키 칸을 비워 두면 저장된 키는 그대로
        models.save(b)
        _close_line_tr()                         # 번역 방식이 바뀌었을 수 있으니 한 줄 번역용은 새로 띄우게
    trs = [dict(m, have=bool(m.get("file") and os.path.exists(os.path.join(subs.TR_DIR, m["file"])))) for m in models.TR_MODELS]
    cfg = models.load()
    k = cfg.pop("claude_key", "") or ""
    cfg["claude_key_set"] = ("····" + k[-4:]) if k else ""      # 키는 화면에 다시 보내지 않음 (끝 4자리만)
    return jsonify(cfg=cfg, tr=trs, asr=models.ASR_MODELS, p2=models.PASS2, enh=models.ENHANCERS, eng=models.ENGINES,
                   ban=models.ban_words(), train=tm.stats())


@app.get("/ban-words")
def ban_words():
    """절대 금지어 (자막 화면에서 줄마다 검사)"""
    import models
    return jsonify(words=models.ban_words())


# ---------------- 방송본부 자막과 짝지어 배우기 ----------------
learn_jobs = []          # [{id, name, msg, pct, done, error, n}]


@app.post("/learn-pair")
def learn_pair():
    """방송본부 자막(SRT) + 그 자막과 시간이 맞는 영상(원본이든 편집본이든, 소리만 씀) → 일본어를 받아 적어서
    같은 시간의 방송본부 한국어와 짝지어 '번역 기억'에 쌓음. 자막 만들기와 같은 줄에 서서 하나씩 (그래픽카드를 같이 안 씀)"""
    f = request.files.get("srt")
    path = (request.form.get("path") or "").strip().strip('"')
    vf = request.files.get("video")
    if not f:
        return jsonify(error="방송본부 자막(SRT) 파일을 골라 주세요"), 400
    if not vf and not (path and os.path.isfile(path)):
        return jsonify(error="영상 파일을 고르거나, 영상 파일 위치를 적어 주세요" + (f" (그 위치에 파일이 없어요: {path})" if path else "")), 400
    lid = uuid.uuid4().hex[:8]
    d = os.path.join(BASE, "tmp", "learn_" + lid)
    os.makedirs(d, exist_ok=True)
    srt = os.path.join(d, "hq.srt")
    f.save(srt)
    if vf:
        path = os.path.join(d, os.path.basename(vf.filename) or "video.mp4")
        vf.save(path)
    name = os.path.splitext(os.path.basename(f.filename or "hq"))[0]
    st = {"id": lid, "name": name, "sub_msg": "차례를 기다리는 중 (자막 만들기가 끝나면 시작)", "sub_pct": 0, "done": False, "error": "", "n": 0}
    learn_jobs.append(st)

    def run():
        with sub_lock:
            try:
                import subs, tm, wave
                _close_line_tr()
                _free_gpu()
                cues = subs._read_srt(srt)
                if not cues:
                    raise RuntimeError("SRT 파일에서 자막을 못 읽었어요")
                wav = os.path.join(d, "audio16k.wav")
                subs._log(st, "말소리 꺼내는 중", 1)
                subs.extract_audio(path, wav, st)
                with wave.open(wav) as w:
                    dur = w.getnframes() / float(w.getframerate())
                lines = subs.transcribe(wav, dur, st, None, "ja")
                subs._log(st, "방송본부 자막과 짝짓는 중", 98)
                pairs = []
                for c in cues:
                    ko = re.sub(r"<[^>]+>|\{[^}]*\}", "", c["src"]).strip()
                    ja = " ".join(l["src"] for l in lines
                                  if c["start"] - 0.3 <= (l["start"] + l["end"]) / 2 <= c["end"] + 0.3 and l.get("src"))
                    if ko and ja.strip():
                        pairs.append({"ja": ja.strip(), "ko": ko, "hq": True})
                if not pairs:
                    raise RuntimeError("짝지을 줄이 없어요 — 영상과 자막의 시간이 맞는지 확인해 주세요")
                with _tm_lock:
                    tm.add_pairs(name, pairs)
                st.update(n=len(pairs), sub_msg=f"끝 — 방송본부 자막 {len(cues)}개 중 {len(pairs)}줄을 일본어와 짝지어 배웠어요", sub_pct=100)
            except Exception as e:
                traceback.print_exc()
                st["error"] = str(e)[:300]
            finally:
                st["done"] = True
                shutil.rmtree(d, ignore_errors=True)         # 받아 적은 소리·올린 영상 사본은 지움 (배운 짝만 남김)
    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True, id=lid)


@app.get("/learn-pair")
def learn_pair_list():
    return jsonify([{"id": j["id"], "name": j["name"], "msg": j.get("sub_msg", ""), "pct": j.get("sub_pct", 0), "done": j["done"],
                     "error": j["error"], "n": j["n"]} for j in learn_jobs])


@app.get("/profiles")
def profiles_list():
    import profiles
    return jsonify(profiles.list_profiles())


@app.route("/profiles/<pid>", methods=["GET", "POST"])
def profile_one(pid):
    import profiles
    if request.method == "POST":
        return jsonify(profiles.save(pid, request.get_json(silent=True) or {}))
    return jsonify(profiles.get(pid))


@app.post("/profiles-new")
def profile_new():
    import profiles
    b = request.get_json(silent=True) or {}
    return jsonify(profiles.create((b.get("name") or "새 컨셉").strip()[:40], b.get("copy_from")))


@app.post("/profiles/<pid>/delete")
def profile_delete(pid):
    import profiles
    return jsonify(ok=profiles.delete(pid))


@app.post("/profiles/<pid>/learn")
def profile_learn(pid):
    import profiles
    fs = [f.read() for f in request.files.getlist("files")]
    try:
        return jsonify(profiles.learn(pid, fs))
    except Exception as e:
        return jsonify(error=str(e)[:200]), 400


@app.get("/review/<jid>/timemap")
def review_timemap(jid):
    """자막 화면용: 원본 시각 ↔ 완성본(컷 편집 반영) 시각 — [원본 시작초, 원본 끝초, 완성본 시작초] 조각들 + 완성본 길이 (방송본부 12/28: 자막 화면에서 뺀 구간이 안 보이게)"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    import cutedit
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    ep = os.path.join(d, "edits.json")
    cut = (json.load(open(ep, encoding="utf-8")).get("cut") or {}) if os.path.exists(ep) else {}
    if not cutedit.has_cut(cut, r["n"]):
        return jsonify(marks=None)
    fs = media._fps_str(r["fps"])
    D = out_step(r["fps"])
    mp = cutedit.time_map(cut, r["n"], fs, D, _out_fr(fs, D))
    return jsonify(marks=[[round(a, 6), round(b, 6), round(o, 6)] for a, b, o in mp.marks], total=round(mp.total, 6))


@app.get("/review/<jid>/subs.srt")
def review_subs_srt(jid):
    d = _jdir(jid)
    if not d:
        return "없음", 404
    import subs
    p = os.path.join(d, "subs.json")
    if not os.path.exists(p):
        return "자막이 아직 없어요", 404
    lines = json.load(open(p, encoding="utf-8")).get("lines", [])
    field = "src" if request.args.get("field") == "src" else "ko"
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    tag = ""
    try:                                              # 검수에서 구간을 빼거나 영상을 끼워 넣었으면 그 결과 영상 시간에 맞춤 (?raw=1 이면 원본 시간 그대로)
        import cutedit
        cut = (json.load(open(os.path.join(d, "edits.json"), encoding="utf-8")).get("cut") or {})
        if request.args.get("raw") != "1" and cutedit.has_cut(cut, r["n"]):
            fs = media._fps_str(r["fps"])
            D = out_step(r["fps"])
            mp = cutedit.time_map(cut, r["n"], fs, D, _out_fr(fs, D))
            moved = []
            for l in lines:
                sp = mp.span(l["start"], l["end"])
                if sp and not l.get("del"):
                    moved.append(dict(l, start=sp[0], end=sp[1]))
            lines, tag = moved, "_편집반영"
    except Exception as e:
        print("자막 시간 맞추기 실패 (원본 시간으로 저장):", e, flush=True)
    name = os.path.splitext(os.path.basename(r["src"]))[0] + ("_원문" if field == "src" else "_한국어") + tag + ".srt"
    out = os.path.join(d, name)
    open(out, "w", encoding="utf-8-sig").write(subs.to_srt(lines, field))     # 윈도우 프로그램이 한글을 잘 읽게 BOM 붙임
    return send_file(out, as_attachment=True, download_name=name, mimetype="application/x-subrip")


@app.get("/download/<jid>")
def download(jid):
    j = state.get(jid)
    if not j or not j.get("out"):
        return "아직 없음", 404
    return send_file(j["out"], as_attachment=True)



# ---------------- 검수·수정 화면 ----------------
def _jdir(jid):
    d = os.path.join(JOBS, os.path.basename(jid))
    if not os.path.exists(os.path.join(d, "review.json")):
        return None
    return d


@app.get("/jobs")
def jobs_list():
    out = []
    for jid in os.listdir(JOBS):
        d = os.path.join(JOBS, jid)
        rp = os.path.join(d, "review.json")
        if os.path.exists(rp):
            try:
                r = json.load(open(rp, encoding="utf-8"))
                sp = os.path.join(d, "subs.json")
                try:                                   # 작업 이름 (한 원본에서 나눈 파트를 구분)
                    title = json.load(open(os.path.join(d, "work.json"), encoding="utf-8")).get("title") or ""
                except Exception:
                    title = ""
                out.append({"jid": jid, "name": os.path.basename(r["src"]), "title": title, "t": os.path.getmtime(rp),
                            "sec": round(r["n"] / r["fps"], 1), "edited": _has_edits(d),
                            "subs": os.path.exists(sp), "mode": r.get("mode", "blur")})
            except Exception:
                pass
    out.sort(key=lambda x: -x["t"])
    return jsonify(out[:30])


# ---------- 작업 기록 자동 백업 (방송본부 12/16: jobs 폴더를 지운 뒤 다시 열면 '없는 작업' 오류) ----------
# 작업마다 작업 파일(.fog, 영상 빼고 블러·자막·컷 편집 기록만 · 몇 MB)을 jobs 밖 backup 폴더에 몇 분마다 저장해 둠.
# jobs를 지워도 같은 주소(또는 작업 목록)로 들어오면 백업에서 같은 작업 번호로 되살림 (원본 영상은 NAS 원래 자리에서 찾음)
BACKUP = os.path.join(BASE, "backup")
_bk_seen = {}


def _backup_once():
    import workfile
    os.makedirs(BACKUP, exist_ok=True)
    for jid in os.listdir(JOBS) if os.path.isdir(JOBS) else []:
        d = os.path.join(JOBS, jid)
        if not os.path.exists(os.path.join(d, "review.json")):
            continue
        try:
            mt = max(os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d)
                     if f.lower().endswith((".json", ".txt")) and f not in workfile.SKIP)
        except ValueError:
            continue
        bp = os.path.join(BACKUP, jid + workfile.EXT)
        if _bk_seen.get(jid) == mt or (os.path.exists(bp) and os.path.getmtime(bp) >= mt):
            _bk_seen[jid] = mt
            continue
        try:
            data, parts = workfile.save(d)
            if parts:
                open(bp + ".part", "wb").write(data)
                os.replace(bp + ".part", bp)
            _bk_seen[jid] = mt
        except Exception:
            pass
    cut = time.time() - 90 * 86400                             # 90일 넘게 안 바뀐 백업은 정리
    for f in os.listdir(BACKUP):
        try:
            if os.path.getmtime(os.path.join(BACKUP, f)) < cut:
                os.remove(os.path.join(BACKUP, f))
        except OSError:
            pass


def _backup_loop():
    while True:
        try:
            _backup_once()
        except Exception:
            pass
        time.sleep(120)


def _restore(jid):
    """백업에서 작업 되살리기 → (True, None) 또는 (False, 사람이 읽을 이유)"""
    import workfile, shutil
    jid = os.path.basename(jid)
    bp = os.path.join(BACKUP, jid + workfile.EXT)
    if not os.path.exists(bp):
        return False, "이 작업의 기록(백업)이 없어요."
    try:
        meta, files = workfile.read(open(bp, "rb").read())
    except Exception as e:
        return False, f"백업을 읽지 못했어요: {e}"
    src = workfile.find_src(JOBS, meta, [])
    if not src:
        return False, f"원본 영상을 찾지 못했어요: {meta.get('src') or meta.get('name')}"
    d = os.path.join(JOBS, jid)
    os.makedirs(d, exist_ok=True)
    for f, b in files.items():
        if "/" not in f and "\\" not in f and not os.path.exists(os.path.join(d, f)):
            workfile._write(d, f, b)
    if meta.get("wid") and not os.path.exists(os.path.join(d, "work.json")):
        workfile.put_work(d, {"wid": meta["wid"], "title": meta.get("title", ""), "credits": {}})
    if not os.path.exists(os.path.join(d, "review.json")):
        return False, "백업에 작업 정보가 없어요."
    workfile._fix_review(d, src, os.path.getsize(src))
    return True, None


def _gone_page(jid, why):
    return Response(f"""<!doctype html><meta charset=utf-8><title>작업을 열 수 없어요</title>
<body style="font-family:sans-serif;background:#1c1917;color:#e7e5e4;padding:40px;line-height:1.7">
<h2>이 작업은 이 PC에서 지워졌어요</h2><p>{why}</p>
<p>작업 파일(.fog)이 있으면 첫 화면의 <b>[작업 파일 열기]</b>로 다시 열 수 있어요.</p>
<p><a href="/" style="color:#fbbf24">첫 화면으로</a></p></body>""", status=404, mimetype="text/html")


@app.get("/review/<jid>")
def review_page(jid):
    if not _jdir(jid):
        ok, why = _restore(jid)
        if not ok:
            return _gone_page(jid, why)
    return Response(open(os.path.join(BASE, "review.html"), encoding="utf-8").read(), mimetype="text/html")


@app.get("/review/<jid>/subtitles")
def subs_page(jid):
    if not _jdir(jid):
        ok, why = _restore(jid)
        if not ok:
            return _gone_page(jid, why)
    return Response(open(os.path.join(BASE, "subs.html"), encoding="utf-8").read(), mimetype="text/html")


@app.get("/review/<jid>/data")
def review_data(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    ep = os.path.join(d, "edits.json")
    sg, bp = os.path.join(d, "segments.json"), os.path.join(d, "blur_plan.json")
    return jsonify(meta={k: r[k] for k in ("W", "H", "fps", "n")} | {"params": r.get("params", {}), "name": os.path.basename(r["src"]),
                                                                    "mode": r.get("mode", "blur")},
                   segments=json.load(open(sg)) if os.path.exists(sg) else {},
                   plan=json.load(open(bp)) if os.path.exists(bp) else [],
                   edits=json.load(open(ep)) if os.path.exists(ep) else {"segs": {}, "added": []})


def _mosaic_hulls(d):
    """프레임마다 원본 모자이크 자리(볼록 껍질, 점 12개 이하) — 검수 화면에서 '고친 블러 밖으로 삐져나오나'를 바로 계산하려고"""
    pp = os.path.join(d, "polys.json")
    if not os.path.exists(pp):
        return []
    cp = os.path.join(d, "mos_hulls.json")
    try:
        if os.path.getmtime(cp) >= os.path.getmtime(pp):
            return json.load(open(cp))
    except OSError:
        pass
    out = []
    for fr in json.load(open(pp)):
        hs = []
        for poly in fr or []:
            a = np.array(poly, np.float32).reshape(-1, 2)
            if len(a) < 3:
                continue
            h = cv2.convexHull(a).reshape(-1, 2)
            if len(h) > 12:
                h = cv2.approxPolyDP(h.reshape(-1, 1, 2), 2.0, True).reshape(-1, 2)
            hs.append([[int(round(x)), int(round(y))] for x, y in h])
        out.append(hs)
    try:
        json.dump(out, open(cp, "w"), separators=(",", ":"))
    except OSError:
        pass
    return out


PLAYABLE = (".mp4", ".m4v", ".webm")


def _need_proxy(src, H=None):
    """검수 화면에 원본 대신 가벼운 미리보기(540p)를 쓸지: 브라우저가 못 트는 형식이거나, 1080p보다 큰 영상
    (4K 원본을 그대로 틀면 프레임을 옮길 때마다 0.2초씩 늦게 따라옴)"""
    if os.path.splitext(src)[1].lower() not in PLAYABLE:
        return True
    if H is None:
        try:
            c_ = cv2.VideoCapture(src); H = int(c_.get(cv2.CAP_PROP_FRAME_HEIGHT)); c_.release()
        except Exception:
            H = 0
    return int(H or 0) > 1080
proxy_state = {}


def _audio_args(src, idx):
    """원본의 소리를 검수용 미리보기에 넣는 ffmpeg 인자 (소리가 없으면 빈 목록).
    방송용 MXF는 왼쪽·오른쪽이 따로 된 모노 트랙이 많아서, 첫 두 트랙이 모노면 합쳐서 스테레오로 만듦"""
    try:
        err = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", src], capture_output=True, text=True,
                             encoding="utf-8", errors="ignore").stderr
    except Exception:
        return []
    auds = [l for l in err.splitlines() if "Stream #" in l and "Audio:" in l]
    if not auds:
        return []
    mono = lambda l: "mono" in l or "1 channels" in l
    tail = ["-c:a", "aac", "-b:a", "160k", "-ac", "2", "-ar", "48000"]
    if len(auds) >= 2 and mono(auds[0]) and mono(auds[1]):
        return ["-filter_complex", f"[{idx}:a:0][{idx}:a:1]amerge=inputs=2[aud]", "-map", "[aud]"] + tail
    return ["-map", f"{idx}:a:0"] + tail


def _proxy_job(jid, src, dst, n, h=540):
    """브라우저가 바로 못 트는 영상(MXF 등)은 검수용 가벼운 미리보기 영상(소리 포함)을 만듦 (프레임 수·속도는 그대로)"""
    tmp = dst + ".part.mp4"
    try:
        # 그래픽카드 인코더가 되면 그걸로 (방송본부 12/16: NAS 영상 미리보기 만들기가 너무 오래 걸림 — CPU보다 몇 배 빠름)
        gpu = encoder_args()[0][1] == "h264_nvenc"
        venc = (["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "28" if h <= 540 else "21", "-b:v", "0", "-g", "15"] if gpu
                else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26" if h <= 540 else "20", "-g", "15"])
        p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-progress", "pipe:1", "-hwaccel", "auto", "-i", src, "-map", "0:v:0",
                              "-vf", f"scale=-2:{h}"] + venc + ["-pix_fmt", "yuv420p"] + _audio_args(src, 0) + [tmp],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        for line in p.stdout:
            if line.startswith("frame="):
                try:
                    proxy_state[jid] = min(99, int(line.split("=")[1]) * 100 // max(n, 1))
                except Exception:
                    pass
        if p.wait() == 0:
            os.replace(tmp, dst)
            proxy_state[jid] = 100
        else:
            proxy_state[jid] = -1
    except Exception:
        traceback.print_exc()
        proxy_state[jid] = -1


audio_state = {}
_proxy_busy = {}


def _audio_job(jid, src, px, dst):
    """예전에 소리 없이 만든 미리보기에 원본 소리만 붙임 (영상은 다시 안 만들고 그대로 복사해서 빠름)"""
    tmp = dst + ".part.mp4"
    try:
        aa = _audio_args(src, 1)
        if not aa:
            audio_state[jid] = -1                 # 원본에 소리가 없음
            return
        r = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", px, "-i", src, "-map", "0:v:0", "-c:v", "copy"]
                           + aa + [tmp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            os.replace(tmp, dst)
            audio_state[jid] = 100
        else:
            audio_state[jid] = -1
    except Exception:
        traceback.print_exc()
        audio_state[jid] = -1


def _hq_ok(d):
    """검수 화면용 고화질(1080p) 미리보기로 쓸 수 있는 분석용 사본이 있는지 (키 간격이 짧게 만들어진 것만 — 예전 것은 옮길 때 늦어서 안 씀)"""
    try:
        a = json.load(open(os.path.join(d, "ana.json")))
        return int(a.get("g", 999)) <= 15 and os.path.exists(os.path.join(d, "ana.mp4"))
    except Exception:
        return False


def _start_hq(jid, src, d):
    """분석용 사본(1080p, 거의 원본 화질)에 원본 소리를 붙여 검수 미리보기(proxy_hq.mp4)로 만듦 — 영상은 그대로 복사라 금방"""
    if not _hq_ok(d) or os.path.exists(os.path.join(d, "proxy_hq.mp4")) or (jid + ":hq") in audio_state:
        return
    audio_state[jid + ":hq"] = 0
    threading.Thread(target=_audio_job, args=(jid + ":hq", src, os.path.join(d, "ana.mp4"), os.path.join(d, "proxy_hq.mp4")), daemon=True).start()


def _has_edits(d):
    """검수에서 실제로 고친 게 있는지 (검수 화면을 열기만 해도 빈 고침 파일이 생겨서 파일이 있는지만으로는 안 됨)"""
    try:
        e = json.load(open(os.path.join(d, "edits.json"), encoding="utf-8"))
        c = e.get("cut") or {}
        return bool(e.get("segs") or e.get("added") or c.get("cuts") or c.get("ins"))
    except Exception:
        return False


def _blurred_out(d, r):
    """이 작업의 가장 최근 블러 결과 영상 (수정본 > 처음 결과). 자막 입힌 것(_sub)은 빼고"""
    base = os.path.splitext(os.path.basename(r["src"]))[0]
    c = []
    for f in os.listdir(d):
        stem, ext = os.path.splitext(f)
        if stem in (base + "_fix", base + "_cover") and ext.lower() in VIDEO_EXT:
            c.append(os.path.join(d, f))
    if r.get("out") and os.path.exists(os.path.join(d, r["out"])):
        c.append(os.path.join(d, r["out"]))
    try:                                              # 저장 폴더를 따로 정해 둔 경우 그쪽에 만든 결과
        for p in json.load(open(os.path.join(d, "out_paths.json"), encoding="utf-8")):
            stem = os.path.splitext(os.path.basename(p))[0]
            if os.path.exists(p) and not stem.endswith("_sub") and "_sub_" not in stem:
                c.append(p)
    except Exception:
        pass
    try:                                              # 구간을 빼거나 영상을 끼워 넣은 결과는 시간이 달라서 자막 미리보기에 못 씀
        cut = {os.path.normcase(os.path.abspath(x)) for x in json.load(open(os.path.join(d, "cut_outs.json"), encoding="utf-8"))}
        c = [x for x in c if os.path.normcase(os.path.abspath(x)) not in cut]
    except Exception:
        pass
    return max(c, key=os.path.getmtime) if c else None


@app.get("/review/<jid>/video-status")
def review_video_status(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    if request.args.get("blur"):                      # 자막 화면: 블러 처리된 결과 영상으로 미리보기
        bo = _blurred_out(d, r)
        if not bo:
            return jsonify(ready=False, none=True)
        pb, key = os.path.join(d, "proxy_blur.mp4"), jid + ":blur"
        if os.path.exists(pb) and os.path.getmtime(pb) >= os.path.getmtime(bo):
            return jsonify(ready=True)
        if proxy_state.get(key) == -1 and not _proxy_busy.get(key):
            return jsonify(ready=False, failed=True)           # 만들기 실패 → 원본 미리보기 그대로
        if not _proxy_busy.get(key):
            _proxy_busy[key] = True
            proxy_state[key] = 0

            def go(k=key, s=bo, dst=pb):
                try:
                    _proxy_job(k, s, dst, r["n"] // out_step(r["fps"]))   # 결과 영상은 30fps라 장 수가 반
                finally:
                    _proxy_busy[k] = False
            threading.Thread(target=go, daemon=True).start()
        return jsonify(ready=False, pct=proxy_state.get(key, 0), failed=proxy_state.get(key) == -1 and not _proxy_busy.get(key))
    if not _need_proxy(r["src"], r.get("H")):
        return jsonify(ready=True, audio="ok")
    if os.path.exists(os.path.join(d, "proxy_hq.mp4")):
        return jsonify(ready=True, audio="ok", hq=True)
    _start_hq(jid, r["src"], d)
    if _hq_ok(d) and audio_state.get(jid + ":hq") == -1:      # 원본에 소리가 없음 → 고화질 사본 그대로
        return jsonify(ready=True, audio="none", hq=True)
    pav, px = os.path.join(d, "proxy_av.mp4"), os.path.join(d, "proxy.mp4")
    if os.path.exists(pav):
        return jsonify(ready=True, audio="ok")
    if os.path.exists(px):                      # 소리 없는 예전 미리보기 → 소리만 붙이는 중
        if jid not in audio_state:
            audio_state[jid] = 0
            threading.Thread(target=_audio_job, args=(jid, r["src"], px, pav), daemon=True).start()
        return jsonify(ready=True, audio="none" if audio_state.get(jid) == -1 else "pending")
    if jid not in proxy_state:
        proxy_state[jid] = 0
        hh = min(1080, int(r.get("H") or 1080)) if r.get("mode") == "edit" else 540   # 컷 편집 먼저: 이 미리보기만 쓰니까 1080p 고화질로
        threading.Thread(target=_proxy_job, args=(jid, r["src"], pav, r["n"], hh), daemon=True).start()
    return jsonify(ready=False, pct=proxy_state.get(jid, 0))


@app.get("/review/<jid>/video")
def review_video(jid):
    d = _jdir(jid)
    if not d:
        return "없음", 404
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    if request.args.get("blur") and os.path.exists(os.path.join(d, "proxy_blur.mp4")):
        return send_file(os.path.join(d, "proxy_blur.mp4"), conditional=True, mimetype="video/mp4")
    if _need_proxy(r["src"], r.get("H")):
        hq = ["proxy_hq.mp4"] + (["ana.mp4"] if _hq_ok(d) and audio_state.get(jid + ":hq") == -1 else [])
        for nm in hq + ["proxy_av.mp4", "proxy.mp4"]:
            px = os.path.join(d, nm)
            if os.path.exists(px):
                return send_file(px, conditional=True, mimetype="video/mp4")
    return send_file(r["src"], conditional=True)


_rv_cache = {}


@app.post("/review/<jid>/frame/<int:f>")
def review_frame(jid, f):
    """멈춘 화면용: 수정본과 똑같은 방식으로 이 프레임에 블러를 그려서 돌려줌 (화면 = 결과물)"""
    d = _jdir(jid)
    if not d:
        return "없음", 404
    import cover2
    c = _rv_cache.get(jid)
    if c is None:
        r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
        c = {"r": r, "polys": json.load(open(os.path.join(d, "polys.json"))), "cap": None, "pos": -1, "lock": threading.Lock()}
        _rv_cache.clear()
        _rv_cache[jid] = c
    r = c["r"]
    ells = (request.get_json(silent=True) or {}).get("ells", [])
    with c["lock"]:
        for k, v in r.get("params", {}).items():
            if k in ("BLUR_FRAC", "FEATHER_W", "FEATHER_PX", "FEATHER_MAX", "FILL_KEEP"):
                (k in cover2.FIXED) or setattr(cover2, k, v)
        W, H = r["W"], r["H"]
        if "info" not in c:                           # 저장 때와 똑같이: 원본 형식(YUV) 그대로 풀어서 같은 함수로 블러를 칠함
            c["info"] = media.probe(r["src"])
            c["fmt"] = media.compose_fmt(c["info"])
            c["t0"] = c["info"].get("t0", 0.0)
            c["table"] = _load_table(d)
        info, fmt = c["info"], c["fmt"]
        fsz = media.frame_bytes(fmt, W, H)
        if c["cap"] is None or f != c["pos"] + 1:   # 바로 다음 프레임이 아니면 그 자리부터 다시 풂 (그리기 단계와 같은 방식)
            if c["cap"] is not None:
                c["cap"].close()
            c["cap"] = Dec(r["src"], f, max(1, r["n"] - f), W, H, r["fps"], fmt, fsz, t0=c["t0"], table=c["table"])
        got = c["cap"].read()
        ok = got is not None and got[0] == f
        buf = got[1] if ok else b""
        c["pos"] = f if ok else -1
        if not ok:
            c["cap"] = None
    if not ok:
        return "프레임을 못 읽음", 500
    yf = media.YuvFrame(buf, fmt, W, H, info["matrix"], info["range"])
    cover2.Painter().paint_yuv(yf, [tuple(e) for e in ells], c["polys"][f] if f < len(c["polys"]) else [])
    out = yf.bgr(0, 0, W, H)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


CLIPS = os.path.join(BASE, "clips")      # 공통 영상(오프닝·클로징·중간 삽입) 모아 두는 곳 — 한 번 올리면 모든 작업에서 골라 씀


@app.get("/clips")
def clips_list():
    """끼워 넣을 수 있는 영상: 공통 영상 + 완성된 작업 결과물 (블러·자막이 이미 들어간 것)"""
    out = []
    os.makedirs(CLIPS, exist_ok=True)
    for f in sorted(os.listdir(CLIPS)):
        p = os.path.join(CLIPS, f)
        if f.lower().endswith(VIDEO_EXT) and os.path.isfile(p):
            out.append({"kind": "clip", "name": f, "path": p})
    me = request.args.get("jid", "")
    rows = []
    for jid in os.listdir(JOBS):
        d = os.path.join(JOBS, jid)
        if jid == me or not os.path.isdir(d):
            continue
        try:
            ps = [x for x in json.load(open(os.path.join(d, "out_paths.json"), encoding="utf-8")) if os.path.isfile(x)]
        except Exception:
            ps = []
        for f in os.listdir(d):                       # 저장 폴더를 안 정했으면 결과는 작업 폴더 안에
            if re.search(r"_(cover|fix|sub)[^/\\]*$", os.path.splitext(f)[0]) and f.lower().endswith(VIDEO_EXT) and ".editing" not in f:
                ps.append(os.path.join(d, f))
        for x in set(ps):
            rows.append({"kind": "job", "name": os.path.basename(x), "path": os.path.abspath(x), "t": os.path.getmtime(x), "jid": jid})
    rows.sort(key=lambda x: -x["t"])
    return jsonify(out + rows[:40])


@app.post("/clips/pick")
def clips_pick():
    """끼워 넣을 영상을 파일 고르기 창으로 (NAS 어느 폴더든) — 복사하지 않고 그 자리 그대로 씀 (방송본부 12/16: 끌어 올리면 너무 오래 걸림)"""
    s_ = _app_set()
    try:
        p = _win_file_dialog(False, "끼워 넣을 영상 고르기 (NAS 그대로 — 복사 안 함)", s_.get("clip_dir") or "", "",
                             "영상 (*.mxf;*.mp4;*.mov;*.mts;*.m2ts;*.ts;*.avi;*.mkv)|*.mxf;*.mp4;*.mov;*.mts;*.m2ts;*.ts;*.avi;*.mkv|모든 파일 (*.*)|*.*")
    except Exception as e:
        return jsonify(error=f"파일 고르는 창을 못 띄웠어요: {e}"), 500
    if not p:
        return jsonify(cancel=True)
    s_["clip_dir"] = os.path.dirname(p)
    _put_set(s_)
    return jsonify(kind="path", name=os.path.basename(p), path=p)


@app.post("/clips")
def clips_add():
    """공통 영상 올리기 (파일) 또는 경로 확인 (path)"""
    os.makedirs(CLIPS, exist_ok=True)
    path = (request.form.get("path") or "").strip().strip('"')
    if path:
        if not os.path.isfile(path):
            return jsonify(error="그 경로에 파일이 없어요: " + path), 400
        return jsonify(kind="path", name=os.path.basename(path), path=os.path.abspath(path))
    f = request.files.get("file")
    if not f:
        return jsonify(error="파일이 없어요"), 400
    nm = os.path.basename(f.filename or "clip.mp4")
    p = os.path.join(CLIPS, nm)
    f.save(p + ".part")
    os.replace(p + ".part", p)
    return jsonify(kind="clip", name=nm, path=p)


@app.post("/review/<jid>/ins-job")
def review_ins_job(jid):
    """끼워 넣을 영상의 블러 작업을 만듦 → 그 작업 번호 (끼워 넣은 영상도 검수 화면에서 블러를 넣고 고칠 수 있게)"""
    if not _jdir(jid):
        return jsonify(error="없는 작업"), 404
    path = ((request.get_json(silent=True) or {}).get("path") or "").strip()
    if not path or not os.path.isfile(path):
        return jsonify(error="끼워 넣을 영상 파일이 없어요: " + path), 400
    return jsonify(jid=_ins_job(path, os.path.basename(jid)))


def _ins_info(it):
    """끼워 넣은 영상 하나의 길이·상태 (블러 작업이 있으면 그 상태)"""
    p, cj = it.get("path") or "", it.get("jid")
    o = {"at": int(it.get("at", 0)), "name": it.get("name") or os.path.basename(p), "path": p, "jid": cj, "sec": 0.0, "status": "none"}
    cd = _jdir(cj) if cj else None
    if cd:
        try:
            r = json.load(open(os.path.join(cd, "review.json"), encoding="utf-8"))
            o["sec"] = r["n"] / r["fps"]
        except Exception:
            pass
    if not o["sec"] and os.path.isfile(p):
        try:                                       # 블러 작업이 아직 없으면 원본 파일 정보 (검수 화면에서 원본 그대로 미리보기)
            import cutedit
            o["sec"] = cutedit._info(p)["dur"]
            mi = media.probe(p)
            o.update(fps=mi["fps"], W=mi["W"], H=mi["H"], n=max(1, int(round(o["sec"] * mi["fps"]))))
        except Exception:
            pass
    j = state.get(cj) if cj else None
    if j and not j.get("done"):
        o.update(status="busy", pct=j.get("pct", 0), msg=j.get("msg", ""))
    elif j and j.get("error"):
        o.update(status="error", msg=str(j.get("error"))[:200])
    elif cd:
        o["status"] = "ready"
    elif cj:
        o["status"] = "error"
        o["msg"] = "블러 작업이 끝나지 않았어요 (생성기를 껐다 켰으면 다시 끼워 넣어 주세요)"
    return o


@app.get("/review/<jid>/sequence")
def review_sequence(jid):
    """본편 + 끼워 넣은 영상 순서표 (검수 화면 위쪽 전체 보기에 같이 그림). 끼워 넣은 영상 작업이면 그 본편 기준으로"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    me = os.path.basename(jid)
    try:
        parent = json.load(open(os.path.join(d, "parent.json")))["parent"]
        if _jdir(parent):
            me, d = parent, _jdir(parent)
    except Exception:
        pass
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    try:
        cut = (json.load(open(os.path.join(d, "edits.json"), encoding="utf-8")).get("cut") or {})
    except Exception:
        cut = {}
    return jsonify(main={"jid": me, "n": r["n"], "fps": r["fps"], "name": os.path.basename(r["src"])},
                   cuts=cut.get("cuts", []), ins=[_ins_info(it) for it in cut.get("ins", [])])


@app.get("/review/<jid>/insfile/<int:k>")
def review_insfile(jid, k):
    """끼워 넣은 영상 원본 (블러 작업이 아직 없을 때 검수 화면 미리보기용)"""
    d = _jdir(jid)
    if not d:
        return "없음", 404
    try:
        it = json.load(open(os.path.join(d, "edits.json"), encoding="utf-8"))["cut"]["ins"][k]
    except Exception:
        return "없음", 404
    p = it.get("path") or ""
    if not os.path.isfile(p):
        return "없음", 404
    return send_file(p, conditional=True)


def _clip_out(cd, job):
    """끼워 넣은 영상 작업의 결과 (검수에서 고쳤으면 그 수정본을 지금 만들어서, 아니면 처음 블러 결과)"""
    if _has_edits(cd):
        return _fix_one(cd, job, False, sub=True)
    return _blurred_out(cd, json.load(open(os.path.join(cd, "review.json"), encoding="utf-8")))


@app.post("/review/<jid>/generate")
def review_generate(jid):
    """컷 편집 먼저 한 작업: 이대로 블러·자막 만들기 (뺀 구간은 원본 모자이크 찾기·받아쓰기를 건너뜀)"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    if r.get("mode") != "edit":
        return jsonify(error="이미 만든 작업이에요"), 400
    if _busy(jid):
        return jsonify(error="만드는 중이에요"), 400
    try:
        pend = json.load(open(os.path.join(d, "pending.json"), encoding="utf-8"))
    except Exception:
        pend = {}
    try:
        cut = (json.load(open(os.path.join(d, "edits.json"), encoding="utf-8")).get("cut") or {})
    except Exception:
        cut = {}
    import cutedit
    rs = cutedit.norm(cut, r["n"])
    fps = float(r["fps"])
    json.dump({"frames": rs, "sec": [[a / fps, (b + 1) / fps] for a, b in rs]}, open(os.path.join(d, "skip.json"), "w", encoding="utf-8"))
    mode = pend.get("mode", "both")
    src = r["src"]
    if mode == "subs":                                  # 자막만
        r["mode"] = "subs"
        json.dump(r, open(os.path.join(d, "review.json"), "w", encoding="utf-8"), ensure_ascii=False)
        state[jid] = {"pct": 100, "msg": "자막만 만들기", "done": True, "name": os.path.basename(src), "added": time.time(),
                      "main": True, "mode": "subs"}
        start_subs(jid, src, pend.get("profile"))
        return jsonify(ok=True, job=jid, mode="subs")
    params = dict(pend, subs="1" if mode == "both" else "0", nosave="1", skip=json.dumps(rs))
    state[jid] = {"pct": 0, "msg": "앞 작업이 끝나길 기다리는 중", "done": False, "name": os.path.basename(src),
                  "added": time.time(), "main": True, "subs_on": mode == "both", "from_edit": True}
    threading.Thread(target=run_job, args=(jid, src, params), daemon=True).start()
    return jsonify(ok=True, job=jid, mode=mode)


def _locks(d):
    """작업 잠금 {blur: bool, subs: bool} — 작업이 끝나면 다른 작업자가 실수로 못 고치게 (방송본부 12/16). 작업 파일로 같이 넘어감"""
    import workfile
    lk = (workfile.work(d).get("lock") or {})
    return {k: bool((lk.get(k) or {}).get("on")) for k in ("blur", "subs")}


@app.get("/review/<jid>/lock")
def lock_get(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    return jsonify(_locks(d))


@app.post("/review/<jid>/lock")
def lock_set(jid):
    import workfile
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    b = request.get_json(silent=True) or {}
    part = b.get("part")
    if part not in ("blur", "subs"):
        return jsonify(error="잠글 부분이 이상해요"), 400
    w = workfile.work(d)
    me = _me()
    w.setdefault("lock", {})[part] = {"on": bool(b.get("on")), "at": time.time(), "by": me["name"] or me["pc"]}
    workfile.put_work(d, w)
    return jsonify(_locks(d))


@app.post("/review/<jid>/edits")
def review_save(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    if _locks(d)["blur"]:
        return jsonify(error="잠긴 작업이에요 (블러·컷 편집) — 잠금을 풀어야 고칠 수 있어요", locked=True), 423
    json.dump(request.get_json(force=True), open(os.path.join(d, "edits.json"), "w"))
    return jsonify(ok=True)


def _fix_sig(d, burn):
    """수정본을 만든 재료 (고친 내용·자막·블러 계획) — 같으면 다시 만들 필요 없음"""
    import hashlib
    import deliver
    h = hashlib.sha1((b"burn" if burn else b"plain") + deliver.VER.encode())
    for f in ("edits.json", "subs.json", "blur_plan.json", "segments.json", "review.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            h.update(f.encode() + open(p, "rb").read())
    if burn:                                       # 자막 모양·글꼴이 바뀌면 예전 수정본을 다시 쓰지 않음 (방송본부 12/18: 화면과 결과 자막 모양이 다름)
        import subrender
        stl = subrender.load_style()
        fp = subrender.font_path(stl.get("font", ""))
        h.update(json.dumps([stl, fp, os.path.getmtime(fp) if os.path.exists(fp) else 0], sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def run_fix(fid, d, burn=False, rng=None):
    job = state[fid]
    if run_lock.locked():
        job["msg"] = "앞 작업이 끝나길 기다리는 중"
    with run_lock:
        job["msg"] = "수정본 만드는 중"
        os.environ["MOSAIC_FULL"] = "1" if night["on"] else "0"
        try:
            t0 = time.time()
            times = {}
            sig, sp = _fix_sig(d, burn), os.path.join(d, "fix_sig.json")
            last = {}
            try:
                last = json.load(open(sp, encoding="utf-8"))
            except Exception:
                pass
            if rng and last.get("sig") == sig and os.path.isfile(last.get("out", "")):   # 고친 게 없으면 만들어 둔 수정본에서 바로 자름
                frames, fps, op = last.get("frames", 0), last.get("fps", 0), last["out"]
                job["msg"] = "만들어 둔 수정본에서 구간을 잘라요"
            else:
                frames, fps, op = _fix_one(d, job, burn, times=times)
                try:
                    json.dump({"sig": sig, "out": op, "frames": frames, "fps": fps, "loud": job.get("loud")}, open(sp, "w", encoding="utf-8"))
                except Exception:
                    pass
            if rng:
                import deliver
                if not op.lower().endswith(".mxf"):
                    raise RuntimeError("구간 내보내기는 납품 형식(MXF) 수정본에서만 돼요")
                op = deliver.cut(op, rng[0], rng[1], job, _run_prog)
                _note_out(d, op)
            job.update(pct=100, msg="완료", done=True, out=op,
                       report={"frames": frames, "fps": fps, "sec": round(time.time() - t0, 1), "fix": True,
                               "out_fmt": times.get("out_fmt", ""), "out_name": os.path.basename(op), "times": times,
                               "loud": job.get("loud") or last.get("loud")})
        except Exception as e:
            traceback.print_exc()
            job.update(error=str(e)[:300], done=True, msg="오류")


def _fix_one(d, job, burn=False, times=None, sub=False):
    """한 작업의 수정본을 만듦 (run_lock 안에서). sub=True면 본편에 끼워 넣을 영상 → 결과 경로만 돌려줌"""
    import cover2
    times = {} if times is None else times
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    for k, v in r.get("params", {}).items():
        (k in cover2.FIXED) or setattr(cover2, k, v)
    n, fps = r["n"], r["fps"]
    _set_hw(r["src"], job)
    blur = os.path.exists(os.path.join(d, "blur_plan.json"))
    ep = os.path.join(d, "edits.json")
    edits = json.load(open(ep)) if os.path.exists(ep) else {}
    if blur:
        ells = json.load(open(os.path.join(d, "blur_plan.json")))
        segtab = {int(k): v for k, v in json.load(open(os.path.join(d, "segments.json"))).items()}
        ells = cover2.apply_edits(ells, segtab, edits, n)
        polys = json.load(open(os.path.join(d, "polys.json")))
    else:                                          # 자막만 작업: 블러 없이 원본에 자막만
        ells, polys = [[] for _ in range(n)], [[] for _ in range(n)]
    subs_ = None
    if burn:
        import subrender
        cues = subrender.cues_of(os.path.join(d, "subs.json"))
        if not cues:
            raise RuntimeError("입힐 한국어 자막이 없어요")
        subs_ = {"cues": cues, "style": subrender.load_style()}
    out = os.path.join(d, os.path.splitext(os.path.basename(r["src"]))[0] + ("_fix" if blur else "") + ("_sub" if burn else "")
                       + ("" if (blur or burn) else "_cut") + os.path.splitext(r["src"])[1])   # 컷만 반영: 원본과 같은 이름이 되지 않게
    import cutedit
    cut = dict(edits.get("cut") or {})
    if not sub and cut.get("ins"):                 # 끼워 넣을 영상에 블러 작업이 있으면 그 결과(블러 들어간 것)를 끼워 넣음
        ins = []
        for it in cut["ins"]:
            it = dict(it)
            cd = _jdir(it["jid"]) if it.get("jid") and not it.get("off") else None   # 꺼 둔 영상은 블러를 입힐 필요 없음
            if cd:
                job["msg"] = "끼워 넣을 영상 블러 반영 중: " + (it.get("name") or "")
                p_ = _clip_out(cd, job)
                if p_ and os.path.isfile(p_):
                    it["path"] = p_
            ins.append(it)
        cut["ins"] = ins
    edit_on = cutedit.has_cut(cut, n)
    res, KP = paint_save(r["src"], ells, polys, out, job, n, r["W"], r["H"], fps, r.get("params", {}), 0, 90 if edit_on else 99,
                         times=times, subs=subs_)
    frames = sum(x[1] for x in res)
    op = times.get("out_path", out)
    if cutedit.layer_list(cut, n, fps):            # 위 트랙(다른 장면의 OAP·소리 겹치기): 컷 편집보다 먼저, 원래 시간대에서 (방송본부 12/23 11번)
        t1 = time.time()
        info_, fmt_, enc_, _, genc_, D_, ofr_ = _save_enc(r["src"])
        cutedit.apply_layers(op, cut, n, fps, ofr_, enc_, fmt_, r["W"], r["H"], info_, job, _run_prog)
        times["layers"] = round(time.time() - t1, 1)
    if edit_on:                                    # 컷 편집: 블러·자막을 다 입힌 뒤 마지막에 빼고 끼워 넣음 (자막도 같이 잘리고 밀림)
        t1 = time.time()
        info_, fmt_, enc_, _, genc_, D_, ofr_ = _save_enc(r["src"])
        cutedit.apply(op, cut, n, D_, ofr_, enc_, fmt_, r["W"], r["H"], info_, job, _run_prog, hw=bool(genc_) and _hw_for(r["src"]))
        times["cut_edit"] = round(time.time() - t1, 1)
    if not sub and os.environ.get("MOSAIC_DELIVER") != "0":   # 마지막: 무조건 납품 형식(MXF · MPEG-2 HD)으로 (작업 영상이 mp4·mov여도)
        import deliver
        t1 = time.time()
        op = deliver.make(op, job, _run_prog)
        times.update(out_fmt=deliver.FMT_NOTE, out_path=op, deliver=round(time.time() - t1, 1))
        _note_out(d, op)
    _note_cut(d, op, edit_on)
    if sub:
        return op
    return frames, fps, op


@app.post("/review/<jid>/scenes")
def review_scenes(jid):
    """장면 편집 탐지: 본편에서 장면이 바뀌는 자리(프레임)를 찾음 → 검수 화면이 그 자리를 나눔(편집 추가). 진행은 /status/<id>"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    sid = os.path.basename(jid) + "_scenes_" + uuid.uuid4().hex[:4]
    state[sid] = {"pct": 0, "msg": "장면 바뀌는 자리 찾는 중", "done": False, "kind": "scenes"}

    def run():
        job = state[sid]
        try:
            fps, n = float(r["fps"]), int(r["n"])
            cmd = [ffmpeg_exe(), "-hide_banner", "-i", r["src"], "-an", "-sn",
                   "-vf", "scale=320:-2,select='gt(scene,0.35)',showinfo", "-f", "null", "-"]
            res = _run_prog(cmd, n / fps, job, "장면 바뀌는 자리 찾는 중")
            fs = []
            for m in re.finditer(r"pts_time:\s*([\d.]+)", res.stderr.decode("utf-8", "ignore")):
                f = int(round(float(m.group(1)) * fps))
                if 0 < f < n and (not fs or f - fs[-1] >= max(1, round(fps / 2))):   # 0.5초 안에 또 바뀐 건 하나로
                    fs.append(f)
            job.update(pct=100, done=True, msg="완료", frames=fs)
        except Exception as e:
            traceback.print_exc()
            job.update(error=str(e)[:300], done=True, msg="오류")
    threading.Thread(target=run, daemon=True).start()
    return jsonify(job=sid)


@app.post("/review/<jid>/render")
def review_render(jid):
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    data = request.get_json(silent=True)
    if data is not None:
        json.dump(data, open(os.path.join(d, "edits.json"), "w"))
    burn = request.args.get("burn") == "1"
    rng = None
    if request.args.get("a") is not None and request.args.get("b") is not None:      # M 사이 구간만 내보내기 (결과 영상 기준 초)
        try:
            rng = (float(request.args["a"]), float(request.args["b"]))
        except ValueError:
            return jsonify(error="구간이 잘못됐어요"), 400
    fid = os.path.basename(jid) + "_fix_" + uuid.uuid4().hex[:4]
    try:
        nm = os.path.basename(json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))["src"])
    except Exception:
        nm = jid
    # 첫 화면 작업 목록에도 보이게 (검수 창을 닫고 다음 영상 검수로 넘어가도 진행·결과를 볼 수 있게)
    state[fid] = {"pct": 0, "msg": "수정본 만들 준비 중", "done": False, "main": True, "kind": "fix", "src_jid": os.path.basename(jid),
                  "name": nm + (" — 자막 입힌 영상" if burn else " — 수정본") + (" (구간)" if rng else ""), "added": time.time()}
    threading.Thread(target=run_fix, args=(fid, d, burn, rng), daemon=True).start()
    return jsonify(job=fid)


@app.post("/review/<jid>/subs/burn")
def review_subs_burn(jid):
    """자막 화면에서: 자막을 영상에 입혀 저장 (블러 작업이면 검수한 블러도 같이 — 한 번에 저장해서 화질 손해 없음)"""
    d = _jdir(jid)
    if not d:
        return jsonify(error="없는 작업"), 404
    fid = os.path.basename(jid) + "_sub_" + uuid.uuid4().hex[:4]
    try:
        nm = os.path.basename(json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))["src"])
    except Exception:
        nm = jid
    state[fid] = {"pct": 0, "msg": "자막 입힐 준비 중", "done": False, "main": True, "kind": "fix", "src_jid": os.path.basename(jid),
                  "name": nm + " — 자막 입힌 영상", "added": time.time()}
    threading.Thread(target=run_fix, args=(fid, d, True), daemon=True).start()
    return jsonify(job=fid)


@app.route("/sub-style", methods=["GET", "POST"])
def sub_style():
    import subrender
    if request.method == "POST":
        return jsonify(style=subrender.save_style(request.get_json(silent=True) or {}))
    return jsonify(style=subrender.load_style(), fonts=subrender.font_list(), default=subrender.DEFAULT_STYLE)


@app.post("/sub-preview")
def sub_preview():
    """자막 화면 미리보기: 영상에 입힐 때와 똑같은 방식으로 그린 자막 그림 (PNG) + 위치. 아직 저장 안 한 모양(style)도 바로 보여 줌"""
    import subrender, base64, io
    b = request.get_json(silent=True) or {}
    H = int(b.get("H") or 1080)
    W = int(b.get("W") or round(H * 16 / 9))
    st = b.get("style") or subrender.load_style()
    try:
        img, x0, y0 = subrender.make_image(b.get("text") or "", bool(b.get("nar")), st, W, H, pos=b.get("pos"))
    except Exception as e:
        return jsonify(error=str(e)[:200]), 400
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return jsonify(png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), x=x0, y=y0, w=img.width, h=img.height, W=W, H=H)


@app.get("/fontfile/<path:name>")
def font_file(name):
    import subrender
    name = os.path.basename(name)
    for dd in subrender.font_dirs():
        p = os.path.join(dd, name)
        if os.path.exists(p):
            return send_file(p, conditional=True)
    return "없음", 404


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    try:   # 예전에 켜 둔 생성기가 남아 있으면 끄기
        urllib.request.urlopen(f"http://127.0.0.1:{port}/quit", timeout=2).read()
        time.sleep(1.5)
    except Exception:
        pass
    m = install_mode()
    if m and not setup_state["running"] and not _setup_done().get(m if m != "both" else "subs"):
        threading.Thread(target=run_setup, args=(m,), daemon=True).start()     # 설치 때 고른 것을 처음 켤 때 알아서 받아 둠
    try:   # 창을 닫아도 남아 있던 자막 프로그램(받아쓰기·번역)이 메모리를 잡고 있으면 끄기
        k = _kill_leftovers()
        if k:
            print(f"  남아 있던 자막 프로그램 {k}개를 정리했어요")
    except Exception:
        pass
    print(f"\n  모자이크 생성기:  http://127.0.0.1:{port}\n")
    threading.Thread(target=_check_latest, daemon=True).start()
    threading.Thread(target=_backup_loop, daemon=True).start()
    if os.environ.get("MOSAIC_CLOSE_WITH_PAGE") != "0":      # 생성기 화면(브라우저)을 모두 닫으면 같이 꺼짐 (어떻게 켰든)
        threading.Thread(target=_watch_pages, daemon=True).start()
    app.run(host="127.0.0.1", port=port, threaded=True)
