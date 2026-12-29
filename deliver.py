"""납품 형식으로 마지막 저장 — 작업 영상이 mp4·mov·mxf 무엇이든 수정본은 무조건 방송본부 송출 파일과 같은 형식으로.
기준: 방송본부 프리미어 송출 프리셋 'XDCAM HD 50 NTSC (4:2:2)' (12/24 확인 · 송출본 조정 영상_2 실제 파일과 대조)
  영상: MPEG-2 4:2:2 프로필 High 레벨, 1920x1080, 29.97, 인터레이스(위 필드 먼저), 50Mbps 고정, 15장 묶음(IBBP)
        블록 밝기 정밀도 10비트(송출본 9비트) · 비선형 양자화 · 지그재그 대신 교대 스캔 · intra VLC (송출본과 같게)
  소리: 한 채널짜리 PCM 24bit 48kHz 트랙 2개 (송출본과 같게)
  시간 표시: 00:00:00;00 (드롭프레임)
  포장: MXF OP1a
  (12/24 전까지는 예전 납품 파일 ABF-131 기준 MPEG-2 Main 4:2:0 35Mbps 프로그레시브였음)"""
import os, re, subprocess
from fractions import Fraction

W, H = 1920, 1080
FPS = "30000/1001"
TIMECODE = "00:00:00;00"   # 29.97 드롭프레임 (방송국 납품 형식, 방송본부 2026-12-16 확인)
VBV = 17825792                          # XDCAM HD422 50Mbps 영상 버퍼 (4:2:2@High 허용 범위 안)
DC = "10"                               # 블록 평균 밝기를 10비트로 (기본 8비트는 8x8 칸마다 밝기가 한 단계씩 뚝뚝 끊겨,
                                        #  매끈한 블러 속이 계단·동심원(나이테)으로 보였음 — 방송본부 12/22·12/23. MPEG-2 Main 프로필 허용 범위)
VIDEO_ARGS = ["-c:v", "mpeg2video", "-pix_fmt", "yuv422p", "-profile:v", "0", "-level:v", "2",
              "-b:v", "50M", "-minrate", "50M", "-maxrate", "50M", "-bufsize", str(VBV), "-rc_init_occupancy", str(VBV),
              "-flags", "+ildct+ilme+cgop", "-alternate_scan", "1", "-intra_vlc", "1", "-non_linear_quant", "1", "-qmin", "1", "-qmax", "28",
              "-g", "15", "-bf", "2", "-sc_threshold", "1000000000", "-dc", DC]
LOUD = -24.0                            # 방송 음량 기준 (방송법 제70조의2 · 고시): 평균 -24 LKFS, 허용 ±2dB
LOUD_TOL = 2.0
PEAK_MAX = -1.0                         # 소리를 키울 때 최고점이 이 값(dBTP)을 넘으면 그 부분만 눌러서 깨지지 않게
VER = "xdcam422-50"                           # 납품 저장 방식이 바뀌면 올림 → 예전에 만든 수정본을 다시 쓰지 않게


def _ff():
    import media
    return media.ffmpeg_exe()


def _probe(path):
    err = subprocess.run([_ff(), "-hide_banner", "-i", path], capture_output=True).stderr.decode("utf-8", "ignore")
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    auds, fps = [], None
    for line in err.splitlines():
        s = line.strip()
        if s.startswith("Stream #") and "Video:" in s and fps is None:
            f = re.search(r"([\d.]+)\s*fps", s)
            fps = float(f.group(1)) if f else None
        if s.startswith("Stream #") and "Audio:" in s:
            a = s.split("Audio:", 1)[1]
            ch = 1 if re.search(r"\bmono\b|\b1 channels\b", a) else 2 if re.search(r"stereo|\b2 channels\b", a) else \
                int(re.search(r"(\d+) channels", a).group(1)) if re.search(r"(\d+) channels", a) else 2
            auds.append(ch)
    return dur, fps, auds


def _audio_graph(auds, o=("d0", "d1"), fmt="aresample=48000,aformat=sample_fmts=flt:channel_layouts=mono"):
    """소리 → 한 채널짜리 트랙 2개 [d0][d1]. 원본이 트랙 2개 이상이면 앞의 둘, 스테레오 하나면 왼쪽·오른쪽으로 나눔, 한 채널 하나면 똑같이 두 개, 없으면 무음"""
    a, b = o
    if len(auds) >= 2:
        return [f"[0:a:0]pan=mono|c0=c0,{fmt}[{a}]", f"[0:a:1]pan=mono|c0=c0,{fmt}[{b}]"], False
    if len(auds) == 1 and auds[0] >= 2:
        return [f"[0:a:0]pan=mono|c0=c0,{fmt}[{a}]", f"[0:a:0]pan=mono|c0=c1,{fmt}[{b}]"], False
    if len(auds) == 1:
        return [f"[0:a:0]{fmt},asplit=2[{a}][{b}]"], False
    return [f"anullsrc=r=48000:cl=mono,{fmt},asplit=2[{a}][{b}]"], True


def _meter(path, graph, dur=None, post=""):
    """두 트랙을 왼쪽·오른쪽 한 쌍으로 묶어 방송 음량 측정기(ITU-R BS.1770)로 잼 → (평균 음량 LKFS, 최고점 dBTP). post: 재기 전에 거칠 처리"""
    fc = ";".join(graph + [f"[m0][m1]amerge=inputs=2{post},ebur128=peak=true[mo]"])
    cmd = [_ff(), "-hide_banner", "-nostats", "-i", path, *(["-t", f"{dur:.3f}"] if dur else []),
           "-filter_complex", fc, "-map", "[mo]", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True).stderr.decode("utf-8", "ignore")
    tail = err[err.rfind("Summary:"):] if "Summary:" in err else ""
    i = re.search(r"I:\s*(-?[\d.]+|-inf)\s*LUFS", tail)
    p = re.search(r"True peak:\s*Peak:\s*(-?[\d.]+|-inf)\s*dBFS", tail)
    f = lambda m: (-99.0 if m.group(1) == "-inf" else float(m.group(1))) if m else None
    return f(i), f(p)


def _lim():
    return f",alimiter=limit={10 ** (PEAK_MAX / 20):.4f}:level=false:attack=5:release=50:asc=true"


def loud_of(path):
    """납품 파일(두 트랙)의 평균 음량·최고점"""
    _, _, auds = _probe(path)
    if not auds:
        return None, None
    g, _ = _audio_graph(auds, ("m0", "m1"), "aresample=48000,aformat=channel_layouts=mono")
    return _meter(path, g)


def _loud_plan(src, auds):
    """원본 소리를 재서 -24 LKFS로 맞출 만큼의 크기 조절 → (조절 dB, 최고점 누르기 필요?, 원래 음량, 원래 최고점)
    최고점을 누르면 평균이 조금 내려가므로, 누른 결과를 다시 재서 모자란 만큼 더 키움 (최대 3번)"""
    if not auds:
        return 0.0, False, None, None
    g, _ = _audio_graph(auds, ("m0", "m1"), "aresample=48000,aformat=channel_layouts=mono")
    i, tp = _meter(src, g)
    if i is None or i < -70:                   # 거의 무음 → 건드리지 않음
        return 0.0, False, i, tp
    gain = round(LOUD - i, 2)
    limited = tp is not None and tp + gain > PEAK_MAX
    for _ in range(3 if limited else 0):
        i2, _ = _meter(src, g, post=f",volume={gain}dB" + _lim())
        if i2 is None or abs(i2 - LOUD) <= 0.3:
            break
        gain = round(gain + (LOUD - i2), 2)
    return gain, limited, i, tp


def _loud_note(dst, before, gain, limited, after):
    """납품 파일 옆에 음량 측정표를 남김 (방송 음량 기준 확인용)"""
    bi, btp = before
    ai, atp = after
    ok = ai is not None and abs(ai - LOUD) <= LOUD_TOL
    fmt = lambda v, u: "-" if v is None else f"{v:.1f} {u}"
    lines = [
        "방송 음량 측정표 (방송법 제70조의2 · 디지털방송 프로그램 음량 기준)",
        f"파일: {os.path.basename(dst)}",
        f"기준: 평균 {LOUD:.0f} LKFS, 허용 ±{LOUD_TOL:.0f}dB ({LOUD - LOUD_TOL:.0f} ~ {LOUD + LOUD_TOL:.0f} LKFS)",
        "측정: ITU-R BS.1770 방식 (두 트랙을 왼쪽·오른쪽 한 쌍으로)",
        "",
        f"원래 음량: {fmt(bi, 'LKFS')} / 최고점 {fmt(btp, 'dBTP')}",
        f"맞춘 크기: {gain:+.1f} dB" + (f" (키울 때 최고점이 {PEAK_MAX:.0f} dBTP를 넘는 부분만 눌러 소리가 깨지지 않게 함)" if limited else ""),
        f"저장된 파일 음량: {fmt(ai, 'LKFS')} / 최고점 {fmt(atp, 'dBTP')}",
        f"판정: {'통과' if ok else '확인 필요 — 기준 범위 밖'}",
    ]
    p = os.path.splitext(dst)[0] + "_음량.txt"
    try:
        open(p, "w", encoding="utf-8-sig").write("\r\n".join(lines) + "\r\n")
    except OSError:
        pass
    return ok, p


def make(src, job=None, run_prog=None):
    """src(수정본) → 같은 이름의 .mxf 납품 파일. 다 되면 src는 지움 (src가 이미 .mxf면 바꿔 끼움). 새 경로를 돌려줌"""
    dur, fps, auds = _probe(src)
    stem = os.path.splitext(src)[0]
    dst = stem + ".mxf"
    tmp = stem + ".deliver.mxf"
    near = fps and abs(fps - 30000 / 1001) < 0.01
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
          + ("" if near else f",fps={FPS}") + ",format=yuv422p,setfield=tff")
    if job is not None:
        job["msg"] = "방송 음량 재는 중 (-24 LKFS 맞추기)"
    gain, limited, bi, btp = _loud_plan(src, auds)
    ag, silent = _audio_graph(auds, ("p0", "p1"))
    lim = _lim() if limited else ""
    ag += [f"[p0][p1]amerge=inputs=2,volume={gain}dB{lim},aresample=48000,aformat=sample_fmts=s32,asplit=2[q0][q1]",
           "[q0]pan=mono|c0=c0[d0]", "[q1]pan=mono|c0=c1[d1]"]
    fc = ";".join([f"[0:v:0]{vf}[dv]"] + ag)
    cmd = [_ff(), "-y", "-hide_banner", "-loglevel", "error", "-i", src,
           *(["-t", f"{dur:.3f}"] if silent and dur else []),
           "-filter_complex", fc, "-map", "[dv]", "-map", "[d0]", "-map", "[d1]",
           *VIDEO_ARGS, "-r", FPS,
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "1",
           "-timecode", TIMECODE, "-f", "mxf", tmp]
    if job is not None:
        job["msg"] = "납품 형식(MXF · MPEG-2 HD)으로 저장 중"
    r = run_prog(cmd, dur, job, "납품 형식(MXF · MPEG-2 HD)으로 저장 중") if run_prog else subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("납품 형식으로 저장 실패: " + (r.stderr.decode("utf-8", "ignore")[-400:] if r.stderr else ""))
    if job is not None:
        job["msg"] = "저장된 파일 음량 확인 중"
    after = loud_of(tmp) if auds else (None, None)
    os.replace(tmp, dst)
    if auds:
        ok, _ = _loud_note(dst, (bi, btp), gain, limited, after)
        if job is not None:
            job["loud"] = {"before": bi, "gain": gain, "limited": limited, "lkfs": after[0], "tp": after[1], "ok": ok}
    if os.path.abspath(src) != os.path.abspath(dst):
        try:
            os.remove(src)                      # 중간 파일(원본 형식 수정본)은 지움 — 납품 파일만 남김
        except OSError:
            pass
    return dst


FMT_NOTE = "납품 형식: MXF · XDCAM HD 50 (MPEG-2 4:2:2 50Mbps) 1920x1080 29.97 인터레이스(위 필드 먼저) · PCM 24bit 한 채널 2트랙 · 00:00:00;00 · 음량 -24 LKFS"


def tc_of(sec):
    """초 → 납품 타임코드 이름 (29.97 드롭프레임: 매분 첫 두 칸 번호를 건너뜀, 10분마다는 건너뛰지 않음)"""
    n = int(round(max(0.0, sec) * 30000 / 1001))
    d, m = divmod(n, 17982)                          # 10분 = 17982장
    n += 18 * d + (2 * ((m - 2) // 1798) if m > 2 else 0)
    f, t = n % 30, n // 30
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d};{f:02d}"


def cut(src, a, b, job=None, run_prog=None):
    """납품 파일(src, MXF)에서 a~b초 구간만 같은 납품 형식으로 따로 저장 (인·아웃 내보내기). 타임코드는 구간 시작 자리 그대로. 새 경로를 돌려줌"""
    a, b = max(0.0, float(a)), float(b)
    if b <= a:
        raise RuntimeError("내보낼 구간이 비어 있어요")
    ta, tb = tc_of(a), tc_of(b)
    dst = os.path.splitext(src)[0] + f"_구간_{ta.replace(':', '').replace(';', '')}-{tb.replace(':', '').replace(';', '')}.mxf"
    tmp = dst + ".part.mxf"
    dur, fps, auds = _probe(src)
    amap = ["-map", "0:a:0", "-map", "0:a:1"] if len(auds) >= 2 else (["-map", "0:a:0", "-map", "0:a:0"] if auds else [])
    cmd = [_ff(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{a:.3f}", "-i", src, "-t", f"{b - a:.3f}",
           "-map", "0:v:0", *amap, "-vf", "setfield=tff",
           *VIDEO_ARGS, "-r", FPS,
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "1",
           "-timecode", ta, "-f", "mxf", tmp]
    msg = f"구간만 내보내는 중 ({ta} ~ {tb})"
    if job is not None:
        job["msg"] = msg
    r = run_prog(cmd, b - a, job, msg) if run_prog else subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("구간 내보내기 실패: " + (r.stderr.decode("utf-8", "ignore")[-400:] if getattr(r, "stderr", None) else ""))
    os.replace(tmp, dst)
    return dst
