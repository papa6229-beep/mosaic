"""납품 형식으로 마지막 저장 — 작업 영상이 mp4·mov·mxf 무엇이든 수정본은 무조건 방송본부 납품 MXF와 같은 형식으로.
기준: 방송본부가 준 납품 파일(ABF-131 ... .MXF) 그대로
  영상: MPEG-2 Main@High, 1920x1080 한 장씩(프로그레시브), 29.97장, 4:2:0, 최대 35Mbps(오르내림), 15장 묶음(닫힌 묶음, IBBP)
  소리: 한 채널짜리 PCM 16bit 48kHz 트랙 2개
  시간 표시: 00:00:00:00 (논드롭)
  포장: MXF OP1a"""
import os, re, subprocess
from fractions import Fraction

W, H = 1920, 1080
FPS = "30000/1001"
TIMECODE = "00:00:00:00"
VBV = 597 * 16384                       # 납품 파일의 영상 버퍼 크기 그대로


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


def _audio_graph(auds):
    """소리 → 한 채널짜리 트랙 2개 [d0][d1]. 원본이 트랙 2개 이상이면 앞의 둘, 스테레오 하나면 왼쪽·오른쪽으로 나눔, 한 채널 하나면 똑같이 두 개, 없으면 무음"""
    fmt = "aresample=48000,aformat=sample_fmts=s16:channel_layouts=mono"
    if len(auds) >= 2:
        return [f"[0:a:0]pan=mono|c0=c0,{fmt}[d0]", f"[0:a:1]pan=mono|c0=c0,{fmt}[d1]"], False
    if len(auds) == 1 and auds[0] >= 2:
        return [f"[0:a:0]pan=mono|c0=c0,{fmt}[d0]", f"[0:a:0]pan=mono|c0=c1,{fmt}[d1]"], False
    if len(auds) == 1:
        return [f"[0:a:0]{fmt},asplit=2[d0][d1]"], False
    return [f"anullsrc=r=48000:cl=mono,{fmt},asplit=2[d0][d1]"], True


def make(src, job=None, run_prog=None):
    """src(수정본) → 같은 이름의 .mxf 납품 파일. 다 되면 src는 지움 (src가 이미 .mxf면 바꿔 끼움). 새 경로를 돌려줌"""
    dur, fps, auds = _probe(src)
    stem = os.path.splitext(src)[0]
    dst = stem + ".mxf"
    tmp = stem + ".deliver.mxf"
    near = fps and abs(fps - 30000 / 1001) < 0.01
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
          + ("" if near else f",fps={FPS}") + ",format=yuv420p")
    ag, silent = _audio_graph(auds)
    fc = ";".join([f"[0:v:0]{vf}[dv]"] + ag)
    cmd = [_ff(), "-y", "-hide_banner", "-loglevel", "error", "-i", src,
           *(["-t", f"{dur:.3f}"] if silent and dur else []),
           "-filter_complex", fc, "-map", "[dv]", "-map", "[d0]", "-map", "[d1]",
           "-c:v", "mpeg2video", "-profile:v", "4", "-level:v", "4", "-r", FPS,
           "-b:v", "30M", "-maxrate", "35M", "-minrate", "0", "-bufsize", str(VBV), "-rc_init_occupancy", str(VBV),
           "-g", "15", "-bf", "2", "-flags", "+cgop", "-sc_threshold", "1000000000",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1",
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
    os.replace(tmp, dst)
    if os.path.abspath(src) != os.path.abspath(dst):
        try:
            os.remove(src)                      # 중간 파일(원본 형식 수정본)은 지움 — 납품 파일만 남김
        except OSError:
            pass
    return dst


FMT_NOTE = "납품 형식: MXF · MPEG-2 1920x1080 29.97 · 최대 35Mbps · PCM 한 채널 2트랙 · 00:00:00:00"
