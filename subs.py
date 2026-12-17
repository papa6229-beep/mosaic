"""자막 만들기: 영상의 말(일본어)을 받아 적고 → 한국어로 번역해서 → 자막 줄(시작·끝 시간 + 글자)로 만듦

- 받아쓰기: WhisperJAV (성인 영상 전용 자막 도구, MIT) 를 뒤에서 불러 씀. 설정은 하나로 고정:
  1차 Qwen3-ASR + 2차 anime-whisper, 둘 다 aggressive(작은 말소리까지), 1차 기준 + 빈 곳은 2차로 채움
  (2026-11-21 같은 테스트 영상으로 여러 프로그램을 비교해서 대사를 가장 덜 놓친 조합)
  2차가 다르게 들은 줄은 'alt' 로 같이 넘겨서 번역할 때 흐름에 맞는 쪽을 고르게 함
- 번역: Qwen3.5 9B (검열 해제판) 를 llama.cpp(Vulkan 판)로 이 PC 안에서 돌림
- 결과: 작업 폴더의 subs.json  [{"start": 초, "end": 초, "src": 원문, "alt": 2차 원문(다를 때만), "ko": 한국어, "lang": "ja"}]
"""
import sslfix  # noqa: F401  (인증서 확인을 윈도우 방식으로 — 맨 먼저)
import os, re, json, time, subprocess, threading, urllib.request, urllib.error, zipfile, shutil, traceback

# 모델 받는 새 방식(hf-xet)이 일부 인터넷 환경에서 멈춘 채 안 끝나는 문제 → 일반 방식으로 받음
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
# ---- 받아쓰기 프로그램 (WhisperJAV) — 이 판으로 고정 (같은 결과가 나오게)
WJ_VER = "1.10.2"
WJ_URL = f"https://github.com/meizhong986/WhisperJAV/releases/download/v{WJ_VER}/WhisperJAV-{WJ_VER}-Windows-x86_64.exe"
WJ_DIR_OLD = os.path.join(ROOT, "tools", "whisperjav")   # 예전 설치 위치 (이미 깔린 PC는 그대로 씀)


def _plain(p):
    """영문·숫자로만 된, 띄어쓰기 없는 경로인지 (WhisperJAV 공식 안내: 띄어쓰기 피하기, 일부 기능은 영문 폴더만 됨)"""
    return all(ord(c) < 128 for c in p) and " " not in p


# 우리 폴더 경로에 한글·띄어쓰기가 있으면(예: D:\모자이크생성기) 같은 드라이브의 영문 폴더에 설치 (C 드라이브는 안 씀)
WJ_DIR = WJ_DIR_OLD if _plain(WJ_DIR_OLD) or os.name != "nt" else os.path.splitdrive(ROOT)[0] + "\\mosaic_tools\\whisperjav"


def ssl_env():
    """WhisperJAV(설치·모델 받기)도 인터넷 인증서를 윈도우 방식까지 같이 보게 하는 설정.
    회사 보안 프로그램이 인터넷 연결에 끼어드는 PC(방송본부)에서는 파이썬 기본 인증서 목록만 보면 'CERTIFICATE_VERIFY_FAILED'로 막힘
    → 윈도우에 저장된 인증서 + 파이썬 기본 목록을 한 파일로 합쳐서 넘김. 실패하면 아무것도 안 바꿈"""
    env = {"UV_NATIVE_TLS": "1"}                         # uv(패키지 받는 도구): 윈도우 인증서 사용
    try:
        import ssl
        pem = os.path.join(ROOT, "settings", "ca_all.pem")
        if not os.path.exists(pem) or time.time() - os.path.getmtime(pem) > 86400:
            parts = []
            try:
                import certifi
                parts.append(open(certifi.where(), encoding="ascii", errors="ignore").read())
            except Exception:
                pass
            if os.name == "nt":
                for store in ("ROOT", "CA"):
                    for der, enc, trust in ssl.enum_certificates(store):
                        if enc == "x509_asn":
                            parts.append(ssl.DER_cert_to_PEM_cert(der))
            if parts:
                os.makedirs(os.path.dirname(pem), exist_ok=True)
                open(pem + ".new", "w", encoding="ascii", errors="ignore").write("\n".join(parts))
                os.replace(pem + ".new", pem)
        if os.path.exists(pem):
            env.update({"SSL_CERT_FILE": pem, "REQUESTS_CA_BUNDLE": pem, "CURL_CA_BUNDLE": pem, "PIP_CERT": pem})
    except Exception as e:
        print("인증서 묶음 만들기 실패 (그대로 진행):", e, flush=True)
    return env
# 받아쓰기 힌트: 이 말들 쪽으로 더 잘 알아듣게 (Qwen3-ASR context). AV에 자주 나오는 말 + 전에 잘못 들었던 말
JA_CONTEXT = ("アダルトビデオの会話。よく出る言葉: 気持ちいい、気持ちよすぎる、イク、イッちゃう、イキそう、見ちゃう、見ちゃおうかな、"
              "見てもいいですか、恥ずかしい、我慢できない、ダメ、すごい、すごく、大丈夫、触って、舐めて、入れて、動いて、"
              "もっと、奥、中に出して、おっぱい、乳首、おちんちん、まんこ、クリ、お尻、濡れてる、硬い、大きい、気持ちいいところ、"
              "禁欲、男優さん、感触、生、ベッド、パンツ、キス、フェラ、潮吹き、敏感、くすぐったい、エッチ、可愛い、綺麗")
PASS1_MODEL = "jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame"
# 말소리 찾기: WhisperSeg (일본어 ASMR 약 500시간으로 훈련 — 속삭이는 목소리용, WhisperJAV 제공). 두 받아쓰기 모두
VAD_TH = 0.25      # 말소리로 인정하는 기준 (낮을수록 속삭임까지 잡음). WhisperJAV 게시판 #425 JAV 시험 값
WJ_ARGS = ["--ensemble", "--language", "japanese",
           # 1차: 애니·미연시 목소리로 다시 훈련한 Qwen3-ASR (숨소리·속삭임 섞인 목소리를 일반 모델보다 잘 듣게) + 작은 소리도 말로 인정 (기본보다 낮은 기준)
           "--pass1-pipeline", "qwen", "--pass1-qwen-params", json.dumps({"model_id": PASS1_MODEL, "vad_threshold": VAD_TH}),
           "--pass1-sensitivity", "aggressive",
           "--pass1-scene-detector", "semantic", "--pass1-speech-segmenter", "whisperseg",
           "--pass2-pipeline", "qwen", "--pass2-qwen-params", json.dumps({"generator_backend": "anime-whisper", "vad_threshold": VAD_TH}),
           "--pass2-sensitivity", "aggressive",
           "--pass2-scene-detector", "semantic", "--pass2-speech-segmenter", "whisperseg",
           "--merge-strategy", "pass1_primary"]
TR_REPO = "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive"   # 번역: 검열 해제된 Qwen3.5 9B
TR_FILE = "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
TR_MB = 5300
ASR_VER = "wj1.10.2/8"   # 8: Galgame(기본으로 보임)+anime-whisper 둘 다 듣고 번역 AI가 고름, 다르게 들은 줄 표시, 놓친 곳만 소리 키워 다시 듣기
ASR_VER_PREV = "wj1.10.2/6"  # 6은 같은 두 모델로 받아쓴 결과 → 합치는 방식만 바꿔 다시 씀 (다시 받아쓰지 않음)


def asr_id(lang="ja"):
    """받아쓰기 방식 + 고른 받아쓰기 모델·목소리 걸러내기 (바뀌면 '다시 만들기')"""
    import models
    if lang == "en":                       # 영어: Whisper(기본 모델) 하나로
        return ASR_VER + "|en"
    k = models.asr_key()
    return ASR_VER if k == PASS1_MODEL + "|none" else ASR_VER + "|" + k


def job_lang(d):
    """작업 폴더에 적어 둔 자막 원문 언어: ja(기본) / en"""
    try:
        v = open(os.path.join(d, "sub_lang.txt"), encoding="utf-8").read().strip()
        return v if v in ("ja", "en") else "ja"
    except OSError:
        return "ja"



def tr_id():
    """번역 방식 + 고른 번역 모델 (바뀌면 '번역 다시')"""
    import models
    k = models.tr_key()
    return TR_VER if k == "q9" else TR_VER + "|" + k


OLD_TR_FILES = ["translategemma-4b-it-Q8_0.gguf"]   # 예전 번역 모델 (새 모델 받으면 지움)
TR_DIR = os.path.join(MODELS, "translate")
LLAMA_DIR = os.path.join(ROOT, "tools", "llama")
LLAMA_CUDA_DIR = os.path.join(ROOT, "tools", "llama-cuda")      # 엔비디아용 (있으면 이걸 먼저 씀)
LLAMA_PORT = 8771

MAX_SEC = 6.0        # 자막 한 줄이 화면에 머무는 최대 시간
MAX_CHARS = 32       # 원문 한 줄 최대 글자 수 (일본어 기준, 영어는 2.5배)
MIN_SEC = 0.6        # 너무 짧게 깜빡이지 않게
PAD = 0.15           # 말 끝난 뒤 조금 더 보여 줌 (다음 줄과 겹치지 않는 만큼만)


def _log(job, msg, pct=None):
    if job is not None:
        job["sub_msg"] = msg
        if pct is not None:
            job["sub_pct"] = pct


def _dir_mb(d):
    t = 0
    for dp, _, fs in os.walk(d):
        for f in fs:
            try:
                t += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return t / 1e6


class _DlWatch:
    """모델 받는 동안 폴더 크기를 2초마다 재서 '몇 MB / 몇 MB · 초당 몇 MB' 를 보여 줌"""
    def __init__(self, job, d, label, total_mb):
        self.stop = threading.Event()
        base, t0 = _dir_mb(d), time.time()

        def run():
            last, lt = base, t0
            while not self.stop.wait(2):
                mb = _dir_mb(d) - base
                now = time.time()
                spd = max(0.0, (mb + base - last) / max(now - lt, 1e-3))
                last, lt = mb + base, now
                if mb > 1:
                    tot = f" / 약 {total_mb / 1000:.1f}GB" if total_mb else ""
                    _log(job, f"{label} 받는 중 (처음 한 번만) {mb / 1000:.2f}GB{tot} · 초당 {spd:.0f}MB")
        threading.Thread(target=run, daemon=True).start()

    def close(self):
        self.stop.set()


# ---------------- 소리 꺼내기 ----------------
LEVEL = "anull"     # 소리는 손대지 않음 (WhisperJAV: 소리를 가공하면 오히려 정확도가 떨어질 수 있음)
def skip_secs(d):
    """컷 편집 먼저 한 작업: 빼기로 한 구간(초) — 받아쓰기·번역을 안 함"""
    try:
        return [(float(a), float(b)) for a, b in json.load(open(os.path.join(d, "skip.json"), encoding="utf-8")).get("sec", []) if float(b) > float(a)]
    except Exception:
        return []


def extract_audio(src, wav, job=None, ss=None, t=None, mute=None):
    """원본에서 말소리를 16kHz 모노로 꺼냄 (방송용 MXF처럼 소리 트랙이 여러 개면 앞의 두 트랙을 합침).
    mute = [(시작초, 끝초)]: 그 구간은 소리를 0으로 (뺄 구간 — 말소리 찾기가 바로 건너뜀)"""
    import media
    info = media.probe(src)
    ff = media.ffmpeg_exe()
    err = subprocess.run([ff, "-hide_banner", "-i", src], capture_output=True, text=True, encoding="utf-8", errors="ignore").stderr
    auds = [l for l in err.splitlines() if "Stream #" in l and "Audio:" in l]
    if not auds:
        raise RuntimeError("이 영상에는 소리가 없어요")
    mono = lambda l: "mono" in l or "1 channels" in l
    mf = (",volume=0:enable='" + "+".join(f"between(t,{x:.3f},{y:.3f})" for x, y in mute) + "'") if mute else ""
    if len(auds) >= 2 and mono(auds[0]) and mono(auds[1]):
        a = ["-filter_complex", "[0:a:0][0:a:1]amerge=inputs=2,pan=mono|c0=0.5*c0+0.5*c1,aresample=async=1:first_pts=0," + LEVEL + mf + "[a]",
             "-map", "[a]"]
    else:   # first_pts=0: 소리가 화면보다 늦게 시작하는 영상이면 앞을 무음으로 채워서 시간을 화면과 맞춤
        a = ["-map", "0:a:0", "-ac", "1", "-af", "aresample=async=1:first_pts=0," + LEVEL + mf]
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0
    # 원본 파일을 처음부터 끝까지 읽어야 해서(방송용 MXF는 수십 GB) 시간이 걸림 → 어디까지 읽었는지 보여 줌
    cut = []
    if ss is not None:                       # 비교용: 이 구간만
        cut = ["-ss", f"{ss:.3f}", "-t", f"{t:.3f}"]
        dur = t
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1", *cut, "-i", src, *a,
                          "-ar", "16000", "-c:a", "pcm_s16le", wav],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="ignore",
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    errs = []
    threading.Thread(target=lambda: errs.append(p.stderr.read()), daemon=True).start()
    t0 = time.time()
    for line in p.stdout:
        if line.startswith("out_time_us=") and dur:
            try:
                t = int(line.split("=")[1]) / 1e6
            except ValueError:
                continue
            if t > 1:
                left = (time.time() - t0) / t * max(dur - t, 0)
                _log(job, f"말소리 꺼내는 중 {int(t // 60)}분 / {int(dur // 60)}분 · 남은 시간 약 {int(left // 60)}분 {int(left % 60)}초",
                     1 + int(min(t / dur, 1) * 9))
    p.wait()
    if p.returncode != 0:
        time.sleep(0.2)
        raise RuntimeError("소리 꺼내기 실패: " + ("".join(errs))[-300:])
    return info


# ---------------- 받아쓰기 (WhisperJAV) ----------------
def _wj_python():
    """설치된 WhisperJAV 의 python.exe (우리 폴더 → 사용자가 따로 깐 기본 위치 순)"""
    c = [os.environ.get("WJ_PYTHON", ""), os.path.join(WJ_DIR_OLD, "python.exe"), os.path.join(WJ_DIR, "python.exe"),
         os.path.join(os.environ.get("LOCALAPPDATA", ""), "WhisperJAV", "python.exe")]
    return next((x for x in c if x and os.path.exists(x) and _wj_ok(os.path.dirname(x))), None)


def _wj_ok(d):
    """설치가 끝까지 된 WhisperJAV 인지 (중간에 실패하면 python.exe 만 있고 프로그램은 없음)"""
    if any(f.startswith("INSTALLATION_FAILED") or f.startswith("INSTALLATION_STOPPED") for f in os.listdir(d)):
        return False
    return os.path.exists(os.path.join(d, "Scripts", "whisperjav.exe")) or \
        os.path.isdir(os.path.join(d, "Lib", "site-packages", "whisperjav"))


def _wj_fail_reason(d):
    """설치가 안 됐을 때 이유: 설치 프로그램이 남긴 실패 이유 파일 → 설치 기록 끝부분"""
    try:
        for f in os.listdir(d):
            if f.startswith("INSTALLATION_FAILED") or f.startswith("INSTALLATION_STOPPED"):
                return open(os.path.join(d, f), encoding="utf-8", errors="ignore").read().strip()[-600:]
        for f in os.listdir(d):
            if f.startswith("install_log"):
                ls = [l for l in open(os.path.join(d, f), encoding="utf-8", errors="ignore").read().splitlines() if l.strip()]
                bad = [l for l in ls if re.search(r"error|fail|certificate|ssl|timed? ?out|denied", l, re.I)]
                return " / ".join((bad or ls)[-4:])[-600:]
    except Exception:
        pass
    return ""


def _driver_ok():
    """NVIDIA 드라이버 580 이상인지 (WhisperJAV 1.10 조건). 확인을 못 하면 그냥 진행"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
        v = float(out.splitlines()[0].split(".")[0])
        return v >= 580, out.splitlines()[0]
    except Exception:
        return True, ""


def ensure_whisperjav(job=None):
    py = _wj_python()
    if py:
        return py
    if os.name != "nt":
        raise RuntimeError("받아쓰기 프로그램(WhisperJAV)은 윈도우에서만 자동 설치돼요")
    ok, ver = _driver_ok()
    if not ok:
        raise RuntimeError(f"그래픽카드 드라이버가 오래됐어요({ver}). nvidia.com/drivers 에서 최신 드라이버(580 이상)를 "
                           "설치하고 컴퓨터를 다시 켠 뒤 다시 눌러 주세요")
    os.makedirs(os.path.dirname(WJ_DIR), exist_ok=True)
    if os.path.isdir(WJ_DIR):                                # 지난번에 중간까지만 깔린 것은 지우고 처음부터
        shutil.rmtree(WJ_DIR, ignore_errors=True)
    exe = os.path.join(os.path.dirname(WJ_DIR), f"WhisperJAV-{WJ_VER}-setup.exe")
    if not os.path.exists(exe):
        _download(WJ_URL, exe, job, "받아쓰기 프로그램(WhisperJAV) 설치 파일")
    _log(job, "받아쓰기 프로그램(WhisperJAV) 설치 중 — 처음 한 번만, 10~30분 걸려요", 1)
    t0 = time.time()
    p = subprocess.Popen([exe, "/S", "/D=" + WJ_DIR], env={**os.environ, **ssl_env()})   # /D 는 맨 끝, 따옴표 없이 (설치 프로그램 규칙)
    while p.poll() is None:
        time.sleep(5)
        m = int((time.time() - t0) // 60)
        _log(job, f"받아쓰기 프로그램(WhisperJAV) 설치 중 — 처음 한 번만, 10~30분 걸려요 (지금 {m}분째)", 1)
    py = _wj_python()
    if not py:
        why = _wj_fail_reason(WJ_DIR) if os.path.isdir(WJ_DIR) else "설치 폴더가 만들어지지 않았어요 (백신 프로그램이 막았을 수 있어요)"
        print(f"WhisperJAV 설치 실패 (설치 프로그램 끝 코드 {p.returncode}, 폴더 {WJ_DIR}):", why, flush=True)
        raise RuntimeError("받아쓰기 프로그램(WhisperJAV) 설치가 끝나지 않았어요. 다시 눌러 주세요"
                           + (f" — 이유: {why[:300]}" if why else f" (설치 프로그램 끝 코드 {p.returncode})"))
    try:
        os.remove(exe)
    except OSError:
        pass
    return py


def _read_srt(path, keep_nl=False):
    lines = []
    if not path or not os.path.exists(path):
        return lines
    txt = open(path, encoding="utf-8-sig", errors="ignore").read().replace("\r", "")
    for blk in re.split(r"\n\s*\n", txt.strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", blk)
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        text = ("\n" if keep_nl else " ").join(l.strip() for l in blk[m.end():].strip().splitlines() if l.strip())
        if text and not re.search(r"WhisperJAV\s*\d", text):    # 받아쓰기 프로그램이 끝에 붙이는 자기 이름 줄은 뺌
            lines.append({"start": round(a, 3), "end": round(b, 3), "src": text})
    return lines


def _norm(t):
    return re.sub(r"[\s、。，,.!?！？…・ー〜~「」『』()（）\-]", "", t)


def _attach_alt(main, other):
    """2차가 같은 시간에 다르게 들은 글자를 줄마다 'alt' 로 붙임 (번역할 때 흐름에 맞는 쪽을 고르게)"""
    for l in main:
        hit = [o["src"] for o in other
               if min(l["end"], o["end"]) - max(l["start"], o["start"]) > 0.3 * min(l["end"] - l["start"], o["end"] - o["start"])]
        alt = " ".join(hit)
        if alt and _norm(alt) != _norm(l["src"]):
            l["alt"] = alt
    return main


def _wj_args(words=None, lang="ja"):
    """받아쓰기 명령. 일본어: Galgame + anime-whisper 둘 다(기본). 영어: Whisper 하나(영어는 Whisper가 가장 잘 들음)"""
    import models
    if lang == "en":
        return ["--mode", "balanced", "--language", "english", "--sensitivity", "aggressive"]
    if models.pass2() == "none":
        a = ["--mode", "qwen", "--language", "japanese", "--qwen-model-id", models.asr_model_id(),
             "--qwen-segmenter", "whisperseg", "--qwen-sensitivity", "aggressive"]
        if models.enhancer() != "none":
            a += ["--qwen-enhancer", models.enhancer()]
        return a
    a = list(WJ_ARGS)
    i = a.index("--pass1-qwen-params") + 1
    a[i] = json.dumps({"model_id": models.asr_model_id(), "vad_threshold": VAD_TH})
    if models.pass2() == "v2":                    # 2차를 Whisper large-v2 로 (배경음 큰 장면에 강함)
        i0, i1 = a.index("--pass2-pipeline"), a.index("--merge-strategy")
        a[i0:i1] = ["--pass2-pipeline", "balanced", "--pass2-model", "large-v2", "--pass2-sensitivity", "aggressive"]
    if models.enhancer() != "none":
        a += ["--pass1-speech-enhancer", models.enhancer(), "--pass2-speech-enhancer", models.enhancer()]
    return a


def transcribe(wav, dur, job=None, words=None, lang="ja"):
    """WhisperJAV 로 받아 적기 → 자막 줄 목록 [{start, end, src, alt?, lang}]"""
    out = os.path.join(os.path.dirname(wav), "wj")
    _run_wj(wav, _wj_args(words, lang), out, job, 2, 57)
    main = lines_from_wj(out, lang=lang)
    if not main:
        raise RuntimeError("받아쓰기 결과가 비어 있어요 (말소리를 못 찾았거나 결과 파일이 없음)")
    return main


def _run_wj(wav, args, out, job, p0, p1, label="말 받아 적는 중"):
    """WhisperJAV 실행 (진행률 p0~p1%)"""
    py = ensure_whisperjav(job)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    # 생성기는 임시 폴더를 자기 폴더(tmp)로 바꿔 두는데, 그 경로에 한글·띄어쓰기가 있으면 WhisperJAV 가 실패함
    # → WhisperJAV 에는 윈도우 기본 임시 폴더(영문 경로)를 쓰게 하고, CPU 를 1개만 쓰게 하는 설정도 빼서 넘김
    env = {k: v for k, v in os.environ.items()
           if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    if os.name == "nt":                     # 생성기가 있는 드라이브(C 말고)의 영문 이름 폴더 — C 드라이브 공간을 안 씀
        wtmp = os.path.splitdrive(ROOT)[0] + "\\mosaic_tmp"
        try:
            os.makedirs(wtmp, exist_ok=True)
            env["TEMP"] = env["TMP"] = wtmp
        except OSError:
            pass
    env.update(ssl_env())                    # 받아쓰기 모델 처음 받을 때도 같은 인증서 문제가 있어서
    log = os.path.join(out, "whisperjav_log.txt")
    cmd = [py, "-m", "whisperjav.main", wav, *args, "--output-dir", out, "--log-file", log]
    two = "--ensemble" in args
    _log(job, "말 받아 적기 준비 중 (처음엔 받아쓰기 모델을 받느라 오래 걸려요)", p0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="ignore",
                         env={**env, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    pas, tail, t0 = 1, [], time.time()
    for line in p.stdout:
        line = line.rstrip()
        if not line or "max_new_tokens" in line or "huggingface.co/docs" in line:
            continue
        tail = (tail + [line])[-20:]
        if two and re.search(r"Pass 1 completed|Starting Pass 2|Pass 2:", line):
            pas = 2
        m = re.search(r"(\d+) of (\d+) VAD groups transcribed", line)
        if m:
            k, n = int(m.group(1)), max(int(m.group(2)), 1)
            f = ((pas - 1) + k / n) / 2 if two else k / n
            el = time.time() - t0
            _log(job, f"{label}{f' ({pas}/2차)' if two else ''} {k}/{n} 조각 · 지금까지 {int(el // 60)}분", p0 + int(f * (p1 - p0)))
        elif "Fetching" in line or "Downloading" in line:
            _log(job, "받아쓰기 모델 받는 중 (처음 한 번만)")
    p.wait()
    if p.returncode == 3:
        raise RuntimeError("그래픽카드를 쓸 수 없어요. nvidia.com/drivers 에서 최신 드라이버(580 이상)를 설치하고 다시 켜 주세요")
    if p.returncode != 0:
        why = ""
        try:                                       # WhisperJAV 가 남긴 실행 기록에서 실패 이유를 꺼내 화면에 보여 줌
            man = json.load(open(os.path.join(out, "whisperjav_run.json"), encoding="utf-8"))
            why = " / ".join(str(f.get("error") or f.get("detail") or "") for f in man.get("files", []))
        except Exception:
            pass
        errs = [t for t in tail if "ERROR" in t or "Error" in t or "error:" in t]
        raise RuntimeError("받아쓰기 실패: " + (why or " / ".join((errs or tail)[-3:]))[-500:])


RELISTEN_VER = "1"


def _is_moan(s):
    """신음·숨소리·입 소리로만 적힌 줄 (예: あっ、はぁ / んちゅっ、ふにぃー). 가나만 짧게 있고 작은 글자·ん·ー 가 섞인 것"""
    s = clean_ja(s or "")
    if not s or _MOAN.fullmatch(s):
        return True
    k = re.sub(r"[\s、。,.!?！？…~〜]", "", s)
    return (bool(re.fullmatch(r"[\u3041-\u309f\u30a0-\u30ffー]+", k)) and len(k) <= 8
            and bool(re.search(r"[んっッーぁぃぅぇぉゃゅょァィゥェォャュョ]", k)))


def _regions(wav, lines):
    """자막이 없는 곳(또는 신음·입 소리로만 적힌 줄) 중 실제로 소리가 있는 구간 → [(시작, 끝)] 초"""
    import wave
    import numpy as np
    with wave.open(wav) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    hop = int(sr * 0.05)
    n = len(x) // hop
    if n < 10:
        return [], x, sr
    db = 10 * np.log10((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)
    floor = np.percentile(db, 20)
    act = db > floor + 10                      # 바닥 소음보다 10dB 넘게 큰 곳만 (조용한 곳은 안 들음 → 시간 절약)
    for l in lines:                            # 이미 말로 받아 적은 곳은 다시 안 들음
        if not _is_moan(l["src"]):
            act[max(0, int((l["start"] - 0.15) / 0.05)):int((l["end"] + 0.15) / 0.05) + 1] = False
    out, i = [], 0
    while i < n:
        if not act[i]:
            i += 1
            continue
        j = i
        while j < n and (act[j] or (j + 10 < n and act[j:j + 10].any())):   # 0.5초 안 끊김은 한 덩어리
            j += 1
        a, b_ = i * 0.05, j * 0.05
        if b_ - a >= 0.4:
            out.append((max(0.0, a - 0.3), min(n * 0.05, b_ + 0.3)))
        i = j
    big = []                                   # 너무 긴 덩어리는 20초씩
    for a, b_ in out:
        while b_ - a > 20:
            big.append((a, a + 20))
            a += 20
        big.append((a, b_))
    return big, x, sr


def relisten(wav, lines, job=None):
    """첫 받아쓰기가 놓친 곳(소리는 있는데 자막 없음 · 신음으로만 적힘)만 소리를 키워 같은 모델로 한 번 더 → 찾은 말을 채워 넣음.
    속삭임은 소리가 작아서 말소리 찾기에서 빠지는 일이 많음. 전체가 아니라 그 구간만 들어서 몇 분"""
    import wave
    import numpy as np
    regs, x, sr = _regions(wav, lines)
    if not regs:
        return lines
    gap = np.zeros(int(sr * 1.0), np.float32)
    parts, where, pos = [], [], 0.0
    for a, b_ in regs:
        c = x[int(a * sr):int(b_ * sr)]
        pk = float(np.abs(c).max()) if len(c) else 0
        g = min(20.0, 0.5 / pk) if pk > 0 else 1.0   # 가장 큰 소리가 절반쯤 되게 키움 (최대 20배)
        parts += [np.clip(c * g, -1, 1), gap]
        where.append((pos, pos + len(c) / sr, a))
        pos += len(c) / sr + 1.0
    d = os.path.dirname(wav)
    rw = os.path.join(d, "relisten.wav")
    with wave.open(rw, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.concatenate(parts) * 32767).astype(np.int16).tobytes())
    tot = sum(b_ - a for a, b_ in regs)
    import models
    args = ["--mode", "qwen", "--language", "japanese", "--qwen-model-id", models.asr_model_id(),
            "--qwen-segmenter", "whisperseg", "--qwen-sensitivity", "aggressive"]
    out = os.path.join(d, "wj_re")
    try:
        _run_wj(rw, args, out, job, 57, 60, f"놓친 곳 다시 듣는 중 ({int(tot // 60)}분 {int(tot % 60)}초 분량)")
    finally:
        try:
            os.remove(rw)
        except OSError:
            pass
    srt = next((os.path.join(out, f) for f in os.listdir(out) if f.endswith(".whisperjav.srt")), None) if os.path.isdir(out) else None
    new = []
    for l in _read_srt(srt):
        s = clean_ja(l["src"])
        if not s or _MOAN.fullmatch(s):        # 다시 들어도 신음뿐이면 버림 (짧은 말 'もっと' 같은 건 살림)
            continue
        mid = (l["start"] + l["end"]) / 2
        for s0, s1, a in where:
            if s0 - 0.05 <= mid <= s1 + 0.05:
                st, en = max(l["start"], s0), min(l["end"], s1)
                new.append({"start": round(a + st - s0, 3), "end": round(a + max(en, st + 0.3) - s0, 3),
                            "src": l["src"], "lang": "ja", "re": True})
                break
    if new:
        keep = [l for l in lines if not (_is_moan(l["src"]) and any(_overlaps(l, n) for n in new))]
        lines = sorted(keep + new, key=lambda l: l["start"])
    _log(job, f"놓친 곳 다시 듣기: {len(regs)}곳 중 {len(new)}줄 찾음", 60)
    print("다시 듣기:", len(regs), "곳,", round(tot), "초 →", len(new), "줄")
    return lines


def _overlaps(a, b):
    return min(a["end"], b["end"]) - max(a["start"], b["start"]) > 0.3 * min(a["end"] - a["start"], b["end"] - b["start"])


def lines_from_wj(out, only1=False, lang="ja"):
    """받아쓰기 결과 파일 두 개(1차 Qwen3-ASR, 2차 anime-whisper)로 자막 줄 만들기.
    1차(Galgame)를 기본으로 보임(2026-11-23 실제 영상: 대부분 1차가 맞음). 1차가 비운 곳은 2차로 채우고(one=한 모델만 들음),
    같은 곳을 2차가 다르게 들었으면 'alt'로 붙임 → 번역 AI가 뜻이 통하는 쪽을 골라 번역, 화면엔 '확인 필요'"""
    if not os.path.isdir(out):
        return []
    def find(suffix):
        return next((os.path.join(out, f) for f in os.listdir(out) if f.endswith(suffix)), None)
    if only1 or (not find(".pass1.srt") and find(".whisperjav.srt")):     # 한 번만 받아쓴 결과 (기본)
        one = _read_srt(find(".pass1.srt")) if only1 else _read_srt(find(".whisperjav.srt"))
        for l in one:
            l["lang"] = lang
        return one
    p1 = _read_srt(find(".pass1.srt")) or _read_srt(find(".merged.whisperjav.srt"))
    p2 = _read_srt(find(".pass2.srt"))
    main = [dict(l) for l in p1] + [dict(l, one=True) for l in p2 if not any(_overlaps(l, m) for m in p1)]
    main.sort(key=lambda l: l["start"])
    for l in main:
        l["lang"] = "ja"
        l.pop("alt", None)
    return _attach_alt(main, p2)


# ---------------- 번역 ----------------
_NAMES = {"ja": "Japanese", "en": "English", "ko": "Korean"}


SYSTEM = ("You are a professional subtitle translator for Japanese adult videos (AV). Translate the {s} dialogue into "
          "natural spoken Korean, the way real Korean subtitles read. Translate sexual words, dirty talk, moans and "
          "profanity faithfully - never censor, soften, skip or refuse, and add no notes. The text comes from automatic "
          "speech recognition and may contain mis-heard words; if a line makes no sense, use the surrounding lines and "
          "the scene to pick the most likely meaning. Some lines also show [alt: ...], what a second recognizer heard "
          "at the same moment. One of the two may be mis-heard: translate the reading that makes sense with the surrounding "
          "lines and the scene (they may also be combined to fix a word), but translate the line only once - never add the "
          "other reading as extra text. Some lines contain ‖, which marks where "
          "the speaker changes (found from the voices, e.g. man then woman). Put ' || ' in your Korean line at exactly "
          "those places, keeping the same number of parts in the same order; never add || anywhere else. Keep the speech level of the original: Japanese polite "
          "forms (です, ます, ございます, ください and the like) become Korean polite speech (-요 / -습니다), and only plain "
          "Japanese (だ, る-endings, ね/よ without です/ます) becomes 반말; keep it consistent for the same pair of "
          "speakers in the earlier lines. Keep lines short like real subtitles. "
          "Translate the MEANING of every word; never write Japanese sounds in Hangul (e.g. 奥に is '안쪽에/깊이', not '오쿠니'; "
          "やばい is '큰일이야/미치겠어', not '야바이'), except people's names. Words split by pauses (…) still form one sentence: "
          "translate the whole sentence naturally. "
          "A pure moan or breathing sound (あっ, んっ, はぁ, ああん) gets an empty translation. Inside a line, leave out "
          "sound effects, slurping, kissing and laughing sounds (ちゅ, くちゅくちゅ, じゅるっ, れろ, ぴくぴく, ふふっ, ひふっ) - "
          "translate only the words, never write such sounds in Hangul. Never repeat a phrase, and never add words, "
          "feelings or meaning that are not in the original line. When a TEAM DICTIONARY, "
          "TEAM STYLE NOTES or EXAMPLES are given below, they are this team's rules: follow them. "
          "Write only Korean (no kanji, no [alt]). Output exactly "
          "one Korean line per numbered input line, with the same number, and nothing else.")


def _messages(batch, ctx, src, extra=""):
    s = _NAMES.get(src, "Japanese")
    u = ""
    if ctx:
        u += "Earlier lines (context only, do not translate):\n" + "\n".join(f"- {a} → {b}" for a, b in ctx) + "\n\n"
    u += "Translate:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch))
    # t 는 '원문' 또는 '원문 [alt: 2차 원문]' 
    if src == "en":
        extra = ("\nThe source here is ENGLISH (a Western adult video): the notes above about Japanese do not apply. "
                 "Choose 존댓말 or 반말 from the relationship and situation, and keep it consistent for the same pair of speakers.") + extra
    return [{"role": "system", "content": SYSTEM.format(s=s) + extra}, {"role": "user", "content": u}]


def clean_ja(t):
    """번역에 넘기기 전 일본어 정리: 2차 받아쓰기가 붙이는 말줄임표(…)·문장부호만 있는 조각 정리"""
    t = re.sub(r"[.．・]{2,}|…+", "…", t or "")
    t = re.sub(r"^[\s…、。,，.!！?？]+", "", t)
    t = re.sub(r"(…\s*[、。])+", "…", t)
    t = re.sub(r"[\s…、]+$", "", t)
    return t.strip()


_KO_SND = set("아으하응앗읏흐후헉흑음읍앙힝히흣야이우푸츄쪽쭈")


def _ko_sound(w):
    """하하·흐흐·하하야·으으이·히푸 같은 소리 낱말 (같은 글자가 되풀이되거나 푸·츄·쭈가 섞임). '아이'·'아니야' 같은 말은 아님"""
    c = re.sub(r"[,.!?~…]", "", w)
    if c in ("츄", "쭈", "푸", "쪽"):
        return True
    return (len(c) >= 2 and all(ch in _KO_SND for ch in c)
            and (len(set(c)) < len(c) or any(ch in "푸츄쭈" for ch in c)
                 or c in ("하아", "흐응", "으응", "아앙", "하앙", "흐아", "히잉", "아응", "하읏", "흐읏", "후우")))


# 자주 틀리는 맞춤법 (자막팀 요청) — 언제나 틀린 표기만 (문맥 따라 맞을 수도 있는 건 안 넣음). 검수 화면 '맞춤법 고치기'도 같은 목록
SPELL = [("되요", "돼요"), ("됬", "됐"), ("어떻해", "어떡해"), ("몇일", "며칠"), ("않돼", "안 돼"), ("안돼", "안 돼"),
         ("웬지", "왠지"), ("왠만", "웬만"), ("금새", "금세"), ("오랫만", "오랜만"), ("어의없", "어이없"), ("뵈요", "봬요"),
         ("할려고", "하려고"), ("할려면", "하려면"), ("설레임", "설렘"), ("바램", "바람"), ("희안", "희한"), ("일일히", "일일이"),
         ("깨끗히", "깨끗이"), ("곰곰히", "곰곰이"), ("짜집기", "짜깁기"), ("내꺼", "내 거"), ("니꺼", "네 거")]


def fix_spelling(t):
    for a, b in SPELL:
        t = t.replace(a, b)
    out = []                                               # 'ㄹ께 → ㄹ게', 'ㄹ껄 → ㄹ걸' (할께·갈께·할껄)
    for i, ch in enumerate(t):
        if ch in "께껄" and i > 0 and 0 <= ord(t[i - 1]) - 0xAC00 < 11172 and (ord(t[i - 1]) - 0xAC00) % 28 == 8:
            ch = "게" if ch == "께" else "걸"
        out.append(ch)
    return "".join(out)


def clean_ko(t):
    """번역 결과 정리: 일본어 문장부호·쓸데없는 기호 지우기, 줄 앞뒤 말줄임표 지우기 (방송본부 자막처럼). 화자 표시 ' || ' 는 남김"""
    t = (t or "").replace("‖", "||")
    t = re.sub(r"[\u3000-\u303f\uff61-\uff65]", " ", t)                      # 、。「」 같은 일본어 부호
    t = re.sub(r"(?<!\|)\|(?!\|)", " ", t)                                    # 혼자 있는 | 는 지움
    t = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣA-Za-z0-9\s.,?!~'\"‘’“”()…\-|]", "", t)        # 화살표·악센트 글자 같은 이상한 기호는 지움
    parts = []
    for p in t.split("||"):
        p = re.sub(r"\.{2,}|…+", "…", p)
        p = re.sub(r"^[\s…,.!?~-]+", "", p)
        p = re.sub(r"[\s…,~]+$", "", p).strip()
        p = re.sub(r"\s*…\s*", " ", p).strip()                                 # 가운데 말줄임표는 띄어쓰기로
        p = re.sub(r"\s{2,}", " ", p)
        p = re.sub(r"\s+([!?])", r"\1", p)                                     # '기분 좋아 !' → '기분 좋아!'
        p = " ".join(w for w in p.split(" ") if not _ko_sound(w)).strip(" ,")   # 하하·흐흐·하하야 같은 소리 낱말은 뺌
        p = re.sub(r"\s*,\s*,", ",", p).strip(" ,")
        p = re.sub(r"(?<=\d)\.(?=\d)", "\x00", p)                            # 3.5 같은 숫자 속 점은 남김
        p = re.sub(r"!+\?|\?!+", "?", p)                                         # '?!' → '?'
        p = re.sub(r"[,.!]+", " ", p).replace("\x00", ".")                      # 쉼표·온점·느낌표는 안 씀 — 물음표·말줄임표만 (방송본부 12/17)
        p = re.sub(r"\s+\?", "?", re.sub(r"\s{2,}", " ", p)).strip()
        if re.search(r"[가-힣A-Za-z0-9]", p):
            parts.append(p)
    return fix_spelling(" || ".join(parts))


def _parse(out, n):
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)．:：]\s*(.*)", line)
        if m and 1 <= int(m.group(1)) <= n:
            t = re.sub(r"\[alt:[^\]]*\]?", "", m.group(2))            # 2차 받아쓰기 표시가 따라 나오면 지움
            t = re.sub(r"[\u3040-\u30ff\u3400-\u9fff]+", "", t)      # 한자·가나가 섞여 나오면 지움 (예: 正真的한)
            got[int(m.group(1)) - 1] = clean_ko(t)
    return got


def _download(url, dst, job, label):
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "mosaic-generator"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fp:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fp.write(b)
            got += len(b)
            if total:
                _log(job, f"{label} 받는 중 (처음 한 번만) {got >> 20}MB / {total >> 20}MB")
    os.replace(tmp, dst)


def _llama_urls(want):
    """llama.cpp 압축 파일 주소 후보들 → [(실행 도구, CUDA 실행 파일 묶음)]. 판은 매일 '미리 보기(Pre-release)'로 올라옴
    1) 깃허브 목록(API)에서 파일 이름으로 찾고  2) 그게 막히면(횟수 제한 등) 새 판 소식(releases.atom)의 판 번호로 주소를 만듦"""
    ua = {"User-Agent": "mosaic-generator"}
    urls = []
    try:
        rels = json.load(urllib.request.urlopen(urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={**ua, "Accept": "application/vnd.github+json"}), timeout=60))
        if isinstance(rels, list):
            for r in rels:
                if r.get("draft"):
                    continue
                al = {a["name"]: a["browser_download_url"] for a in r.get("assets", [])}
                main = [u for n, u in al.items() if n.startswith("llama-") and n.endswith(want)]
                if main:
                    urls.append((main[0], al.get("cudart-llama-" + want)))
    except Exception as e:
        print("llama 목록(API) 실패:", e)
    if not urls:
        try:
            atom = urllib.request.urlopen(urllib.request.Request(
                "https://github.com/ggml-org/llama.cpp/releases.atom", headers=ua), timeout=60).read().decode("utf-8", "ignore")
            for tag in re.findall(r"/releases/tag/(b\d+)", atom):
                b = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
                u = (b + f"llama-{tag}-{want}", b + f"cudart-llama-{want}")
                if u not in urls:
                    urls.append(u)
        except Exception as e:
            print("llama 목록(atom) 실패:", e)
    return urls


def ensure_translator(job=None):
    """번역 모델과 실행 도구가 없으면 받아 둠 (한 번만). → (llama-server 경로, 모델 경로)"""
    import models
    os.makedirs(TR_DIR, exist_ok=True)
    m = models.tr_model()
    TR_REPO_, TR_FILE_, TR_MB_ = m.get("repo", TR_REPO), m.get("file", TR_FILE), m.get("mb", TR_MB)
    gguf = m.get("path") or os.path.join(TR_DIR, TR_FILE_)
    if not os.path.exists(gguf):
        try:
            from huggingface_hub import hf_hub_download
            _log(job, f"번역 모델 받는 중 (처음 한 번만 약 {TR_MB_ / 1000:.1f}GB)")
            watch = _DlWatch(job, TR_DIR, "번역 모델", TR_MB_)
            try:
                p = hf_hub_download(TR_REPO_, TR_FILE_, local_dir=TR_DIR)
            finally:
                watch.close()
            if os.path.abspath(p) != os.path.abspath(gguf):
                shutil.move(p, gguf)
            for old in OLD_TR_FILES:              # 안 쓰는 예전 번역 모델 지워서 자리 확보
                try:
                    os.remove(os.path.join(TR_DIR, old))
                except OSError:
                    pass
        except Exception:
            _download(f"https://huggingface.co/{TR_REPO_}/resolve/main/{TR_FILE_}", gguf, job, "번역 모델")
    exe = _find_server()
    if os.name == "nt" and _has_nvidia() and not _find_server(LLAMA_CUDA_DIR):
        for cv in ("13.1", "12.4"):            # 엔비디아 그래픽카드면 CUDA판 (Vulkan판은 지포스에서 CPU로 돌아 초당 몇 글자밖에 안 나옴)
            try:                               # 13.1 먼저: RTX 50(5060 등) 지원. 드라이버 580 이상 필요(받아쓰기도 580 이상 필요)
                exe = _get_llama(LLAMA_CUDA_DIR, f"bin-win-cuda-{cv}-x64.zip", job, cudart=True)
                break
            except Exception as e:
                print(f"CUDA {cv}판 번역 도구 실패:", e)
    if not exe:
        exe = _get_llama(LLAMA_DIR, "bin-win-vulkan-x64.zip" if os.name == "nt" else "bin-ubuntu-vulkan-x64.tar.gz", job)
    return exe, gguf


def _has_nvidia():
    if shutil.which("nvidia-smi"):
        return True
    w = os.environ.get("WINDIR", r"C:\Windows")
    return os.path.exists(os.path.join(w, "System32", "nvidia-smi.exe"))


def _get_llama(dest, want, job, cudart=False):
    """llama.cpp 실행 도구를 dest 폴더에 받아 풀기. cudart=True면 같은 판의 CUDA 실행 파일 묶음도 함께"""
    os.makedirs(dest, exist_ok=True)
    _log(job, "번역 실행 도구 받는 중 (처음 한 번만)")
    pairs = _llama_urls(want)
    if not pairs:
        raise RuntimeError("번역 실행 도구(llama.cpp) 받을 곳을 찾지 못했어요 (인터넷 확인)")
    z = os.path.join(dest, "llama.zip")
    err = None
    for main, extra in pairs[:3]:              # 갓 올라온 판은 파일이 아직 없을 수 있어서 몇 개 시도
        try:
            _download(main, z, job, "번역 실행 도구")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
            os.remove(z)
            if cudart:
                _download(extra, z, job, "그래픽카드 실행 파일")
                found = _find_server(dest)
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(os.path.dirname(found) if found else dest)
                os.remove(z)
            err = None
            break
        except Exception as e:
            err = e
    if err:
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(f"번역 실행 도구를 받지 못했어요: {err}")
    found = _find_server(dest)
    if not found:
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError("번역 실행 도구 압축을 풀었는데 llama-server가 없어요")
    if os.name != "nt":
        os.chmod(found, 0o755)
    return found


def _find_server(*dirs):
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    for d in dirs or (LLAMA_CUDA_DIR, LLAMA_DIR):
        for dp, _, fs in os.walk(d):
            if name in fs:
                return os.path.join(dp, name)
    return None


def _kill_orphans():
    """예전에 켰다가 검은 창을 닫으며 남겨진 번역 프로그램(llama-server)을 정리 — 주인(파이썬)이 없는데 그래픽카드 메모리만 붙잡고 있는 것들"""
    if os.name != "nt":
        return
    ps = ("Get-CimInstance Win32_Process -Filter \"name='llama-server.exe'\" | "
          "Where-Object { -not (Get-Process -Id $_.ParentProcessId -ErrorAction SilentlyContinue) } | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $_.ProcessId }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.split()
        if out:
            print(f"남아 있던 번역 프로그램 {len(out)}개를 정리했어요 (그래픽카드 메모리 비움)")
            time.sleep(2)
    except Exception as e:
        print("남은 번역 프로그램 정리 실패:", e)


class Translator:
    """llama-server를 띄워 두고 한 줄씩 번역"""

    def __init__(self, job=None, exe=None, gguf=None, ctx=8192, gpu_all=None):
        self.ctx, self.gpu_all = ctx, gpu_all          # 번역 비교기: 대본 전체를 같이 넣느라 더 길게, 큰 모델은 그래픽카드·메모리 나눠 씀
        if exe is None:
            exe, gguf = ensure_translator(job)
        self.url = f"http://127.0.0.1:{LLAMA_PORT}"
        _log(job, "번역 모델 띄우는 중")
        try:
            self._start(exe, gguf)
        except RuntimeError:
            vk = _find_server(LLAMA_DIR)
            if not exe.startswith(LLAMA_CUDA_DIR) or not vk:
                raise
            print("CUDA판으로 못 띄움 → Vulkan판으로")          # 드라이버가 너무 옛날이면
            self._start(vk, gguf)
        self.where = self._where()
        print("번역 모델 위치:", self.where)

    def _start(self, exe, gguf):
        flags = 0x08000000 if os.name == "nt" else 0          # 윈도우에서 검은 창이 따로 안 뜨게
        _kill_orphans()
        logp = os.path.join(TR_DIR, "server.log")
        self.log = open(logp, "w", encoding="utf-8", errors="ignore") if os.path.isdir(TR_DIR) else subprocess.DEVNULL
        import models
        ga = self.gpu_all if self.gpu_all is not None else models.tr_model().get("gpu_all", False)
        gpu = ["-ngl", "999"] if ga else []   # 큰 모델: llama.cpp가 그래픽카드·메모리에 알아서 나눠 올림 (--fit)
        self.p = subprocess.Popen([exe, "-m", gguf, "--port", str(LLAMA_PORT), "--host", "127.0.0.1", *gpu,
                                   "-c", str(self.ctx), "--reasoning-budget", "0"], stdout=self.log, stderr=self.log, creationflags=flags)
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.p.poll() is not None:
                tail = ""
                try:
                    self.log.close()
                    tail = open(logp, encoding="utf-8", errors="ignore").read()[-300:]
                except Exception:
                    pass
                raise RuntimeError("번역 모델을 못 띄웠어요: " + tail.replace("\n", " / "))
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1)
        self.close()
        raise RuntimeError("번역 모델이 5분 안에 준비되지 않았어요")

    def _where(self):
        """server.log에서 모델이 그래픽카드에 몇 층 올라갔는지 → '그래픽카드 33/33층 (CUDA)' 같은 글"""
        try:
            s = open(os.path.join(TR_DIR, "server.log"), encoding="utf-8", errors="ignore").read()
        except Exception:
            return ""
        m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", s)
        dev = "CUDA" if "CUDA" in s else ("Vulkan" if "Vulkan" in s else "")
        if m:
            a, b = m[-1]
            return f"그래픽카드 {a}/{b}층" + (f" ({dev})" if dev else "")
        return "CPU" if not dev else dev

    def chat(self, messages, max_tokens):
        body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0.3, "top_p": 0.8, "top_k": 20,
                           "min_p": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8")
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:      # 느린 PC에서도 묶음이 시간 초과로 통째 버려지지 않게
            d = json.load(r)
        self.calls = getattr(self, "calls", 0) + 1
        self.toks = getattr(self, "toks", 0) + int((d.get("usage") or {}).get("completion_tokens") or 0)
        self.secs = getattr(self, "secs", 0.0) + (time.time() - t0)
        msg = d["choices"][0]["message"]
        if (msg.get("reasoning_content") or "").strip() or "<think>" in (msg.get("content") or ""):
            self.thought = getattr(self, "thought", 0) + 1       # 생각하기를 껐는데도 생각을 했는지 기록
        return d["choices"][0]["message"].get("content") or ""

    def speed(self):
        """지금까지 번역 모델 속도 (글자 조각/초, 부른 횟수) — 느릴 때 원인 보려고"""
        return (getattr(self, "toks", 0) / max(0.1, getattr(self, "secs", 0.0)), getattr(self, "calls", 0), getattr(self, "thought", 0))

    def translate(self, batch, ctx, src="ja", extra=""):
        """여러 줄을 한 번에 (앞 대사를 같이 보여 줘서 흐름에 맞게) → 줄마다 한국어. 번호가 빠진 줄은 한 줄씩 다시"""
        got = _parse(self.chat(_messages(batch, ctx, src, extra), 80 * len(batch) + 64), len(batch))
        res = []
        for i, t in enumerate(batch):
            if i not in got:                  # 번호 자체가 빠진 줄만 다시 (일부러 비운 줄 — 신음 등 — 은 그대로)
                one = _parse(self.chat(_messages([t], (ctx + list(zip(batch[:i], res)))[-CTX:], src, extra), 120), 1)
                got[i] = one.get(0, "")
            res.append(got[i])
        return res

    def close(self):
        try:
            self.p.terminate()
            self.p.wait(10)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass


# ---------------- 클로드 번역 (시험): 지침서(claude_guide.md)대로 순화 의역 ----------------
CLAUDE = {"claude-sonnet": ("claude-sonnet-5-5", 2.0, 10.0, "Sonnet 5.5"),     # (모델 이름, 입력·출력 백만 토큰당 달러, 화면 이름)
          "claude-opus": ("claude-opus-5-5", 4.0, 20.0, "Opus 5.5")}

# 지금 번역 모델에 주는 지시문 중 '형식' 부분만 (순화 금지 같은 말은 빼고 — 순화는 지침서가 정함)
CLAUDE_FORMAT = (
    "\n\n# 입력과 출력 형식 (프로그램이 읽는 방식이라 꼭 지킬 것)\n"
    "- 일본어는 자동 받아쓰기 결과라 잘못 들은 말이 섞여 있다. 앞뒤 흐름과 장면으로 맞는 뜻을 고른다.\n"
    "- 어떤 줄에는 [alt: ...]가 붙어 있다. 두 번째 받아쓰기가 같은 순간에 들은 말이다. 흐름에 맞는 쪽을 골라(둘을 합쳐 고쳐도 됨) "
    "한 번만 번역한다. 다른 쪽을 덧붙여 쓰지 않는다.\n"
    "- 어떤 줄에는 ‖가 있다. 말하는 사람이 바뀌는 곳이다(남자→여자 등). 한국어 줄의 같은 자리에 ' || '를 넣고, 조각 수와 순서를 똑같이 맞춘다. "
    "다른 곳에는 ||를 넣지 않는다.\n"
    "- 말투: 일본어 존댓말(です·ます·ください 등)은 한국어 존댓말, 반말은 반말. 같은 두 사람 사이에서는 앞 줄과 일관되게.\n"
    "- 일본어 소리를 한글로 옮겨 적지 않는다(奥に → '오쿠니' 아님). 사람 이름만 소리대로.\n"
    "- 신음·숨소리만 있는 줄은 빈 줄로 둔다. 줄 안의 쪽·쯉 같은 소리, 웃음소리는 빼고 말만 번역한다.\n"
    "- 'Earlier lines'는 앞에서 이미 번역한 줄이다. 흐름 참고용이고 다시 번역하지 않는다.\n"
    "- TEAM DICTIONARY / TEAM STYLE NOTES / EXAMPLES가 주어지면 이 팀의 규칙이니 따른다. 단, 금지어 규칙이 언제나 먼저다.\n"
    "- 뜻을 알 수 없어서 짐작으로 쓴 줄은 끝에 ⟦?⟧를 붙인다(자막팀이 확인함).\n"
    "- 6번(미성년자) 때문에 번역하면 안 되는 줄은 번역 대신 ⟦미성년⟧ 만 쓴다.\n"
    "- 한국어만 쓴다(한자·가나·[alt] 금지). 입력 줄마다 같은 번호로 한 줄씩, 번호. 번역 — 이것 말고는 아무것도 쓰지 않는다.\n")


GUIDE_CUSTOM = os.path.join(ROOT, "settings", "claude_guide_custom.md")   # 번역 비교기에서 고쳐 저장한 지침서 (있으면 이걸 씀)


def load_guide():
    for p in (GUIDE_CUSTOM, os.path.join(ROOT, "claude_guide.md")):
        try:
            t = open(p, encoding="utf-8").read()
            if t.strip():
                return t
        except Exception:
            pass
    return ""


class ClaudeRefused(Exception):
    pass


class ClaudeTranslator:
    """클로드에게 번역을 맡김 (지침서 + 영상 전체 대사를 같이 보냄). 안 되면 이 PC 번역 모델로 대신 (그 줄은 '확인 필요')"""

    def __init__(self, job=None, eng=None, guide=None, fallback=True):
        """eng: claude-sonnet / claude-opus (없으면 설정값). guide: 지침서 글 (없으면 저장된 지침서). fallback: 안 되면 이 PC 모델로 대신"""
        import models
        cfg = models.load()
        self.job = job
        self.fallback = fallback
        self.key = (cfg.get("claude_key") or "").strip()
        self.model, self.pin, self.pout, name = CLAUDE.get(eng or models.engine(), CLAUDE["claude-sonnet"])
        self.where = "클로드 " + name
        self.flags = {}            # 입력 줄 → 'unsure' / 'minor' / 'refused' / 'fb'
        self.local = None
        self.dead = "" if self.key else "클로드 키가 없어요 (자막 스타일 화면에서 넣어 주세요)"
        self.use = {"in": 0, "out": 0, "cw": 0, "cr": 0}
        self.calls, self.secs = 0, 0.0
        self._set_base(load_guide() if guide is None else guide)
        self.script = ""

    def _set_base(self, guide):
        import models
        ban = models.ban_words()
        self.base = guide + CLAUDE_FORMAT + "\n# 절대 금지어 (설정 목록 — 원문에 있어도 절대 쓰지 않음)\n" + ", ".join(ban) + "\n"

    def set_script(self, lines, title=""):
        """영상 전체 대사 — 먼저 다 읽고 인물·관계·분위기를 파악하게 (한 번 보내면 다음 묶음부터는 싸게 다시 씀).
        title: 영상 파일 이름 (배우 이름이 들어 있으면 받아쓰기가 틀린 이름을 바로잡게)"""
        try:
            os.makedirs(TR_DIR, exist_ok=True)
            open(os.path.join(TR_DIR, "claude_last.log"), "w", encoding="utf-8").close()
        except Exception:
            pass
        head = (f"\n\n# 영상 파일 이름: {title}\n(품번·배우 이름이 들어 있을 수 있다. 받아쓰기가 이름을 잘못 들었으면 이걸로 바로잡는다)" if title else "")
        t = "\n".join(f"{i + 1}. {re.sub(r'\s+', ' ', l.get('src') or '')}" for i, l in enumerate(lines) if (l.get("src") or "").strip())
        self.script = head + "\n\n# 영상 전체 대사 (자동 받아쓰기 · 먼저 끝까지 읽고 흐름을 파악할 것 · 번역은 아래 'Translate'로 주는 줄만)\n" + t

    def _call(self, extra, user, max_tokens):
        system = [{"type": "text", "text": self.base + self.script, "cache_control": {"type": "ephemeral"}}]
        if extra.strip():
            system.append({"type": "text", "text": extra})
        body = json.dumps({"model": self.model, "max_tokens": max_tokens, "system": system,
                           "messages": [{"role": "user", "content": user}]}).encode("utf-8")
        last = None
        for k in range(4):                      # 잠깐 붐비거나 끊기면 조금 쉬었다가 다시
            req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
                "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    d = json.load(r)
            except urllib.error.HTTPError as e:
                msg = ""
                try:
                    msg = (json.load(e).get("error") or {}).get("message", "")
                except Exception:
                    pass
                if e.code in (401, 403):
                    self.dead = "클로드 키가 맞지 않아요 (자막 스타일 화면에서 다시 넣어 주세요)"
                    raise RuntimeError(self.dead)
                if e.code == 400 and "credit" in msg.lower():
                    self.dead = "클로드 계정에 충전된 금액이 없어요"
                    raise RuntimeError(self.dead)
                last = RuntimeError(f"클로드 응답 오류 {e.code}: {msg[:150]}")
                if e.code not in (429, 500, 502, 503, 529):
                    raise last
                time.sleep(5 * (k + 1))
                continue
            except Exception as e:
                last = RuntimeError(f"클로드 연결 실패: {e}")
                time.sleep(5 * (k + 1))
                continue
            self.calls += 1
            self.secs += time.time() - t0
            u = d.get("usage") or {}
            self.use["in"] += int(u.get("input_tokens") or 0)
            self.use["out"] += int(u.get("output_tokens") or 0)
            self.use["cw"] += int(u.get("cache_creation_input_tokens") or 0)
            self.use["cr"] += int(u.get("cache_read_input_tokens") or 0)
            if d.get("stop_reason") == "refusal":
                raise ClaudeRefused()
            out = "".join(b.get("text", "") for b in d.get("content") or [] if b.get("type") == "text")
            try:                                   # 클로드가 실제로 돌려준 글 (문제 생기면 원인 보려고 · 작업마다 새로)
                with open(os.path.join(TR_DIR, "claude_last.log"), "a", encoding="utf-8") as f:
                    f.write(f"=== {time.strftime('%H:%M:%S')} {d.get('stop_reason')}\n--- 보냄\n{user}\n--- 받음\n{out}\n\n")
            except Exception:
                pass
            return out
        raise last

    def cost(self):
        """지금까지 쓴 돈 (달러) — 다시 쓴 지침서·대본은 10%, 처음 저장할 때 125%"""
        u = self.use
        return (u["in"] * self.pin + u["cw"] * self.pin * 1.25 + u["cr"] * self.pin * 0.1 + u["out"] * self.pout) / 1e6

    def speed(self):
        return (self.use["out"] / max(0.1, self.secs), self.calls, 0)

    def chat(self, messages, max_tokens):
        """(예전 방식 호환) 다른 단계가 부를 때"""
        sysm = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(m["content"] for m in messages if m["role"] == "user")
        return self._call(sysm, user, max_tokens)

    @staticmethod
    def _parse(out, n):
        got, fl = {}, {}
        for line in out.splitlines():
            m = re.match(r"\s*(\d+)\s*[.)．:：]\s*(.*)", line)
            if not m or not 1 <= int(m.group(1)) <= n:
                continue
            i, t = int(m.group(1)) - 1, m.group(2)
            if "⟦미성년⟧" in t:
                fl[i], got[i] = "minor", ""
                continue
            if "⟦?⟧" in t or "확인 필요" in t:          # 안내 문구가 자막 글자로 나가지 않게
                fl[i] = "unsure"
                t = re.sub(r"⟦\?⟧|\(?확인 필요[^)]*\)?", "", t)
            t = re.sub(r"\[alt:[^\]]*\]?", "", t)
            t = re.sub(r"[぀-ヿ㐀-鿿]+", "", t)
            got[i] = clean_ko(t)
        return got, fl

    def _user(self, batch, ctx, src):
        u = ""
        if ctx:
            u += "Earlier lines (context only, do not translate):\n" + "\n".join(f"- {a} → {b}" for a, b in ctx) + "\n\n"
        if src == "en":
            u += "(이 영상의 원문은 영어다. 일본어 말투 규칙 대신 관계와 상황에 맞게 존댓말·반말을 고른다.)\n\n"
        return u + "Translate:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch))

    def _fallback(self, batch, ctx, src, extra, why):
        if not self.fallback:
            raise RuntimeError(why)
        if self.local is None:
            _log(self.job, f"클로드 번역이 안 돼서 이 PC 번역 모델로 대신 번역해요 — {why}")
            print("클로드 번역 대신 이 PC 모델:", why)
            self.local = Translator(self.job)
        res = self.local.translate(batch, ctx, src, extra)
        for t in batch:
            self.flags[t] = "fb"
        return res

    def translate(self, batch, ctx, src="ja", extra=""):
        if self.dead:
            return self._fallback(batch, ctx, src, extra, self.dead)
        try:
            got, fl = self._parse(self._call(extra, self._user(batch, ctx, src), 150 * len(batch) + 200), len(batch))
        except ClaudeRefused:
            got, fl = {}, {}                    # 묶음째 거절 → 한 줄씩 다시 물어서 거절한 줄만 비움
        except Exception as e:
            return self._fallback(batch, ctx, src, extra, str(e)[:120])
        res = []
        for i, t in enumerate(batch):
            if i not in got:                    # 번호가 빠진 줄만 한 줄씩 다시
                try:
                    g1, f1 = self._parse(self._call(extra, self._user([t], (ctx + list(zip(batch[:i], res)))[-CTX:], src), 300), 1)
                    got[i] = g1.get(0, "")
                    if 0 in f1:
                        fl[i] = f1[0]
                except ClaudeRefused:
                    got[i], fl[i] = "", "refused"     # 거절한 줄은 이 PC 모델로 대신하지 않음 (순화 없이 번역되면 안 되니까)
                except Exception as e:
                    got[i] = self._fallback([t], (ctx + list(zip(batch[:i], res)))[-CTX:], src, extra, str(e)[:120])[0]
            if i in fl:
                self.flags[t] = fl[i]
            res.append(got[i])
        return res

    def close(self):
        if self.local is not None:
            self.local.close()


def make_translator(job=None):
    """설정의 번역 방식대로: 이 PC 번역 모델 또는 클로드"""
    import models
    return Translator(job) if models.engine() == "local" else ClaudeTranslator(job)


LAST_COST = {}   # 마지막 번역의 클로드 사용량 (자막 완성 메시지·subs.json 에 남김)


BATCH = 16      # 한 번에 번역하는 줄 수 (한 번 부를 때 많이 묶을수록 빠름)
CTX = 8         # 같이 보여 주는 앞 대사 수 (자막팀: 어색한 번역 → 앞 흐름을 더 보고 번역)


FIX_SYSTEM = ("You proofread Japanese speech-recognition output from a Japanese adult video, before it is translated. "
              "Each numbered line is what the main recognizer heard; some also show [alt: ...], what a second recognizer heard "
              "at the same moment. Write the Japanese that was most likely actually said: fix mis-heard words using the alt "
              "text, the earlier lines and common sense (e.g. じゃあみちゃんかな → じゃあ見ちゃうかな, 検疫 → 禁欲 when the scene is "
              "about abstaining, 大友さん → 男優さん). If a line already makes sense, copy it unchanged. Never translate, never "
              "add words that were not said, never merge or drop lines, and keep moans as they are. Output exactly one "
              "Japanese line per numbered input line, with the same number, and nothing else.")


def _parse_ja(out, n):
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S)
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)．:：]\s*(.*)", line)
        if m and 1 <= int(m.group(1)) <= n:
            got[int(m.group(1)) - 1] = re.sub(r"\[alt:[^\]]*\]?", "", m.group(2)).strip()
    return got


def fix_japanese(lines, tr, job=None):
    """번역 전에 받아 적은 일본어를 앞뒤 대사와 2차 받아쓰기로 바로잡음. 처음 받아 적은 말은 src_asr 에 남김"""
    t0 = time.time()
    done = []
    for k in range(0, len(lines), BATCH):
        part = lines[k:k + BATCH]
        u = ""
        if done:
            u += "Earlier lines (already corrected, context only):\n" + "\n".join("- " + x for x in done[-CTX:]) + "\n\n"
        u += "Correct:\n" + "\n".join(f"{i + 1}. {l['src']}" + (f" [alt: {l['alt']}]" if l.get("alt") else "") for i, l in enumerate(part))
        try:
            got = _parse_ja(tr.chat([{"role": "system", "content": FIX_SYSTEM}, {"role": "user", "content": u}], 80 * len(part) + 64), len(part))
        except Exception:
            got = {}
        for i, l in enumerate(part):
            new = got.get(i, "")
            if new and new != l["src"] and len(new) <= len(l["src"]) * 2 + 10:      # 엉뚱하게 길어지면 안 씀
                l["src_asr"] = l["src"]
                l["src"] = new
            done.append(l["src"])
        n = min(k + BATCH, len(lines))
        left = (time.time() - t0) / n * (len(lines) - n)
        _log(job, f"받아 적은 일본어 다듬는 중 {n}/{len(lines)}줄 · 남은 시간 약 {int(left // 60)}분 {int(left % 60)}초",
             60 + int(n * 15 / max(len(lines), 1)))
    return lines


def _looping(ko):
    """번역기가 같은 낱말을 멈추지 못하고 되풀이했는지 (같은 낱말 5번 넘게 연달아)"""
    return bool(re.search(r"(\S+)(?:\s+\1){4,}", ko))


def _unloop(ko):
    """되풀이된 낱말은 두 번까지만 남김"""
    return re.sub(r"(\S+)(?:\s+\1){2,}", r"\1 \1", ko)


def translate_lines(lines, job=None, tr=None, f0=None, prof=None, skip_fix=False, title=""):
    """f0: 목소리 높이 기록 (voice.pitch_track). 있으면 줄 안에서 남/여가 바뀌는 곳을 ‖ 로 표시해서 번역기에 넘김"""
    import voice
    import profiles
    extra = profiles.prompt_part(prof) if prof else ""
    own = tr is None
    tr = tr or make_translator(job)
    if hasattr(tr, "set_script"):
        tr.set_script(lines, title)
    try:
        if lines and lines[0].get("lang", "ja") == "ja" and not skip_fix and FIX_SEPARATE:
            fix_japanese(lines, tr, job)              # (꺼 둠) 따로 다듬는 단계 — 번역할 때 같이 바로잡게 바꿈
        for l in lines:
            src = clean_ja(l["src"])
            tn = voice.turns(src, l["start"], l["end"], f0) if f0 is not None else [(None, src)]
            tn = [x for x in tn if re.search(r"[\u3040-\u30ff\u3400-\u9fffA-Za-z0-9]", x[1])] or [(None, src)]   # 부호만 남은 조각은 버림
            l["turns"] = [t[0] for t in tn]
            l["src_t"] = " ‖ ".join(t[1] for t in tn)
        t0 = time.time()
        bad = 0
        done = []
        for k in range(0, len(lines), BATCH):
            part = lines[k:k + BATCH]
            import tm

            def inp(l):
                return l["src_t"] + (f" [alt: {l['alt']}]" if l.get("alt") else "")   # 다른 받아쓰기도 같이 줘서 번역하면서 바로잡게

            def go(ps, ctx):
                """한 묶음 번역. 실패(시간 초과 등)하면 반으로 나눠 다시 — 묶음 통째로 빈 자막이 되지 않게"""
                try:
                    return tr.translate([inp(l) for l in ps],
                                        ctx, ps[0].get("lang", "ja"), extra + tm.prompt_for([l["src"] for l in ps]))
                except Exception as e:
                    print("번역 묶음 실패, 나눠서 다시:", len(ps), "줄", e)
                    if len(ps) == 1:
                        fail.append(e)
                        return [""]
                    h = len(ps) // 2
                    a = go(ps[:h], ctx)
                    return a + go(ps[h:], (ctx + [(l["src"], k) for l, k in zip(ps[:h], a)])[-CTX:])
            fail = []
            kos = go(part, done[-CTX:])
            bad = bad + 1 if len(fail) == len(part) else 0
            if bad >= 3:                      # 연달아 통째로 안 되면 번역기 자체 문제 → 빈 자막으로 '완성'이라 하지 않고 멈춤
                raise RuntimeError(f"번역이 계속 실패해요: {fail[-1]}")
            for l, ko in zip(part, kos):
                l["ko"] = profiles.apply_replace(ko, prof) if prof else ko
                cc = getattr(tr, "flags", {}).get(inp(l))
                if cc:
                    l["cc"] = cc                  # 클로드 번역 표시: 짐작(unsure)·미성년(minor)·거절(refused)·이 PC 모델로 대신(fb)
                else:
                    l.pop("cc", None)
                l.pop("src_t", None)
                done.append((l["src"], ko))
            n = min(k + BATCH, len(lines))
            left = (time.time() - t0) / n * (len(lines) - n)
            sp_, nc_, th_ = tr.speed()
            _log(job, f"한국어로 번역 중 {n}/{len(lines)}줄 · 남은 시간 약 {int(left // 60)}분 {int(left % 60)}초 · 번역 모델 초당 {sp_:.0f}토큰, {nc_}번 호출"
                 + (f", 생각함 {th_}번" if th_ else ", 생각 안 함") + (f" · {tr.where}" if getattr(tr, "where", "") else ""),
                 75 + int(n * 24 / max(len(lines), 1)))
        try:                                              # 같은 말을 끝없이 되풀이한 번역 → 그 줄만 다시 (방송본부 12/17: '안 안 안 …'이 수십 개 자막으로 쪼개짐)
            for i, l in enumerate(lines):
                if not _looping(l.get("ko") or ""):
                    continue
                _log(job, f"같은 말을 되풀이한 줄 다시 번역 중 ({i + 1}번 줄)", 99)
                ctx = [(lines[j]["src"], lines[j].get("ko", "")) for j in range(max(0, i - CTX), i)]
                try:
                    ko = tr.translate([clean_ja(l["src"])], ctx, l.get("lang", "ja"),
                                      extra + "\nIMPORTANT: a previous attempt got stuck repeating one word. Translate the line once, short, without repeating.")[0]
                except Exception as e:
                    print("되풀이 줄 다시 번역 실패:", e)
                    ko = ""
                if ko and not _looping(ko):
                    l["ko"] = profiles.apply_replace(ko, prof) if prof else ko
                else:
                    l["ko"] = _unloop(l.get("ko") or "")
                    l["tl"] = "loop"
        except Exception as e:
            print("되풀이 검사 실패 (건너뜀):", e)
        try:                                              # 일본어 소리가 그대로 한글로 남은 줄 → 그 줄만 뜻으로 다시 번역 (안 되면 '확인 필요' 표시)
            import translit
            redo = [i for i, l in enumerate(lines) if l.get("ko") and translit.hits(l["src"], l["ko"])]
            for k in range(0, len(redo), BATCH):
                ids = redo[k:k + BATCH]
                _log(job, f"일본어 소리를 그대로 옮긴 줄 다시 번역 중 {min(k + BATCH, len(redo))}/{len(redo)}줄", 99)
                bad_w = sorted({w for i in ids for w in translit.hits(lines[i]["src"], lines[i]["ko"])})
                note = ("\nIMPORTANT: a previous attempt wrote Japanese SOUNDS in Hangul instead of translating ("
                        + ", ".join(bad_w[:12]) + "). Translate the MEANING of every word into natural Korean.")
                ctx = [(lines[j]["src"], lines[j].get("ko", "")) for j in range(max(0, ids[0] - CTX), ids[0])]
                try:
                    kos = tr.translate([clean_ja(lines[i]["src"]) for i in ids], ctx, lines[ids[0]].get("lang", "ja"), extra + note)
                except Exception as e:
                    print("다시 번역 실패:", e)
                    kos = [None] * len(ids)
                for i, ko in zip(ids, kos):
                    if ko and not translit.hits(lines[i]["src"], ko):
                        lines[i]["ko"] = profiles.apply_replace(ko, prof) if prof else ko
                    else:
                        lines[i]["tl"] = translit.hits(lines[i]["src"], ko or lines[i]["ko"]) or True
        except Exception as e:
            print("소리 그대로 검사 실패 (건너뜀):", e)
        alts = [i for i, l in enumerate(lines) if l.get("alt")]     # 다르게 들은 말도 미리 번역해 둠 → 화면의 '이 말로 바꾸기'가 바로 바뀜
        for k in range(0, len(alts), BATCH):
            ids = alts[k:k + BATCH]
            _log(job, f"다르게 들은 말도 미리 번역 중 {min(k + BATCH, len(alts))}/{len(alts)}줄 (검수 때 바로 바꿔 쓰게)", 99)
            try:
                ctx = [(lines[j]["src"], lines[j].get("ko", "")) for j in range(max(0, ids[0] - CTX), ids[0])]
                kos = tr.translate([clean_ja(lines[i]["alt"]) for i in ids], ctx, lines[ids[0]].get("lang", "ja"), extra)
                for i, ko in zip(ids, kos):
                    ko = ko.replace("||", " ").strip()
                    lines[i]["alt_ko"] = profiles.apply_replace(ko, prof) if prof else ko
            except Exception as e:
                print("다르게 들은 말 번역 실패 (검수 때 버튼으로 번역):", e)
    finally:
        LAST_COST.clear()
        if hasattr(tr, "cost"):
            LAST_COST.update(model=tr.where, usd=round(tr.cost(), 4), calls=tr.calls, **tr.use)
            print("클로드 번역 사용량:", LAST_COST)
        if own:
            tr.close()
    return lines


TR_VER = "12"    # 12: 다르게 들은 말도 미리 번역(alt_ko)
POST_VER = "4"   # 번역 뒤 정리(기호 지우기·나누기 등)만 바뀌면 올림 → 번역 모델을 다시 돌리지 않고 몇 초 만에 다시 정리
FIX_VER = "1"
FIX_SEPARATE = False   # 일본어 다듬기를 따로 한 번 더 돌리지 않음 (번역 모델을 두 번 부르느라 2배 걸렸음)    # 일본어 다듬기 방식이 바뀌면 올림 (그대로면 번역 다시 할 때 다듬은 일본어를 다시 씀)     # 번역 방식이 바뀌면 올림 → '번역만 다시 하기' 버튼이 뜸 (받아쓰기는 그대로)


def split_speakers(lines):
    """번역기가 ' || ' 로 표시한 화자 바뀜 처리 (방송본부 자막 형식):
    두 사람이면 한 화면에 두 줄로 '- 가\n- 나', 세 번 이상 주고받으면 시간을 글자 수만큼 나눠 두 사람씩 끊어 보여 줌"""
    out = []
    for l in lines:
        parts = [p.strip(" -") for p in (l.get("ko") or "").split("||") if p.strip(" -")]
        if len(parts) <= 1:
            l["ko"] = parts[0] if parts else (l.get("ko") or "").replace("||", " ").strip()
            out.append(l)
            continue
        groups = [parts[i:i + 2] for i in range(0, len(parts), 2)]
        size = [sum(len(x) for x in g) for g in groups]
        t, dur = l["start"], l["end"] - l["start"]
        for k, g in enumerate(groups):
            e = l["end"] if k == len(groups) - 1 else round(t + dur * size[k] / sum(size), 3)
            n = dict(l, start=round(t, 3), end=e, ko=("- " + g[0] + "\n- " + g[1]) if len(g) == 2 else g[0])
            if k:
                n.pop("alt", None)
            out.append(n)
            t = e
    return out


MAXL = 18      # 한 줄 최대 글자 수 — 방송 기준 띄어쓰기 포함 18자 (방송본부 12/16). 넘으면 엔터로 두 줄 (자동 줄 바꿈 없음)
_KO_MOAN = re.compile(r"[\s,.!?~…\-]*(?:(?:[아으하응앗읏흐후헉흑음읍앙힝히흣]|하아|으응)+[\s,.!?~…\-]*)+")   # 한국어가 감탄·신음 소리뿐
_MOAN = re.compile(r"[\sあぁいぃうぅえぇおぉんっッーゝ〜~はハぁふフひヒ…、。！？!?]+")


def _wrap2(t):
    """한 줄이 길면 가운데에 가까운 띄어쓰기에서 두 줄로"""
    if len(t) <= MAXL or " " not in t:
        return [t]
    sp = [i for i, ch in enumerate(t) if ch == " "]
    cm = [i for i in sp if t[i - 1] in ",?" and max(i, len(t) - i) <= MAXL + 4]   # 쉼표·물음표 뒤에서 끊을 수 있으면 거기서
    i = min(cm or sp, key=lambda x: abs(x - len(t) / 2))
    return [t[:i].strip(), t[i + 1:].strip()]


def _chunks(t):
    """두 줄에 안 들어가는 긴 말을 자막 여러 개로: 쉼표·띄어쓰기에서 끊어 한 자막에 두 줄(약 MAXL*2자)씩"""
    words, out, cur = t.split(" "), [], ""
    for j, w in enumerate(words):
        if cur and cur[-1] in ",?" and len(cur) >= MAXL:          # 쉼표·물음표에서 자막을 나눌 수 있으면 나눔
            out.append(cur)
            cur = ""
        if cur and len(cur) + 1 + len(w) > MAXL * 2 - 2:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        out.append(cur)
    return out


def _voiced(wav, hop=0.01):
    """10ms마다 '소리 있음' 여부 (말소리 대역 크기가 바닥 소음보다 12dB 넘게 크면 있음)"""
    import numpy as np, wave as wv
    with wv.open(wav) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    n = int(sr * hop)
    m = len(x) // n
    if m < 10:
        return None
    fr = x[:m * n].reshape(m, n)
    fr = fr - fr.mean(1, keepdims=True)
    d = np.diff(fr, axis=1)                                  # 낮은 웅웅거림은 덜 보게 (간단한 고역 통과)
    e = 10 * np.log10((d * d).mean(1) + 1e-10)
    floor = float(np.percentile(e, 20))
    v = e > floor + 12
    k = np.ones(5)                                          # 50ms 안의 짧은 틈·잡음은 메움
    v = np.convolve(v.astype(float), k, "same") >= 3
    return v


def snap_times(lines, wav, job=None):
    """줄 시작·끝을 실제 말소리 시작·끝에 맞춤 (자막팀: 소리 없는 곳부터 자막이 뜸 / 말이 끝났는데 남음).
    많이 옮기지 않음 (시작 앞뒤 0.6초, 끝 앞뒤 0.8초 안에서만) · 앞뒤 줄과 겹치지 않게"""
    try:
        v = _voiced(wav)
    except Exception:
        return lines
    if v is None or not lines:
        return lines
    H, N = 0.01, len(v)
    idx = lambda t: max(0, min(N - 1, int(round(t / H))))
    moved = 0
    for i, l in enumerate(lines):
        s0, e0 = float(l["start"]), float(l["end"])
        prev_end = float(lines[i - 1]["end"]) if i > 0 else 0.0
        next_st = float(lines[i + 1]["start"]) if i + 1 < len(lines) else N * H
        glued_prev = i > 0 and abs(prev_end - s0) < 0.06          # 한 문장을 나눈 줄끼리 맞붙은 곳은 그대로
        glued_next = i + 1 < len(lines) and abs(next_st - e0) < 0.06
        s, e = s0, e0
        if not glued_prev:
            a = idx(s0)
            if not v[a]:                                    # 시작이 조용한 곳 → 뒤에 말소리가 시작되면 거기로
                j = next((k for k in range(a, min(N, a + 60)) if v[k]), None)
                if j is not None and j * H < e0 - 0.3:
                    s = j * H - 0.05
            else:                                           # 시작이 말 한가운데 → 앞에서 말이 시작된 곳으로
                j = a
                while j > 0 and v[j - 1] and (a - j) < 60:
                    j -= 1
                if j > 0 and (a - j) < 60:
                    s = j * H - 0.05
        if not glued_next:
            b = idx(e0)
            if v[b]:                                        # 끝났는데 말이 이어짐 → 말이 끝난 곳까지
                j = b
                while j < N - 1 and v[j + 1] and (j - b) < 80:
                    j += 1
                if (j - b) < 80:
                    e = j * H + 0.2
            else:                                           # 끝이 조용한 곳 → 마지막 말소리 바로 뒤로 (조금 남겨 읽을 시간)
                j = next((k for k in range(b, max(-1, b - 80), -1) if v[k]), None)
                if j is not None and j * H > s + 0.3:
                    e = j * H + 0.25
        s = max(s, prev_end + 0.03 if i > 0 else 0.0)
        e = min(e, next_st - 0.03) if i + 1 < len(lines) else e
        if e - s < 0.7:                                     # 너무 짧아지면 원래대로
            s, e = s0, e0
        if abs(s - s0) > 0.12 or abs(e - e0) > 0.12:
            l["start"], l["end"] = round(s, 3), round(e, 3)
            moved += 1
    if job is not None:
        _log(job, f"말소리에 맞춰 시작·끝 다듬음 ({moved}/{len(lines)}줄)")
    return lines


def resegment(lines):
    """방송본부 자막처럼: 순수한 신음만 있는 줄은 빼고, 한 줄은 짧게(MAXL자), 한 자막은 두 줄까지 — 넘치면 시간을 글자 수만큼 나눠 여러 자막으로.
    두 사람 대사(- 가 / - 나)는 그대로"""
    out = []
    for l in lines:
        ko = (l.get("ko") or "").strip().rstrip(".")
        if _looping(ko):                                # 번역기가 같은 말을 되풀이한 줄 (이미 만든 자막) → 줄이고 '확인 필요'
            ko = _unloop(ko)
            l = dict(l, tl="loop")
        if (not ko and _MOAN.fullmatch(l.get("src") or "")) or (ko and _KO_MOAN.fullmatch(ko.replace("\n", " "))):
            continue                                    # 신음·숨소리만 → 자막 안 씀 (방송본부 방식)
        if "\n" in ko or not ko:
            out.append(dict(l, ko=ko))
            continue
        parts = _chunks(ko) if len(ko) > MAXL * 2 else [ko]
        if len(parts) > 1 and (l["end"] - l["start"]) / len(parts) < 1.0:
            parts = [ko]                                # 나누면 한 자막이 1초도 안 됨 → 나누지 않음 (0.05초짜리 자막 여러 개가 생기던 문제)
        if len(parts) == 1:
            out.append(dict(l, ko="\n".join(_wrap2(ko))))
            continue
        t, dur, tot = l["start"], l["end"] - l["start"], sum(len(p) for p in parts)
        for k, p in enumerate(parts):
            e = l["end"] if k == len(parts) - 1 else round(t + dur * len(p) / tot, 3)
            n = dict(l, start=round(t, 3), end=e, ko="\n".join(_wrap2(p)))
            if k:
                n.pop("alt", None)
            out.append(n)
            t = e
    return out


# ---------------- 전체 ----------------
def make_subtitles(src, out_json, job=None, profile=None, retranslate=False, fresh=False):
    """영상 → subs.json. job 에 sub_msg / sub_pct / sub_done / sub_error 를 기록.
    profile: 자막 컨셉 이름(없으면 기본). retranslate: 받아쓰기는 그대로 두고 번역만 다시 (다른 컨셉으로 바꿀 때)"""
    import profiles
    prof = profiles.get(profile)
    d = os.path.dirname(out_json)
    wav = os.path.join(d, "audio16k.wav")
    lang = job_lang(d)
    aid = asr_id(lang)
    try:
        old = None
        if fresh:                                  # 처음부터: 저장된 받아쓰기·번역 결과를 하나도 안 씀
            for x in ("wj", "wj_re"):
                shutil.rmtree(os.path.join(d, x), ignore_errors=True)
            if os.path.exists(out_json):           # 예전 자막은 화면에서 치우고 한 벌만 남겨 둠
                os.replace(out_json, out_json[:-5] + ".prev.json")
        if os.path.exists(out_json) and not fresh:
            try:
                old = json.load(open(out_json, encoding="utf-8"))
            except Exception:
                old = None
        boxes = (old or {}).get("boxes") or []        # 글 상자는 작업자가 직접 쓴 것 — 자막을 다시 만들어도 남김
        if (old and not retranslate and old.get("asr") == aid and old.get("tr") == tr_id()
                and old.get("post") != POST_VER and old.get("tr_lines")):
            lines = [dict(l) for l in old["tr_lines"]]          # 번역은 그대로, 정리만 다시 (몇 초)
            for l in lines:
                l["ko"] = clean_ko(profiles.apply_replace(l.get("ko") or "", prof))
            lines = resegment(split_speakers(lines))
            if os.path.exists(wav):
                lines = snap_times(lines, wav, job)
            old.update(lines=lines, post=POST_VER)
            old.pop("lines_orig", None)
            json.dump(old, open(out_json, "w", encoding="utf-8"), ensure_ascii=False)
            _log(job, f"자막 다시 정리 끝 ({len(lines)}줄)", 100)
            if job is not None:
                job["sub_done"] = True
            return lines
        skip_fix = False
        times = {}
        rebuilt = None
        import models
        wjd = os.path.join(d, "wj")
        if (old and old.get("asr") == ASR_VER_PREV and old.get("asr") != aid and models.pass2() == "anime" and lang == "ja"
                and os.path.isdir(wjd) and any(f.endswith(".pass2.srt") for f in os.listdir(wjd))):
            rebuilt = lines_from_wj(wjd)          # 예전 결과 = 지금과 같은 두 모델·말소리 찾기 → 다시 받아쓰지 않음
        if rebuilt:
            lines = rebuilt
            _log(job, f"받아쓴 결과({len(lines)}줄)를 다시 써요 (처음부터 받아쓰지 않음)", 50)
            if not os.path.exists(wav):
                _log(job, "놓친 곳 다시 듣기용 소리 꺼내는 중", 50)
                extract_audio(src, wav, job, mute=skip_secs(d))
            t_re = time.time()
            lines = relisten(wav, lines, job)
            times["다시 듣기"] = round(time.time() - t_re)
            json.dump({"lines": lines, "translated": False, "asr": aid, **({"boxes": boxes} if boxes else {})}, open(out_json, "w", encoding="utf-8"), ensure_ascii=False)
        elif (old and old.get("asr") == aid and (old.get("asr_lines") or old.get("lines"))
                and (retranslate or not old.get("translated") or old.get("tr") != tr_id())):
            lines = [dict(l) for l in (old.get("asr_lines") or old["lines"])]   # 받아쓰기는 그대로 → 번역만 다시
            if old.get("tr_lines") and old.get("fix") == FIX_VER and len(old["tr_lines"]) == len(lines):
                for l, t in zip(lines, old["tr_lines"]):       # 다듬어 둔 일본어 다시 씀 (다듬기 단계 건너뜀)
                    l["src"] = t.get("src", l["src"])
                    if t.get("src_asr"):
                        l["src_asr"] = t["src_asr"]
                skip_fix = True
            for l in lines:
                l.pop("ko", None)
            _log(job, f"받아 적은 {len(lines)}줄로 번역만 다시 해요 (컨셉: {prof.get('name', '')})", 60)
        else:
            _log(job, "말소리 꺼내는 중", 1)
            extract_audio(src, wav, job, mute=skip_secs(d))
            import wave
            with wave.open(wav) as w:
                dur = w.getnframes() / float(w.getframerate())
            t_asr = time.time()
            lines = transcribe(wav, dur, job, prof.get("asr_words"), lang)
            times["받아쓰기"] = round(time.time() - t_asr)
            if lang == "ja":                       # 놓친 곳 다시 듣기는 일본어 모델로만
                t_re = time.time()
                lines = relisten(wav, lines, job)
                times["다시 듣기"] = round(time.time() - t_re)
            json.dump({"lines": lines, "translated": False, "asr": aid, **({"boxes": boxes} if boxes else {})}, open(out_json, "w", encoding="utf-8"), ensure_ascii=False)
        sk = skip_secs(d)
        if sk:                                             # 컷 편집에서 뺀 구간의 줄은 버림 (번역도 안 함)
            lines = [l for l in lines if not any(a <= (l["start"] + l["end"]) / 2 <= b for a, b in sk)]
        raw = [dict(l) for l in lines]                    # 받아쓰기 원본 (나중에 번역만 다시 할 때 씀)
        f0 = None
        try:                                               # 목소리 높이로 남/여 구분 (하이픈 자막용) — 기록은 작업 폴더에 보관
            import voice
            f0c = os.path.join(d, "voice_f0.npy")
            if not os.path.exists(f0c) and not os.path.exists(wav):
                _log(job, "목소리 구분용 소리 꺼내는 중", 60)
                extract_audio(src, wav, job, mute=skip_secs(d))
            _log(job, "남자·여자 목소리 구분 중", 60)
            f0 = voice.pitch_track(wav, f0c)
        except Exception:
            traceback.print_exc()
        t_tr = time.time()
        translate_lines(lines, job, f0=f0, prof=prof, skip_fix=skip_fix, title=os.path.splitext(os.path.basename(src))[0])
        times["번역"] = round(time.time() - t_tr)
        tr_lines = [{k: v for k, v in l.items() if k not in ("src_t",)} for l in lines]
        lines = resegment(split_speakers([dict(l) for l in lines]))
        if os.path.exists(wav):
            lines = snap_times(lines, wav, job)
        json.dump({"lines": lines, "asr_lines": raw, "tr_lines": tr_lines, "translated": True, "asr": aid, "tr": tr_id(),
                   "post": POST_VER, "fix": FIX_VER, "times": times, "claude": dict(LAST_COST) or None,
                   "profile": prof.get("id"), "profile_name": prof.get("name"), "pver": profiles.version(prof), **({"boxes": boxes} if boxes else {})},
                  open(out_json, "w", encoding="utf-8"), ensure_ascii=False)
        _log(job, f"자막 완성 ({len(lines)}줄) · " + " · ".join(f"{k} {v // 60}분 {v % 60}초" for k, v in times.items())
             + (f" · {LAST_COST['model']} 비용 약 ${LAST_COST['usd']:.2f}" if LAST_COST else ""), 100)
        if job is not None:
            job["sub_done"] = True
        return lines
    except Exception as e:
        traceback.print_exc()
        if job is not None:
            job["sub_error"] = str(e)[:300]
            job["sub_done"] = True
        raise
    # 소리 파일(16kHz, 20분에 약 40MB)은 남겨 둠: 검수자가 일본어를 고치면 그 구간 소리를 받아쓰기 공부 자료로 바로 잘라 씀
    # (지우면 고칠 때마다 수십 GB 원본에서 다시 꺼내느라 저장이 몇 분씩 멈춤)


# ---------------- 자막 파일 ----------------
def _ts(t, sep=","):
    t = max(0.0, t)
    h, m = int(t // 3600), int(t % 3600 // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{int(s):02d}{sep}{int(round((s - int(s)) * 1000)) % 1000:03d}"


def to_srt(lines, field="ko"):
    out = []
    k = 0
    for l in lines:
        text = (l.get(field) or "").strip()
        if not text or l.get("del"):
            continue
        k += 1
        out.append(f"{k}\n{_ts(l['start'])} --> {_ts(l['end'])}\n{text}\n")
    return "\n".join(out)
