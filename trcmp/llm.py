"""번역 모델(llama.cpp) 받기·띄우기 — 번역 비교기용 (HTML 번역 실행기의 것을 가져와 여러 모델을 고를 수 있게 고침)"""
import os, re, json, time, shutil, zipfile, subprocess, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
TR_DIR = os.path.join(ROOT, "models", "translate")
LLAMA_DIR = os.path.join(ROOT, "tools", "llama")
LLAMA_CUDA_DIR = os.path.join(ROOT, "tools", "llama-cuda")
LLAMA_PORT = 8774                       # 모자이크 생성기(8771)·이미지 번역기(8772)·HTML 번역 실행기(8773)와 같이 켜도 안 부딪치게
TR_REPO = "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive"
TR_FILE = "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
TR_MB = 5300


def _log(job, msg, pct=None):
    if job is not None:
        job["msg"] = msg
    print(msg)


def ensure_translator(job=None):
    """번역 모델과 실행 도구가 없으면 받아 둠 (한 번만). → (llama-server 경로, 모델 경로)"""
    os.makedirs(TR_DIR, exist_ok=True)
    gguf = os.path.join(TR_DIR, TR_FILE)
    if not os.path.exists(gguf):
        _borrow(gguf, job)
    if not os.path.exists(gguf):
        _download(f"https://huggingface.co/{TR_REPO}/resolve/main/{TR_FILE}", gguf, job, f"번역 모델(약 {TR_MB / 1000:.1f}GB)")
    if os.name == "nt" and _has_nvidia() and not _find_server(LLAMA_CUDA_DIR):
        _borrow_tools(job)
    exe = _find_server()
    if os.name == "nt" and _has_nvidia() and not _find_server(LLAMA_CUDA_DIR):
        for cv in ("13.1", "12.4"):            # 엔비디아면 CUDA판 (13.1: RTX 50 지원, 드라이버 580 이상)
            try:
                exe = _get_llama(LLAMA_CUDA_DIR, f"bin-win-cuda-{cv}-x64.zip", job, cudart=True)
                break
            except Exception as e:
                print(f"CUDA {cv}판 번역 도구 실패:", e)
    if not exe:
        exe = _get_llama(LLAMA_DIR, "bin-win-vulkan-x64.zip" if os.name == "nt" else "bin-ubuntu-vulkan-x64.tar.gz", job)
    return exe, gguf


def ensure_model(fname, url, mb, job=None):
    """번역 비교기 모델: 없으면 옆 프로그램에서 가져오거나 받음 → 모델 경로"""
    os.makedirs(TR_DIR, exist_ok=True)
    gguf = os.path.join(TR_DIR, fname)
    if not os.path.exists(gguf):
        _borrow(gguf, job)
    if not os.path.exists(gguf):
        _download(url, gguf, job, f"{fname} (약 {mb / 1000:.1f}GB)")
    return gguf


def ensure_tools(job=None):
    """번역 실행 도구(llama-server)만"""
    os.makedirs(TR_DIR, exist_ok=True)
    if os.name == "nt" and _has_nvidia() and not _find_server(LLAMA_CUDA_DIR):
        _borrow_tools(job)
    exe = _find_server()
    if os.name == "nt" and _has_nvidia() and not _find_server(LLAMA_CUDA_DIR):
        for cv in ("13.1", "12.4"):
            try:
                exe = _get_llama(LLAMA_CUDA_DIR, f"bin-win-cuda-{cv}-x64.zip", job, cudart=True)
                break
            except Exception as e:
                print(f"CUDA {cv}판 번역 도구 실패:", e)
    if not exe:
        exe = _get_llama(LLAMA_DIR, "bin-win-vulkan-x64.zip" if os.name == "nt" else "bin-ubuntu-vulkan-x64.tar.gz", job)
    return exe


def _borrow(gguf, job):
    """같은 PC 옆 폴더(이미지 번역기·모자이크 생성기)에 이미 받아 둔 같은 번역 모델이 있으면 그걸 가져다 씀 (5GB 다시 안 받게)"""
    up = os.path.dirname(ROOT)
    try:
        sibs = [os.path.join(up, d) for d in os.listdir(up)]
    except OSError:
        return
    for d in sibs:
        for sub in (("models", "translate"), ("cache", "translate"), ("models",)):
            src = os.path.join(d, *sub, os.path.basename(gguf))
            if os.path.abspath(src) != os.path.abspath(gguf) and os.path.isfile(src):
                _log(job, "옆 프로그램에 받아 둔 번역 모델을 가져오는 중")
                try:
                    os.link(src, gguf)                     # 같은 드라이브면 복사 없이 바로 (용량도 안 늘어남)
                except OSError:
                    shutil.copyfile(src, gguf + ".part")
                    os.replace(gguf + ".part", gguf)
                return


def _borrow_tools(job):
    """옆 폴더(이미지 번역기·모자이크 생성기)에 이미 받아 둔 그래픽카드용 번역 실행 도구가 있으면 복사해 옴"""
    up = os.path.dirname(ROOT)
    try:
        sibs = [os.path.join(up, d) for d in os.listdir(up)]
    except OSError:
        return
    for d in sibs:
        src = os.path.join(d, "tools", "llama-cuda")
        if os.path.abspath(src) != os.path.abspath(LLAMA_CUDA_DIR) and _find_server(src):
            _log(job, "옆 프로그램의 번역 실행 도구를 가져오는 중")
            try:
                shutil.copytree(src, LLAMA_CUDA_DIR, dirs_exist_ok=True)
                return
            except Exception as e:
                print("가져오기 실패:", e)


def _download(url, dst, job, label):
    """받다가 끊기면 다음에 이어서 받음 (큰 모델 20GB 대비)"""
    tmp = dst + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    h = {"User-Agent": "translate-compare"}
    if have:
        h["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:                     # 이어 받기를 안 해 주면 처음부터
            have = 0
        fp = open(tmp, "ab" if have else "wb")
        total = int(r.headers.get("Content-Length") or 0) + have
        got = have
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fp.write(b)
            got += len(b)
            if total:
                _log(job, f"{label} 받는 중 (처음 한 번만) {got >> 20}MB / {total >> 20}MB")
        fp.close()
    os.replace(tmp, dst)


def _llama_urls(want):
    """llama.cpp 압축 파일 주소 후보들 → [(실행 도구, CUDA 실행 파일 묶음)]. 판은 매일 '미리 보기(Pre-release)'로 올라옴
    1) 깃허브 목록(API)에서 파일 이름으로 찾고  2) 그게 막히면(횟수 제한 등) 새 판 소식(releases.atom)의 판 번호로 주소를 만듦"""
    ua = {"User-Agent": "html-translator"}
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


# 번역 결과에 한국어(한글)·숫자·문장부호만 나오게 묶는 규칙 — 일본어·영어·중국어가 섞여 나오는 것을 원천 차단
# (번역 모델이 글자를 고를 때 이 밖의 글자는 아예 못 고름. 사람·장소 이름도 한글로 적게 됨)
KO_GRAMMAR = r"""
root ::= line ("\n" line)*
line ::= [0-9]+ ". " ch*
ch ::= [\uAC00-\uD7A3\u3131-\u318E0-9 .,!?~:;%/+*&#@=<>()'"\x2D\u2026\u2025\u300C\u300D\u300E\u300F\uFF08\uFF09\u2015\u2014\u2013\u30FC\u266A\u2661\u2665\u2606\u2605\u30FB\u201C\u201D\u2018\u2019\uFF01\uFF1F\u3001\u3002\uFF5E\u301C\u3000]
"""


class Translator:
    """llama-server를 띄워 두고 한 줄씩 번역"""

    def __init__(self, job=None, exe=None, gguf=None, ctx=8192, gpu_all=True):
        self.ctx, self.gpu_all = ctx, gpu_all            # 큰 모델(gpu_all=False)은 llama.cpp가 그래픽카드·메모리에 알아서 나눠 올림
        if exe is None:
            exe, gguf = ensure_translator(job)
        self.url = f"http://127.0.0.1:{LLAMA_PORT}"
        _log(job, "번역 모델 띄우는 중")
        try:                                               # 그래픽카드 메모리가 이미 차 있으면 번역 모델이 못 올라가고 CPU로 돎
            smi = shutil.which("nvidia-smi") or os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvidia-smi.exe")
            free = int(subprocess.run([smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                                      text=True, timeout=15).stdout.split()[0])
            if free < 6000:
                print(f"[알림] 그래픽카드 메모리가 {free}MB밖에 안 남았어요. 이미지 번역기·모자이크 생성기 같은 다른 프로그램을 끄고 다시 켜 주세요.")
                _log(job, "그래픽카드 메모리 부족 — 다른 프로그램(이미지 번역기 등)을 끄고 다시 켜 주세요")
        except Exception:
            pass
        try:
            self._start(exe, gguf)
        except RuntimeError:
            vk = _find_server(LLAMA_DIR)
            if not exe.startswith(LLAMA_CUDA_DIR) or not vk:
                raise
            print("CUDA판으로 못 띄움 → Vulkan판으로")          # 드라이버가 너무 옛날이면
            self._start(vk, gguf)
        self.where = self._where()
        if _has_nvidia() and not self._on_gpu():           # 그래픽카드가 있는데 CPU로 돌면 아주 느림
            self._diag(exe)
            if os.name == "nt" and exe.startswith(LLAMA_CUDA_DIR):
                try:                                       # CUDA판이 이 PC 드라이버와 안 맞을 때가 많음 → 어느 드라이버에서나 도는 Vulkan판으로
                    print("그래픽카드용 다른 실행 도구(Vulkan)로 다시 띄워 볼게요…")
                    vk = _find_server(LLAMA_DIR) or _get_llama(LLAMA_DIR, "bin-win-vulkan-x64.zip", job)
                    self.close()
                    self._start(vk, gguf)
                    self.where = self._where()
                except Exception as e:
                    print("Vulkan판도 실패:", e)
        print("번역 모델 위치:", "그래픽카드" if self._on_gpu() else self.where)

    def _on_gpu(self):
        """이 번역 프로그램이 실제로 그래픽카드 메모리를 쓰고 있나 (nvidia-smi 로 직접 확인)"""
        if "그래픽카드" in (self.where or ""):
            return True
        try:
            smi = shutil.which("nvidia-smi") or os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvidia-smi.exe")
            out = subprocess.run([smi, "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout
            return str(self.p.pid) in out.split()
        except Exception:
            return False

    def _diag(self, exe):
        print("[알림] 그래픽카드를 못 쓰고 CPU로 돌고 있어요. 이 창을 캡처해서 보내 주세요:")
        print("  실행 도구:", exe)
        try:
            smi = shutil.which("nvidia-smi") or os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvidia-smi.exe")
            print("  그래픽카드:", subprocess.run([smi, "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"],
                                               capture_output=True, text=True, timeout=15).stdout.strip())
        except Exception as e:
            print("  그래픽카드 확인 실패:", e)
        try:
            d = os.path.dirname(exe)
            print("  도구 폴더 dll:", ", ".join(f for f in os.listdir(d) if f.lower().endswith(".dll") and re.search(r"cuda|cublas|cudart|vulkan|ggml", f, re.I)))
            s = open(os.path.join(TR_DIR, "server.log"), encoding="utf-8", errors="ignore").read().splitlines()
            for l in [l for l in s if re.search(r"cuda|vulkan|gpu|device|backend|error|fail|offload|ggml", l, re.I)][:15] or s[:15]:
                print("   ", l[:170])
        except Exception as e:
            print("  기록 읽기 실패:", e)

    def _start(self, exe, gguf):
        flags = 0x08000000 if os.name == "nt" else 0          # 윈도우에서 검은 창이 따로 안 뜨게
        _kill_orphans()
        logp = os.path.join(TR_DIR, "server.log")
        self.log = open(logp, "w", encoding="utf-8", errors="ignore") if os.path.isdir(TR_DIR) else subprocess.DEVNULL
        gpu = ["-ngl", "999"] if self.gpu_all else []
        self.p = subprocess.Popen([exe, "-m", gguf, "--port", str(LLAMA_PORT), "--host", "127.0.0.1", *gpu,
                                   "-c", str(self.ctx), "--reasoning-budget", "0"], stdout=self.log, stderr=self.log, creationflags=flags)
        t0 = time.time()
        while time.time() - t0 < 900:                 # 큰 모델은 하드에서 읽느라 오래 걸릴 수 있음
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

    def stream(self, messages, max_tokens, grammar=KO_GRAMMAR):
        """번역 글자를 만들어지는 대로 조금씩 돌려줌 (화면에 바로바로 찍으려고)"""
        body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0.3, "top_p": 0.8, "top_k": 20,
                           "min_p": 0, "stream": True, "cache_prompt": True, **({"grammar": grammar} if grammar else {}),
                           "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8")
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    piece = json.loads(data)["choices"][0]["delta"].get("content") or ""
                except Exception:
                    continue
                if piece:
                    yield piece

    def chat(self, messages, max_tokens, grammar=None):
        body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0.3, "top_p": 0.8, "top_k": 20,
                           "min_p": 0, **({"grammar": grammar} if grammar else {}),
                           "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8")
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

    def close(self):
        try:
            self.p.terminate()
            self.p.wait(10)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass
