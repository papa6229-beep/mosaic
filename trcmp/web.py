"""번역 비교기 — 같은 대본·같은 지침서로 클로드와 이 PC 번역 모델들을 나란히 비교 (포그 자막 스튜디오와 별개 프로그램)
대본은 붙여 넣은 글(게임 대본·상황극·SRT) 또는 포그 자막 스튜디오의 subs.json / .fog (받아쓰기 두 가지가 같이 들어 있음)"""
import os, re, io, csv, json, time, zipfile, threading, traceback
from flask import Flask, request, jsonify, Response

ROOT = os.path.dirname(os.path.abspath(__file__))
SET = os.path.join(ROOT, "settings", "cfg.json")
OUT = os.path.join(ROOT, "results")
PORT = 7890

import engine
import llm

BAN_DEFAULT = ["자지", "보지", "보짓물", "페니스", "고추", "성기", "음경", "질", "음순", "고환", "항문", "애널", "후장",
               "자궁", "유두", "발기", "오르가즘", "정자", "좆", "씹"]
HF = "https://huggingface.co/{}/resolve/main/{}"
MODELS = [
    {"id": "claude-sonnet", "label": "클로드 Sonnet 5.5", "kind": "claude", "note": "인터넷 · 키 필요"},
    {"id": "claude-opus", "label": "클로드 Opus 5.5", "kind": "claude", "note": "인터넷 · 키 필요 · 표현력 더 좋음"},
    {"id": "q9", "label": "Qwen3.5 9B 무검열", "kind": "local", "note": "지금 포그 자막 스튜디오 모델 · 약 5GB · 그래픽카드 8GB에 다 들어감",
     "repo": "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive", "file": "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf", "mb": 5300, "gpu_all": True},
    {"id": "q36", "label": "Qwen3.6 35B-A3B 무검열", "kind": "local", "note": "약 21GB · 그래픽카드+메모리 나눠 씀 (메모리 32GB 이상)",
     "repo": "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive", "file": "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf", "mb": 21000, "gpu_all": False},
    {"id": "g4", "label": "Gemma 4 26B-A4B 무검열", "kind": "local", "note": "약 17GB · 그래픽카드+메모리 나눠 씀 (메모리 32GB 이상)",
     "repo": "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP", "file": "Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf", "mb": 16800, "gpu_all": False},
    {"id": "custom", "label": "직접 고른 GGUF 파일", "kind": "file", "note": "아래 칸에 파일 위치"},
]

app = Flask(__name__)
JOB = {"running": False, "msg": "", "res": {}, "lines": [], "title": "", "order": [], "at": ""}


def cfg():
    d = {"key": "", "ban": "", "custom": ""}
    try:
        d.update(json.load(open(SET, encoding="utf-8")))
    except Exception:
        pass
    return d


def save_cfg(d):
    os.makedirs(os.path.dirname(SET), exist_ok=True)
    json.dump(d, open(SET, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def ban_words():
    w = [x.strip() for x in (cfg().get("ban") or "").replace(",", "\n").splitlines() if x.strip()]
    return w or list(BAN_DEFAULT)


# ---------------- 대본 읽기 ----------------
def parse_text(t):
    """붙여 넣은 글 → 대사 줄. 게임 대본(「」·<NAME_PLATE>)이면 대사만, SRT면 자막 글자만, 아니면 줄마다"""
    t = (t or "").replace("\r", "")
    if "-->" in t:
        out = []
        for blk in re.split(r"\n\s*\n", t.strip()):
            ls = [l.strip() for l in blk.splitlines() if l.strip()]
            ls = [l for l in ls if "-->" not in l and not re.fullmatch(r"\d+", l)]
            if ls:
                out.append({"src": " ".join(ls)})
        return out
    rows = [r.strip() for r in t.split("\n")]
    if any("「" in r or r.startswith("（") for r in rows):
        out, who, buf = [], "", None
        for r in rows:
            if not r:
                continue
            m = re.match(r"<NAME_PLATE>\s*(.*)", r)
            if m:
                who = m.group(1).strip()
                continue
            if r.startswith(("<", "//")):
                continue
            if buf is not None:
                buf += r
                if re.search(r"[」）]", r):
                    out.append({"who": who, "src": buf.strip("「」（）")})
                    buf = None
                continue
            if r.startswith(("「", "（")):
                if re.search(r"[」）]$", r):
                    out.append({"who": who, "src": r.strip("「」（）")})
                else:
                    buf = r
        return out
    return [{"src": r} for r in rows if r and not r.startswith(("<", "//"))]


def parse_subs(d):
    """포그 자막 스튜디오 subs.json → 받아쓰기 그대로의 줄 (1차 + 2차가 다르게 들은 말)"""
    src = d.get("asr_lines") or d.get("tr_lines") or d.get("lines") or []
    out = []
    for l in src:
        s = (l.get("src") or "").strip()
        if not s or re.search(r"WhisperJAV\s*\d", s):
            continue
        out.append({"src": s, **({"alt": l["alt"]} if l.get("alt") else {}), "start": l.get("start")})
    return out


@app.post("/load")
def load():
    f = request.files.get("file")
    if f:
        name = f.filename or ""
        data = f.read()
        title = os.path.splitext(os.path.basename(name))[0]
        try:
            if name.lower().endswith(".fog"):
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    meta = json.loads(z.read("meta.json").decode("utf-8"))
                    title = os.path.splitext(meta.get("name") or title)[0]
                    lines = parse_subs(json.loads(z.read("job/subs.json").decode("utf-8")))
            elif name.lower().endswith(".json"):
                lines = parse_subs(json.loads(data.decode("utf-8-sig")))
            else:
                lines = parse_text(data.decode("utf-8-sig", errors="ignore"))
        except KeyError:
            return jsonify(error="이 작업 파일에는 자막(subs.json)이 없어요 — 자막을 만든 뒤 저장한 작업 파일을 넣어 주세요"), 400
        except Exception as e:
            return jsonify(error=f"파일을 읽지 못했어요: {e}"), 400
    else:
        b = request.get_json(silent=True) or {}
        lines, title = parse_text(b.get("text") or ""), ""
    if not lines:
        return jsonify(error="번역할 대사를 찾지 못했어요"), 400
    return jsonify(lines=lines, title=title)


# ---------------- 설정·지침서 ----------------
@app.route("/cfg", methods=["GET", "POST"])
def cfg_api():
    d = cfg()
    if request.method == "POST":
        b = request.get_json(silent=True) or {}
        if (b.get("key") or "").strip():
            d["key"] = b["key"].strip()
        for k in ("ban", "custom"):
            if k in b:
                d[k] = b[k]
        save_cfg(d)
    ms = []
    for m in MODELS:
        have = None
        if m["kind"] == "local":
            have = os.path.exists(os.path.join(llm.TR_DIR, m["file"]))
        ms.append(dict(m, have=have))
    k = d.get("key") or ""
    return jsonify(key_set=("····" + k[-4:]) if k else "", ban=ban_words(), custom=d.get("custom", ""), models=ms,
                   guide=engine.load_guide(), guide_custom=os.path.exists(engine.GUIDE_CUSTOM))


@app.post("/guide")
def guide_save():
    t = (request.get_json(silent=True) or {}).get("text") or ""
    os.makedirs(os.path.dirname(engine.GUIDE_CUSTOM), exist_ok=True)
    open(engine.GUIDE_CUSTOM, "w", encoding="utf-8").write(t)
    return jsonify(ok=True)


@app.post("/guide/reset")
def guide_reset():
    try:
        os.remove(engine.GUIDE_CUSTOM)
    except OSError:
        pass
    return jsonify(guide=engine.load_guide(default=True))


# ---------------- 돌리기 ----------------
def _run(lines, title, ids, guide):
    JOB.update(running=True, res={}, lines=lines, title=title, order=ids, at=time.strftime("%Y%m%d_%H%M%S"))
    ban = ban_words()
    c = cfg()
    exe = None
    for mid in ids:
        m = next((x for x in MODELS if x["id"] == mid), None)
        if not m:
            continue
        label = m["label"] if mid != "custom" else os.path.basename(c.get("custom") or "직접 고른 파일")
        r = JOB["res"][mid] = {"name": label, "out": [], "secs": 0, "usd": 0, "calls": 0, "error": "", "state": "준비 중"}
        eng = None
        t0 = time.time()
        try:
            if m["kind"] == "claude":
                eng = engine.ClaudeEngine(guide, ban, c.get("key") or "", mid)
            else:
                job = {}
                watch = threading.Event()

                def show(job=job, r=r):
                    while not watch.is_set():
                        if job.get("msg"):
                            r["state"] = job["msg"]
                        time.sleep(0.5)
                threading.Thread(target=show, daemon=True).start()
                try:
                    exe = exe or llm.ensure_tools(job)
                    if m["kind"] == "file":
                        gguf = (c.get("custom") or "").strip().strip('"')
                        if not os.path.isfile(gguf):
                            raise RuntimeError("직접 고른 GGUF 파일이 없어요: " + gguf)
                        ga = False
                    else:
                        gguf = llm.ensure_model(m["file"], HF.format(m["repo"], m["file"]), m["mb"], job)
                        ga = m["gpu_all"]
                    job["msg"] = "번역 모델 띄우는 중 (큰 모델은 몇 분 걸려요)"
                    t0 = time.time()
                    eng = engine.LocalEngine(guide, ban, label, exe, gguf, ga, job)
                finally:
                    watch.set()
            r["state"] = "번역 중"
            JOB["msg"] = f"{label} 번역 중"

            def prog(n, tot, r=r, t0=t0):
                r["state"] = f"번역 중 {n}/{tot}줄"
                r["secs"] = round(time.time() - t0)
            r["out"] = eng.run(lines, title, prog)
            r.update(secs=round(time.time() - t0), usd=round(eng.usd, 4), calls=eng.calls, state="끝")
        except Exception as e:
            traceback.print_exc()
            r.update(error=str(e)[:300], state="실패", secs=round(time.time() - t0))
        finally:
            if eng:
                eng.close()
    JOB["running"] = False
    JOB["msg"] = "끝"
    try:
        os.makedirs(OUT, exist_ok=True)
        json.dump({k: JOB[k] for k in ("lines", "title", "order", "res", "at")},
                  open(os.path.join(OUT, f"비교_{JOB['at']}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception:
        traceback.print_exc()


@app.post("/run")
def run():
    if JOB["running"]:
        return jsonify(error="이미 돌아가는 중이에요"), 409
    b = request.get_json(silent=True) or {}
    lines, ids = b.get("lines") or [], b.get("models") or []
    if not lines or not ids:
        return jsonify(error="대본과 모델을 골라 주세요"), 400
    threading.Thread(target=_run, args=(lines, b.get("title") or "", ids, b.get("guide") or engine.load_guide()), daemon=True).start()
    return jsonify(ok=True)


@app.get("/status")
def status():
    return jsonify(running=JOB["running"], msg=JOB["msg"], res=JOB["res"], order=JOB["order"])


@app.get("/result.csv")
def result_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    ids = [i for i in JOB["order"] if i in JOB["res"]]
    w.writerow(["번호", "원문", "다르게 들은 말"] + [JOB["res"][i]["name"] for i in ids])
    for n, l in enumerate(JOB["lines"]):
        row = [n + 1, l.get("src", ""), l.get("alt", "")]
        for i in ids:
            o = JOB["res"][i]["out"]
            row.append((o[n]["ko"] + (f" [{o[n]['flag']}]" if o[n]["flag"] else "")) if n < len(o) else "")
        w.writerow(row)
    return Response("﻿" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=compare_{JOB['at'] or 'result'}.csv"})


@app.get("/")
def index():
    return Response(open(os.path.join(ROOT, "index.html"), encoding="utf-8").read(), mimetype="text/html")


if __name__ == "__main__":
    print(f"번역 비교기 — http://127.0.0.1:{PORT}  (이 창을 닫으면 꺼져요)")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
