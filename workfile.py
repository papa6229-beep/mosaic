"""작업 파일(.fog): 팀끼리 작업을 주고받는 파일. 프리미어 프로젝트처럼 영상은 안 들어가고 '어디에 블러, 어디에 자막'만 들어감 (몇 MB).
- 저장: 작업 폴더의 기록(블러 계획·검수에서 고친 것·자막·컷 편집)을 zip 하나로
- 열기: 같은 원본(이름+크기)으로 만든 작업이 이 PC에 있으면 거기에 빠진 부분만 채움 (블러 / 자막 / 컷 편집 따로).
        같은 부분이 양쪽에 다르게 있으면 어느 쪽을 쓸지 물어봄. 없으면 새 작업으로
- 원본 영상은 각자 PC에 있는 것을 씀 (처음 열 때 위치를 한 번만 알려 주면 됨)"""
import os, io, re, json, time, uuid, socket, zipfile, hashlib

EXT = ".fog"
SKIP = {"out_paths.json", "cut_outs.json", "ana.json", "wave.json", "parts.txt"}   # 이 PC에만 해당하거나 다시 만들 수 있는 것
SUBS_FILES = ("subs.json", "sub_lang.txt")
NAMES = {"blur": "블러(포그)", "subs": "자막", "cut": "컷 편집"}


def _rd(d, f):
    try:
        return open(os.path.join(d, f), "rb").read()
    except OSError:
        return None


def _edits(d):
    try:
        return json.load(open(os.path.join(d, "edits.json"), encoding="utf-8"))
    except Exception:
        return {}


def _cut_of(ed):
    c = ed.get("cut") or {}
    return c if (c.get("cuts") or c.get("ins")) else None


def _blur_of(ed):
    return {k: ed[k] for k in ("segs", "added", "marks") if k in ed}


def _h(*parts):
    m = hashlib.md5()
    for p in parts:
        m.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, ensure_ascii=False).encode())
    return m.hexdigest()


def parts_here(d):
    """이 작업에 있는 부분 → {이름: 같은지 비교용 값}"""
    ed = _edits(d)
    out = {}
    if os.path.exists(os.path.join(d, "blur_plan.json")):
        b = _blur_of(ed)
        out["blur"] = _h(_rd(d, "blur_plan.json") or b"", _rd(d, "segments.json") or b"", _rd(d, "polys.json") or b"",
                         {k: b.get(k) or ({} if k == "segs" else []) for k in ("segs", "added")})
    s = _rd(d, "subs.json")
    if s:
        try:
            sj = json.loads(s.decode("utf-8"))
            ls = [[l.get("start"), l.get("end"), l.get("src"), l.get("ko"), l.get("del")] for l in sj.get("lines", [])]
            mk = [[m.get("t"), m.get("memo")] for m in sj.get("markers") or []]
            out["subs"] = _h(ls, mk) if mk else _h(ls)       # 마커가 있으면 마커 바뀐 것도 '다른 작업'으로 봄
        except Exception:
            out["subs"] = _h(s)
    c = _cut_of(ed)
    if c:
        out["cut"] = _h(c)
    return out


def save(d):
    """작업 폴더 → .fog 내용(bytes), 들어간 부분 목록"""
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    src = r["src"]
    ph = parts_here(d)
    meta = {"v": 1, "name": os.path.basename(src), "size": os.path.getsize(src) if os.path.exists(src) else r.get("src_size"),
            "src": src, "n": r.get("n"), "fps": r.get("fps"), "parts": ph, "by": socket.gethostname(), "at": time.time()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("meta.json", json.dumps(meta, ensure_ascii=False))
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if os.path.isfile(p) and f.lower().endswith((".json", ".txt")) and f not in SKIP:
                z.write(p, "job/" + f)
    return buf.getvalue(), list(ph)


def file_name(d, parts):
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    stem = os.path.splitext(os.path.basename(r["src"]))[0]
    tag = "+".join(x for x, k in (("포그", "blur"), ("자막", "subs")) if k in parts) or "작업"
    return f"{stem}_{tag}{EXT}"


def read(data):
    """.fog 내용 → (정보, {파일이름: 내용})"""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        meta = json.loads(z.read("meta.json").decode("utf-8"))
        files = {n[4:]: z.read(n) for n in z.namelist() if n.startswith("job/") and len(n) > 4}
    return meta, files


def peek(path):
    """공유 폴더 목록에 보여 줄 정보 (안의 파일은 안 풀고 정보만)"""
    try:
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read("meta.json").decode("utf-8"))
    except Exception:
        return None


def find_job(jobs_dir, name, size):
    """같은 원본(이름+크기)으로 만든 이 PC의 작업 (가장 최근 것)"""
    best = None
    for jid in os.listdir(jobs_dir):
        d = os.path.join(jobs_dir, jid)
        rp = os.path.join(d, "review.json")
        try:
            r = json.load(open(rp, encoding="utf-8"))
        except Exception:
            continue
        src = r.get("src", "")
        if os.path.basename(src) == name and os.path.exists(src) and os.path.getsize(src) == size:
            if best is None or os.path.getmtime(rp) > best[1]:
                best = (d, os.path.getmtime(rp))
    return best[0] if best else None


def find_src(jobs_dir, meta):
    """원본 영상을 이 PC에서 찾기: 보낸 사람과 같은 경로 → 이 PC의 다른 작업이 쓴 같은 원본"""
    name, size = meta.get("name"), meta.get("size")
    p = meta.get("src") or ""
    if p and os.path.isfile(p) and (size is None or os.path.getsize(p) == size):
        return p
    d = find_job(jobs_dir, name, size) if size else None
    if d:
        return json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))["src"]
    return None


def _write(d, f, b):
    with open(os.path.join(d, f), "wb") as fp:
        fp.write(b)


def apply(jobs_dir, meta, files, src, choose=None):
    """작업 파일을 이 PC에 반영. choose: {부분: "theirs"/"mine"} (같은 부분이 다를 때 고른 것)
    → ("conflict", [부분]) 또는 ("ok", 작업번호, {"new": bool, "took": [부분], "kept": [부분]})"""
    choose = choose or {}
    theirs = meta.get("parts") or {}
    size = os.path.getsize(src)
    d = find_job(jobs_dir, os.path.basename(src), size)
    if d is None:                                         # 이 PC에 없는 작업 → 새로
        jid = uuid.uuid4().hex[:8]
        d = os.path.join(jobs_dir, jid)
        os.makedirs(d)
        for f, b in files.items():
            if "/" not in f and "\\" not in f:
                _write(d, f, b)
        _fix_review(d, src, size)
        return "ok", jid, {"new": True, "took": list(theirs), "kept": []}
    mine = parts_here(d)
    conflict = [k for k in theirs if k in mine and mine[k] != theirs[k] and choose.get(k) not in ("theirs", "mine")]
    if conflict:
        return "conflict", conflict, None
    took, kept = [], []
    ed = _edits(d)
    ted = {}
    if "edits.json" in files:
        try:
            ted = json.loads(files["edits.json"].decode("utf-8"))
        except Exception:
            ted = {}
    for k in theirs:
        if k in mine and (mine[k] == theirs[k] or choose.get(k) == "mine"):
            if mine[k] != theirs[k]:
                kept.append(k)
            continue
        took.append(k)
        if k == "blur":
            for f, b in files.items():
                if "/" in f or "\\" in f or f in SUBS_FILES or f == "edits.json":
                    continue
                _write(d, f, b)
            for x in ("segs", "added", "marks"):
                ed.pop(x, None)
            ed.update(_blur_of(ted))
        elif k == "subs":
            for f in SUBS_FILES:
                if f in files:
                    _write(d, f, files[f])
        elif k == "cut":
            ed["cut"] = ted.get("cut")
    json.dump(ed, open(os.path.join(d, "edits.json"), "w", encoding="utf-8"), ensure_ascii=False)
    _fix_review(d, src, size)
    return "ok", os.path.basename(d), {"new": False, "took": took, "kept": kept}


def _fix_review(d, src, size):
    """review.json 의 원본 경로를 이 PC의 원본으로"""
    p = os.path.join(d, "review.json")
    r = json.load(open(p, encoding="utf-8"))
    r["src"] = src
    r["src_size"] = size
    json.dump(r, open(p, "w", encoding="utf-8"), ensure_ascii=False)
