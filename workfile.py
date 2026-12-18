"""작업 파일(.fog): 팀끼리 작업을 주고받는 파일. 프리미어 프로젝트처럼 영상은 안 들어가고 '어디에 블러, 어디에 자막'만 들어감 (몇 MB).
- 저장: 작업 폴더의 기록(블러 계획·검수에서 고친 것·자막·컷 편집)을 zip 하나로
- 열기: 같은 원본(이름+크기)으로 만든 작업이 이 PC에 있으면 거기에 빠진 부분만 채움 (블러 / 자막 / 컷 편집 따로).
        같은 부분이 양쪽에 다르게 있으면 어느 쪽을 쓸지 물어봄. 없으면 새 작업으로
- 원본 영상은 각자 PC에 있는 것을 씀 (처음 열 때 위치를 한 번만 알려 주면 됨)"""
import os, io, re, json, time, uuid, socket, zipfile, hashlib

EXT = ".fog"
SKIP = {"out_paths.json", "cut_outs.json", "ana.json", "wave.json", "parts.txt"}   # 이 PC에만 해당하거나 다시 만들 수 있는 것
SUBS_FILES = ("subs.json", "sub_lang.txt")
MERGE_FILES = ("work.json", "notes.json")             # 부분 고르기 없이 늘 합치는 것 (작업 이름·누가 했나 / 의견)
NAMES = {"blur": "블러(포그)", "subs": "자막", "cut": "컷 편집", "notes": "의견"}
ROLES = ["컷편집", "포그", "번역", "검수", "국장"]       # 파일 이름에 들어가는 순서
ROLE_TAG = {"컷편집": "컷편집 완료", "국장": "국장확인"}


# ---------- 작업 정보 (work.json): 작업 번호 · 작업 이름 · 누가 무엇을 했나 ----------
def work(d):
    """작업 번호(wid)가 없으면 새로 만들어 둠. 같은 원본에서 나온 파트들을 서로 다른 작업으로 구분하는 열쇠"""
    p = os.path.join(d, "work.json")
    try:
        w = json.load(open(p, encoding="utf-8"))
    except Exception:
        w = {}
    if not w.get("wid"):
        w["wid"] = uuid.uuid4().hex
        try:
            r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
            w.setdefault("title", os.path.splitext(os.path.basename(r.get("src", "")))[0])
        except Exception:
            pass
        w.setdefault("credits", {})
        put_work(d, w)
    w.setdefault("credits", {})
    return w


def put_work(d, w):
    p = os.path.join(d, "work.json")
    json.dump(w, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(p + ".tmp", p)


def clean_name(s):
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", str(s or "")).strip(" .")
    return re.sub(r"\s{2,}", " ", s)[:120]


def name_for(w):
    """방송본부 이름 규칙: 품번_배우_파트N_포그(이름)_번역(이름)_검수(이름) · 컷 편집만 했으면 …_컷편집 완료(이름)"""
    cr = w.get("credits") or {}
    who = [(r, (cr.get(r) or {}).get("name", "")) for r in ROLES if (cr.get(r) or {}).get("name")]
    rest = [x for x in who if x[0] != "컷편집"]
    tags = [f"{ROLE_TAG.get(r, r)}({clean_name(n)})" for r, n in (rest or who)]
    return "_".join([clean_name(w.get("title")) or "작업"] + tags) + EXT


def merge_work(mine, theirs):
    """작업 이름·누가 했나 합치기 (역할마다 나중에 적힌 쪽)"""
    out = dict(mine)
    if theirs.get("title") and (theirs.get("title_at", 0) >= mine.get("title_at", 0) or not mine.get("title")):
        out["title"], out["title_at"] = theirs["title"], theirs.get("title_at", 0)
    cr = dict(mine.get("credits") or {})
    for r, v in (theirs.get("credits") or {}).items():
        if r not in cr or (v or {}).get("at", 0) > (cr[r] or {}).get("at", 0):
            cr[r] = v
    out["credits"] = cr
    lk = dict(mine.get("lock") or {})                     # 작업 잠금: 부분마다 나중에 바꾼 쪽
    for k, v in (theirs.get("lock") or {}).items():
        if k not in lk or (v or {}).get("at", 0) > (lk[k] or {}).get("at", 0):
            lk[k] = v
    if lk:
        out["lock"] = lk
    return out


# ---------- 의견 (notes.json): 국장·검수자·작업자가 시간 위치에 남기는 메모 ----------
def notes(d):
    try:
        return json.load(open(os.path.join(d, "notes.json"), encoding="utf-8")).get("notes") or []
    except Exception:
        return []


def put_notes(d, ns):
    p = os.path.join(d, "notes.json")
    json.dump({"notes": ns}, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(p + ".tmp", p)


def merge_notes(mine, theirs):
    """같은 의견(id)은 나중에 고친 쪽, 지운 것도 지운 표시로 같이 퍼짐 — 묻지 않고 합침"""
    by = {n["id"]: n for n in mine if n.get("id")}
    for n in theirs:
        i = n.get("id")
        if i and (i not in by or n.get("at", 0) > by[i].get("at", 0)):
            by[i] = n
    return sorted(by.values(), key=lambda n: (n.get("t") if n.get("t") is not None else n.get("o", 0)))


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
            out["subs"] = _h(ls)                             # 의견(마커)은 따로 합쳐서 자막 비교에는 안 넣음
        except Exception:
            out["subs"] = _h(s)
    c = _cut_of(ed)
    if c:
        out["cut"] = _h(c)
    if [n for n in notes(d) if not n.get("del")]:
        out["notes"] = "merge"
    return out


def save(d):
    """작업 폴더 → .fog 내용(bytes), 들어간 부분 목록"""
    r = json.load(open(os.path.join(d, "review.json"), encoding="utf-8"))
    src = r["src"]
    w = work(d)
    ph = parts_here(d)
    meta = {"v": 2, "wid": w["wid"], "title": w.get("title", ""), "name": os.path.basename(src), "size": os.path.getsize(src) if os.path.exists(src) else r.get("src_size"),
            "src": src, "n": r.get("n"), "fps": r.get("fps"), "parts": ph, "by": socket.gethostname(), "at": time.time()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("meta.json", json.dumps(meta, ensure_ascii=False))
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if os.path.isfile(p) and f.lower().endswith((".json", ".txt")) and f not in SKIP:
                z.write(p, "job/" + f)
    return buf.getvalue(), list(ph)


def file_name(d, parts=None):
    return name_for(work(d))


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


def _title_of(d, src):
    try:
        t = json.load(open(os.path.join(d, "work.json"), encoding="utf-8")).get("title")
        if t:
            return t
    except Exception:
        pass
    return os.path.splitext(os.path.basename(src))[0]


def find_job(jobs_dir, name, size, wid=None, title=None):
    """이 PC에 있는 같은 작업.
    1) 같은 작업 번호 (그 작업 파일에서 이어 온 작업)
    2) 없으면 같은 원본(이름+크기) + 같은 작업 이름 — 포그팀·자막팀이 같은 원본으로 각자 시작한 것도 합쳐지고,
       한 원본에서 나눈 파트들(작업 이름이 다름)은 섞이지 않음. title=None 이면 이름은 안 봄 (옛 작업 파일)"""
    if wid:
        for jid in os.listdir(jobs_dir):
            d = os.path.join(jobs_dir, jid)
            try:
                if json.load(open(os.path.join(d, "work.json"), encoding="utf-8")).get("wid") == wid:
                    return d
            except Exception:
                continue
    best = None
    for jid in os.listdir(jobs_dir):
        d = os.path.join(jobs_dir, jid)
        rp = os.path.join(d, "review.json")
        try:
            r = json.load(open(rp, encoding="utf-8"))
        except Exception:
            continue
        src = r.get("src", "")
        if title is not None and _title_of(d, src) != title:
            continue
        if os.path.basename(src) == name and os.path.exists(src) and os.path.getsize(src) == size:
            if best is None or os.path.getmtime(rp) > best[1]:
                best = (d, os.path.getmtime(rp))
    return best[0] if best else None


def src_in_dir(folder, meta):
    """폴더 안에서 작업 파일의 원본 영상 찾기: 같은 이름 → 이름이 달라도 크기가 같은 영상"""
    name, size = meta.get("name"), meta.get("size")
    try:
        if not folder or not os.path.isdir(folder):
            return None
        if name:
            p = os.path.join(folder, name)
            if os.path.isfile(p) and (size is None or os.path.getsize(p) == size):
                return p
        if size:
            for f in os.listdir(folder):
                p = os.path.join(folder, f)
                if os.path.splitext(f)[1].lower() in (".mxf", ".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".ts") \
                        and os.path.isfile(p) and os.path.getsize(p) == size:
                    return p
    except OSError:
        pass
    return None


def find_src(jobs_dir, meta, near=None):
    """원본 영상을 이 PC에서 찾기: 보낸 사람과 같은 경로 → 작업 파일이 있는 폴더(NAS 등) → 이 PC의 다른 작업이 쓴 같은 원본"""
    name, size = meta.get("name"), meta.get("size")
    p = meta.get("src") or ""
    if p and os.path.isfile(p) and (size is None or os.path.getsize(p) == size):
        return p
    for folder in near or []:
        p = src_in_dir(folder, meta)
        if p:
            return p
    d = find_job(jobs_dir, name, size) if size else None     # 같은 원본을 쓰는 아무 작업 (파트가 달라도 원본은 같음)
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
    d = find_job(jobs_dir, os.path.basename(src), size, meta.get("wid"), meta.get("title") if meta.get("v", 1) >= 2 else None)
    if d is None:                                         # 이 PC에 없는 작업 → 새로
        jid = uuid.uuid4().hex[:8]
        d = os.path.join(jobs_dir, jid)
        os.makedirs(d)
        for f, b in files.items():
            if "/" not in f and "\\" not in f:
                _write(d, f, b)
        if meta.get("wid") and not os.path.exists(os.path.join(d, "work.json")):
            put_work(d, {"wid": meta["wid"], "title": meta.get("title", ""), "credits": {}})
        _fix_review(d, src, size)
        return "ok", jid, {"new": True, "took": list(theirs), "kept": []}
    mine = parts_here(d)
    conflict = [k for k in theirs if k != "notes" and k in mine and mine[k] != theirs[k] and choose.get(k) not in ("theirs", "mine")]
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
        if k == "notes":
            continue
        if k in mine and (mine[k] == theirs[k] or choose.get(k) == "mine"):
            if mine[k] != theirs[k]:
                kept.append(k)
            continue
        took.append(k)
        if k == "blur":
            for f, b in files.items():
                if "/" in f or "\\" in f or f in SUBS_FILES or f in MERGE_FILES or f == "edits.json":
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
    try:                                                  # 작업 이름·누가 했나 / 의견은 늘 합침 (묻지 않음)
        if "work.json" in files:
            put_work(d, merge_work(work(d), json.loads(files["work.json"].decode("utf-8"))))
        if "notes.json" in files:
            old = notes(d)
            new = merge_notes(old, json.loads(files["notes.json"].decode("utf-8")).get("notes") or [])
            if new != old:
                put_notes(d, new)
                took.append("notes")
    except Exception:
        pass
    _fix_review(d, src, size)
    return "ok", os.path.basename(d), {"new": False, "took": took, "kept": kept}


def _fix_review(d, src, size):
    """review.json 의 원본 경로를 이 PC의 원본으로"""
    p = os.path.join(d, "review.json")
    r = json.load(open(p, encoding="utf-8"))
    r["src"] = src
    r["src_size"] = size
    json.dump(r, open(p, "w", encoding="utf-8"), ensure_ascii=False)
