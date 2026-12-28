"""컷 편집: 검수 화면에서 정한 '빼는 구간'과 '끼워 넣는 영상'을 완성된 결과 영상에 반영.
블러·자막은 원래 시간대로 먼저 다 입힌 뒤 마지막에 자르고 이어 붙임 → 입힌 자막도 같이 잘리고 같이 밀림 (따로 맞출 게 없음).
고친 내용(edits.json)의 "cut": {"cuts": [[시작프레임, 끝프레임], ...], "ins": [{"at": 프레임, "path": 파일, "name": 이름}, ...]}
  · 프레임 번호는 원본 기준 (검수 화면과 같음). 끝프레임까지 포함해서 뺌
  · at 프레임 '앞'에 끼워 넣음 (at = 전체 장수면 맨 뒤)
  · 끼워 넣는 영상 안에서 뺄 곳: ins 항목의 "cuts": [[시작초, 끝초], ...] (그 영상 기준 초, 끝초는 안 포함)
  · ins 항목의 "mode": "over" = 덮어쓰기 (그 자리부터 끼워 넣는 영상 길이만큼 본편을 가림). 없으면 끼워 넣기 (본편이 뒤로 밀림)"""
import os, re, json, math, subprocess
from fractions import Fraction

import media


ACUT_N = 10         # 디졸브 없는 컷 자리에서 소리를 겹쳐 섞는 장 수 (10장 ≈ 0.33초, 앞뒤 반씩)

def _ff():
    return media._ff()


def _info(path):
    """영상 길이(초)·소리 트랙들·크기 (ffmpeg -i 글자에서)"""
    err = subprocess.run([_ff(), "-hide_banner", "-i", path], capture_output=True).stderr.decode("utf-8", "ignore")
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    aud, vid = [], False
    for line in err.splitlines():
        s = line.strip()
        if s.startswith("Stream #") and "Video:" in s and "attached pic" not in s:
            vid = True
        if s.startswith("Stream #") and "Audio:" in s:
            a = s.split("Audio:", 1)[1].strip()
            codec = a.split()[0].strip(",")
            sr = re.search(r"(\d+)\s*Hz", a)
            parts = [x.strip() for x in a.split(",")]
            lay = parts[2] if len(parts) > 2 else "stereo"
            ch = re.match(r"(\d+)\s*channels?", lay)
            br = re.search(r"(\d+)\s*kb/s", a)
            aud.append({"codec": codec, "sr": int(sr.group(1)) if sr else 48000,
                        "layout": (f"{ch.group(1)}c" if ch else lay.split("(")[0].strip() or "stereo"),
                        "br": int(br.group(1)) * 1000 if br else None})
    return {"dur": dur, "audio": aud, "video": vid}


def norm(cut, n):
    """빼는 구간 정리 (겹치면 합치고, 범위 밖은 자름) → [(a, b)] 원본 프레임, b 포함"""
    rs = []
    for a, b in (cut or {}).get("cuts", []):
        a, b = max(0, int(min(a, b))), min(n - 1, int(max(a, b)))
        if b >= a:
            rs.append([a, b])
    rs.sort()
    out = []
    for a, b in rs:
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def ins_list(cut, n):
    """끼워 넣을 영상 (있는 파일만, 위치 순서대로. 같은 위치면 넣은 순서대로)"""
    out = []
    for k, it in enumerate((cut or {}).get("ins", [])):
        p = it.get("path") or ""
        if p and os.path.isfile(p):
            out.append({"at": max(0, min(n, int(it.get("at", 0)))), "path": p, "name": it.get("name") or os.path.basename(p), "k": k,
                        "cuts": [(float(a), float(b)) for a, b in (it.get("cuts") or []) if float(b) > float(a)],
                        "over": it.get("mode") == "over", "speed": speed_of(it)})
    out.sort(key=lambda x: (x["at"], x["k"]))
    return out


def speed_of(it):
    """끼워 넣은 영상 재생 속도 (1 = 그대로 · 0.25 ~ 4)"""
    try:
        return max(0.25, min(4.0, float(it.get("speed") or 1)))
    except (TypeError, ValueError):
        return 1.0


def _atempo(sp):
    """소리 빠르기 (음 높이는 그대로) — atempo 한 번은 0.5~2배라 넘으면 여러 번"""
    fs, r = [], sp
    while r > 2.0:
        fs.append("atempo=2.0"); r /= 2.0
    while r < 0.5:
        fs.append("atempo=0.5"); r /= 0.5
    fs.append(f"atempo={r:.6f}")
    return ",".join(fs)


def _apad(pre, post, fr):
    """소리 앞뒤에 무음 채우기 (장 수) — 붙는 자리에서 겹쳐 섞을 여분이 원본에 없을 때"""
    out = ""
    if pre > 0:
        out += f",adelay=delays={int(round(pre / float(fr) * 1000))}:all=1"
    if post > 0:
        out += f",apad=pad_dur={post / float(fr):.6f}"
    return out


def split_keys(cut, D=1):
    """편집 추가(나눈 자리) 중 디졸브가 걸린 곳만 → 결과 장 번호 (디졸브가 없으면 나눠도 결과가 같으므로 저장할 때 나누지 않음)"""
    dis = (cut or {}).get("dis") or {}
    cs = []
    for k in dis:
        if str(k).startswith("c:"):
            try:
                cs.append(int(str(k)[2:]))
            except ValueError:
                pass
    out = set()
    for f in (cut or {}).get("splits", []) or []:
        try:
            f = int(f)
        except (TypeError, ValueError):
            continue
        if any(abs(f - c) <= D for c in cs):
            out.add(-(-f // D))
    return out


def fades(cut):
    """화면 페이드 (검정·흰색) → [(시작초, 끝초, 'in'/'out', 'black'/'white')] 결과 영상 시각 기준"""
    out = []
    for f in (cut or {}).get("fades", []) or []:
        try:
            a, b = float(f["s0"]), float(f["s1"])
        except Exception:
            continue
        if b > a >= 0:
            out.append((a, b, "in" if f.get("t") == "in" else "out", "white" if f.get("c") == "white" else "black"))
    return out


def ins_fade(cut, k):
    """끼워 넣은 영상 k의 앞·뒤 페이드 → (색, 앞 초, 뒤 초) 또는 None"""
    try:
        f = ((cut or {}).get("ins") or [])[k].get("fade") or {}
    except Exception:
        return None
    i, o = max(0.0, float(f.get("i") or 0)), max(0.0, float(f.get("o") or 0))
    if not (f.get("c") in ("black", "white") and (i > 0 or o > 0)):
        return None
    return f["c"], i, o


def joint_key(prev, nxt, D=1):
    """붙는 자리 이름 (검수 화면 jointKey와 같은 규칙): 끼워 넣은 영상 앞 'i{k}:in' · 그 안 조각 사이 'i{k}:s{j}' · 뒤 'i{k}:out' · 본편끼리(뺀 자리) 'c:{원본 프레임}'"""
    if nxt[0] == "i":
        return f"i{nxt[5]}:in" if nxt[6] == 0 else f"i{nxt[5]}:s{nxt[6]}"
    if prev[0] == "i":
        return f"i{prev[5]}:out"
    return ("c", nxt[1] * D)


def dissolves(cut, seq, fr, D=1):
    """붙는 자리마다 디졸브(겹치는) 길이(초) — seq[i]와 seq[i+1] 사이 → 목록 (없으면 0)"""
    dis = (cut or {}).get("dis") or {}
    cs = {}
    for k, v in dis.items():
        if str(k).startswith("c:"):
            try:
                cs[int(str(k)[2:])] = float(v)
            except ValueError:
                pass
    lens = [float((s_[2] - s_[1]) / fr) if s_[0] == "m" else float(s_[3]) for s_ in seq]
    out = []
    for i in range(len(seq) - 1):
        key = joint_key(seq[i], seq[i + 1], D)
        if isinstance(key, tuple):                    # 본편끼리: 원본 프레임이 1~2장 어긋나도 같은 자리로
            f0 = key[1]
            d = next((v for f, v in cs.items() if abs(f - f0) <= D), 0.0)
        else:
            d = float(dis.get(key) or 0)
        d = max(0.0, min(d, lens[i] - 1.0 / float(fr), lens[i + 1] - 1.0 / float(fr)))
        out.append(round(d * float(fr)) / float(fr) if d > 0 else 0.0)
    return out


def vol_keys(cut):
    """소리 볼륨 선 → [(결과 시각 초, 배수)] (100% = 1.0)"""
    out = []
    for k in (cut or {}).get("vol", []) or []:
        try:
            out.append((max(0.0, float(k["s"])), max(0.0, min(4.0, float(k["v"]) / 100.0))))
        except Exception:
            pass
    return sorted(out)


def vol_expr(ks):
    """볼륨 선을 ffmpeg volume 식으로 (점 사이는 직선으로 서서히)"""
    e = f"{ks[-1][1]:.4f}"
    for i in range(len(ks) - 1, 0, -1):
        (s0, v0), (s1, v1) = ks[i - 1], ks[i]
        seg = f"{v0:.4f}+({v1 - v0:.4f})*(t-{s0:.4f})/{max(1e-6, s1 - s0):.4f}" if s1 > s0 else f"{v1:.4f}"
        e = f"if(lte(t,{s1:.4f}),{seg},{e})"
    return f"if(lte(t,{ks[0][0]:.4f}),{ks[0][1]:.4f},{e})"


def has_cut(cut, n):
    return bool(norm(cut, n) or ins_list(cut, n) or fades(cut) or vol_keys(cut) or split_keys(cut))   # (디졸브는 붙는 자리가 있어야 하니 빼기·끼워 넣기가 있을 때만)


def plan(cut, n, D, ofr):
    """결과 영상(D장에 한 장 남긴 것) 기준 순서표 → [("m", 시작장, 끝장(안 포함)) 또는 ("i", 파일, 장수, 길이초)]"""
    No = (n + D - 1) // D                              # 결과 영상 장 수
    cuts = [(-(-a // D), b // D) for a, b in norm(cut, n)]     # 원본 a~b 포함 → 결과에서 빠지는 장 (a 이상 b 이하인 장)
    cuts = [(a, b) for a, b in cuts if b >= a]
    ins = ins_list(cut, n)
    fr = Fraction(ofr)
    for it in ins:
        d_ = _info(it["path"])["dur"]
        it["nf"] = max(1, int(math.floor(d_ * fr + 1e-6)))
        keep_s, s0 = [], 0                              # 끼워 넣는 영상 안에서 남길 구간 → [(시작장, 장수)] (결과 초당 장수 기준)
        for a, b in sorted(it["cuts"]):
            sa, sb = max(0, int(round(a * fr))), min(it["nf"], int(round(b * fr)))
            if sa > s0:
                keep_s.append((s0, sa - s0))
            s0 = max(s0, sb)
        if s0 < it["nf"]:
            keep_s.append((s0, it["nf"] - s0))
        it["parts"] = keep_s
    for it in ins:                                      # 덮어쓰기: 그 자리부터 영상 길이만큼 본편을 뺌
        if it["over"] and it["parts"]:
            o0 = -(-it["at"] // D)
            tot = sum(max(1, int(nf_ / it["speed"] + 0.5)) for _, nf_ in it["parts"])
            if o0 < No:
                cuts.append((o0, min(No - 1, o0 + tot - 1)))
    cuts.sort()
    mg = []
    for a, b in cuts:
        if mg and a <= mg[-1][1] + 1:
            mg[-1] = (mg[-1][0], max(mg[-1][1], b))
        else:
            mg.append((a, b))
    cuts = mg
    for it in ins:
        o = -(-it["at"] // D)
        for a, b in cuts:                               # 빼는 구간 안이면 그 구간이 끝난 자리로 (남기는 다음 구간 바로 앞 = 뺀 자리)
            if a <= o <= b:
                o = b + 1
        it["o"] = min(No, o)
    keep, s = [], 0                                     # 남기는 구간
    for a, b in cuts:
        if a > s:
            keep.append((s, a))
        s = max(s, b + 1)
    if s < No:
        keep.append((s, No))
    seq = []
    pts = sorted({it["o"] for it in ins} | split_keys(cut, D))
    for a, b in keep:                                   # 남기는 구간을 끼워 넣을 자리마다 나눔
        cuts_in = [p for p in pts if a < p < b]
        edges = [a] + cuts_in + [b]
        for x, y in zip(edges, edges[1:]):
            seq.append(("m", x, y))
    # 끼워 넣기: 그 자리(결과 장 번호) 바로 앞에
    out = []
    used = set()
    for seg in seq:
        for it in ins:
            if it["o"] == seg[1] and id(it) not in used:
                out += _ins_seq(it, fr); used.add(id(it))
        out.append(seg)
    for it in ins:                                      # 남은 것 (맨 뒤, 또는 빼는 구간 뒤 끝)
        if id(it) not in used:
            out += _ins_seq(it, fr); used.add(id(it))
    return out


def _ins_seq(it, fr):
    """끼워 넣는 영상 조각들 → ("i", 파일, 원본 장수, 결과 길이초, 시작장, 번호, 조각번호, 조각수, 속도)"""
    sp = it["speed"]
    return [("i", it["path"], nf_, Fraction(max(1, int(nf_ / sp + 0.5))) / fr, sf_, it["k"], j_, len(it["parts"]), sp)
            for j_, (sf_, nf_) in enumerate(it["parts"])]


def time_map(cut, n, fps, D, ofr):
    """원본 시각(초) → 편집 결과 시각(초) 바꾸는 함수. 빠진 구간이면 None (자막 파일 시간 맞추기용)"""
    seq = plan(cut, n, D, ofr)
    fr = Fraction(ofr)
    marks, t = [], 0.0                                  # 디졸브는 붙는 자리 가운데에 걸려서(앞뒤로 반씩) 시간이 당겨지지 않음 (방송본부 12/16)                                  # (원본 시작초, 원본 끝초, 결과 시작초)
    for si, s in enumerate(seq):
        if s[0] == "m":
            a, b = s[1], s[2]
            marks.append((float(a * D / Fraction(fps)), float(b * D / Fraction(fps)), t))
            t += float((b - a) / fr)
        else:
            t += float(s[3])

    def f(x):
        for a, b, o in marks:
            if a - 1e-6 <= x < b:
                return o + (x - a)
        return None

    def span(x0, x1):
        """자막 한 줄 (시작, 끝) → 편집 결과의 (시작, 끝). 다 빠지면 None, 걸치면 남는 부분만"""
        for a, b, o in marks:
            lo, hi = max(x0, a), min(x1, b)
            if hi > lo + 0.05:
                return o + (lo - a), o + (hi - a)
        return None
    def inv(y):
        """편집 결과 시각 → 원본 시각 (끼워 넣은 영상·빠진 곳이면 None) — 편집 반영 자막 파일을 다시 불러올 때"""
        for a, b, o in marks:
            if o - 1e-6 <= y < o + (b - a):
                return a + (y - o)
        return None
    f.span = span
    f.inv = inv
    f.marks = marks
    f.total = t
    return f


def apply(src_out, cut, n, D, ofr, enc, fmt, W, H, info, job, run_prog, hw=False):
    """완성된 결과 영상(src_out, 원래 시간대)에 컷 편집을 반영해서 같은 이름으로 바꿔 놓음. 화질은 원래 저장 설정 그대로"""
    seq = plan(cut, n, D, ofr)
    if not seq:
        raise RuntimeError("다 빼면 남는 영상이 없어요")
    fr = Fraction(ofr)
    main = _info(src_out)
    auds = main["audio"]
    inputs = ["-i", src_out] if not hw else ["-hwaccel", "cuda", "-i", src_out]
    idx = {}
    for s in seq:
        if s[0] == "i" and s[1] not in idx:
            idx[s[1]] = len(idx) + 1
            inputs += ["-i", s[1]]
    ins_a = {p: _info(p)["audio"] for p in idx}
    fc, cat = [], ""
    No = (n + D - 1) // D
    dv = dissolves(cut, seq, fr, D)
    # 붙는 자리마다 앞뒤로 늘릴 장 수 (방송본부 12/16: 디졸브는 컷 지점 가운데 — 앞 장면은 컷 뒤로 반, 뒤 장면은 컷 앞으로 반 더 보여 줌)
    # 소리는 디졸브가 없어도 붙는 자리마다 아주 짧게 겹쳐 섞음(튀는 소리 없애기): 디졸브 길이 또는 2장
    vpre, vpost = [0] * len(seq), [0] * len(seq)
    apre, apost = [0] * len(seq), [0] * len(seq)
    xa = []
    for k in range(1, len(seq)):
        dn = int(round(dv[k - 1] * float(fr)))
        h1 = dn // 2
        vpost[k - 1], vpre[k] = h1, dn - h1
        an = dn if dn > 0 else ACUT_N   # 디졸브 없는 컷도 소리는 짧게 겹침 (예전 2장=0.07초는 소리가 툭 튀었음 — 방송본부 12/22, 프리미어 기본처럼)
        a1 = an // 2
        apost[k - 1], apre[k] = a1, an - a1
        xa.append(an)
    for k, s in enumerate(seq):
        if s[0] == "m":
            a, b = s[1], s[2]
            ra, rb = min(vpre[k], a), min(vpost[k], No - b)        # 원본에 있는 앞뒤 여분 (없으면 끝 장면을 잠깐 멈춰 채움)
            pad = "" if (ra == vpre[k] and rb == vpost[k]) else f",tpad=start={vpre[k] - ra}:stop={vpost[k] - rb}:start_mode=clone:stop_mode=clone"
            fc.append(f"[0:v]trim=start_frame={a - ra}:end_frame={b + rb},setpts=PTS-STARTPTS{pad},format={fmt},setsar=1,settb=AVTB[v{k}]")
            sa, sb = min(apre[k], a), min(apost[k], No - b)
            for j in range(len(auds)):
                fc.append(f"[0:a:{j}]atrim=start={float((a - sa) / fr):.6f}:end={float((b + sb) / fr):.6f},asetpts=PTS-STARTPTS"
                          + _apad(apre[k] - sa, apost[k] - sb, fr) + f"[a{k}_{j}]")
        else:
            i, nf, du = idx[s[1]], s[2], float(s[3])        # nf = 원본에서 쓰는 장 수 · du = 결과에서의 길이(초, 속도 반영)
            sf = s[4] if len(s) > 4 else 0                  # 끼워 넣는 영상 안에서 시작 장 (그 안에서 뺀 곳이 있으면 남긴 조각마다)
            sp = s[8] if len(s) > 8 else 1.0               # 재생 속도
            nfo = max(1, int(nf / sp + 0.5))                    # 결과 장 수
            ss = float(sf / fr)
            dus = float(nf / fr)                            # 원본에서 쓰는 길이(초)
            fd = ins_fade(cut, s[5]) if len(s) > 5 else None   # 끼워 넣은 영상: 처음 조각은 서서히 나타나기, 마지막 조각은 서서히 사라지기
            fx = ""
            off = len(s) > 5 and bool((((cut or {}).get("ins") or [])[s[5]] or {}).get("off"))   # 꺼 둔 영상: 같은 길이의 검정 화면·무음
            vpad = f",tpad=start={vpre[k]}:stop={vpost[k]}:start_mode=clone:stop_mode=clone" if (vpre[k] or vpost[k]) else ""
            if off:
                fc.append(f"color=c=black:s={W}x{H}:r={ofr}:d={du + 1:.6f},setsar=1,trim=end_frame={nfo},setpts=PTS-STARTPTS{vpad},format={fmt},settb=AVTB[v{k}]")
                for j, A in enumerate(auds):
                    fc.append(f"anullsrc=r={A['sr']}:cl={A['layout']},atrim=end={du:.6f},asetpts=PTS-STARTPTS{_apad(apre[k], apost[k], fr)}[a{k}_{j}]")
                cat += f"[v{k}]" + "".join(f"[a{k}_{j}]" for j in range(len(auds)))
                continue
            if fd:
                col, fi, fo = fd
                if s[6] == 0 and fi > 0:
                    fx += f",fade=t=in:st=0:d={min(fi, du):.4f}:color={col}"
                if s[6] == s[7] - 1 and fo > 0:
                    fx += f",fade=t=out:st={max(0.0, du - fo):.4f}:d={min(fo, du):.4f}:color={col}"
            fc.append(f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                      f"fps={ofr},trim=start_frame={sf}:end_frame={sf + nf},setpts=PTS-STARTPTS"
                      + ("" if sp == 1 else f",setpts=PTS/{sp:.6f},fps={ofr},trim=end_frame={nfo},setpts=PTS-STARTPTS")
                      + f"{fx}{vpad},format={fmt},settb=AVTB[v{k}]")
            for j, A in enumerate(auds):
                if ins_a[s[1]]:                         # 끼워 넣는 영상의 소리 (없으면 무음)
                    fc.append(f"[{i}:a:0]aresample={A['sr']},aformat=channel_layouts={A['layout']},apad,"
                              f"atrim=start={ss:.6f}:end={ss + dus:.6f},asetpts=PTS-STARTPTS"
                              + ("" if sp == 1 else f",{_atempo(sp)},apad,atrim=end={du:.6f},asetpts=PTS-STARTPTS") + _apad(apre[k], apost[k], fr) + f"[a{k}_{j}]")
                else:
                    fc.append(f"anullsrc=r={A['sr']}:cl={A['layout']},atrim=end={du:.6f}{_apad(apre[k], apost[k], fr)}[a{k}_{j}]")
        cat += f"[v{k}]" + "".join(f"[a{k}_{j}]" for j in range(len(auds)))
    fds = fades(cut)
    vks = vol_keys(cut)
    AO = "aq" if vks else "ao"                          # 볼륨 선이 있으면 이어 붙인 소리에 한 번 더 (아래)
    vout = "vc" if fds else "v"
    lens = [float((s_[2] - s_[1]) / fr) if s_[0] == "m" else float(s_[3]) for s_ in seq]
    if len(seq) == 1:
        fc.append(f"[v0]null[{vout}]")
        for j in range(len(auds)):
            fc.append(f"[a0_{j}]anull[{AO}{j}]")
    else:
        # 화면: 디졸브 자리는 겹쳐 섞고(앞뒤로 늘린 만큼이라 전체 길이는 그대로), 아니면 그냥 이어 붙임
        cv, L = "[v0]", lens[0] + float(vpost[0] / fr)
        for k in range(1, len(seq)):
            nv = f"[{vout}]" if k == len(seq) - 1 else f"[xv{k}]"
            d = (vpost[k - 1] + vpre[k]) / float(fr)
            if d > 0:
                fc.append(f"{cv}[v{k}]xfade=transition=fade:duration={d:.6f}:offset={L - d:.6f}{nv}")
            else:
                fc.append(f"{cv}[v{k}]concat=n=2:v=1:a=0{nv}")
            L += lens[k] + float((vpre[k] + vpost[k]) / fr) - d
            cv = nv
        # 소리: 붙는 자리마다 겹쳐 섞음 (디졸브 자리 = 디졸브 길이, 아니면 ACUT_N장). 곡선은 프리미어 '일정 전력'과 같은 qsin
        # (예전 tri=직선은 겹치는 가운데에서 소리가 꺼졌다 커지는 느낌)
        for j in range(len(auds)):
            ca = f"[a0_{j}]"
            for k in range(1, len(seq)):
                na = f"[{AO}{j}]" if k == len(seq) - 1 else f"[xa{k}_{j}]"
                fc.append(f"{ca}[a{k}_{j}]acrossfade=d={xa[k - 1] / float(fr):.6f}:c1=qsin:c2=qsin{na}")
                ca = na
    if vks:                                             # 소리 볼륨 선: 점 사이는 서서히 커지거나 작아짐
        ex = vol_expr(vks)
        for j in range(len(auds)):
            fc.append(f"[aq{j}]volume='{ex}':eval=frame[ao{j}]")
    if fds:                                             # 화면 페이드: 그 구간에서만 서서히 검정·흰색으로 (구간 밖은 그대로)
        fc.append("[vc]" + ",".join(f"fade=t={t}:st={a:.4f}:d={b - a:.4f}:color={c}:enable='between(t,{a:.4f},{b:.4f})'" for a, b, t, c in fds)
                  + f",format={fmt}[v]")
    amap, acod = [], []
    for j, A in enumerate(auds):
        amap += ["-map", f"[ao{j}]"]
        c = A["codec"]
        if c.startswith("pcm_"):
            acod += [f"-c:a:{j}", c]
        elif c in ("aac", "ac3", "mp2", "eac3", "flac", "alac", "opus", "mp3"):
            acod += [f"-c:a:{j}", {"mp3": "libmp3lame", "opus": "libopus"}.get(c, c)] + ([f"-b:a:{j}", str(A["br"])] if A["br"] else [])
        else:
            acod += [f"-c:a:{j}", "aac", f"-b:a:{j}", str(A["br"] or 256000)]
    stem, ext = os.path.splitext(src_out)
    tmp = stem + ".editing" + ext
    total = sum(float((s[2] - s[1]) / fr) if s[0] == "m" else float(s[3]) for s in seq)
    enc, vf = media.split_vf(enc)                       # 인터레이스 원본: setfield를 그래프 끝에 (-vf와 -filter_complex는 같이 못 씀)
    vlab = "[v]"
    if vf:
        fc.append(f"[v]{vf}[vfo]"); vlab = "[vfo]"
    fcs = ";".join(fc)
    fcp = stem + ".cut.txt"
    if len(fcs) > 7000:                                 # 순서표가 아주 길면 명령 줄이 넘쳐서 파일로
        open(fcp, "w", encoding="utf-8").write(fcs)
        fopt = ["-/filter_complex", fcp]            # (ffmpeg 7 이상 방식: 파일에서 읽기)
    else:
        fopt = ["-filter_complex", fcs]
    cmd = [_ff(), "-y", "-loglevel", "error", *inputs, *fopt, "-map", vlab, *amap,
           *enc, *acod, *(["-r", ofr] if ext.lower() == ".mxf" else []), *media.mux_args(info, tmp), tmp]
    r = run_prog(cmd, total, job, "빼는 구간·끼워 넣는 영상 반영 중")
    try:
        os.remove(fcp)
    except OSError:
        pass
    if r.returncode != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("컷 편집 반영 실패: " + r.stderr.decode("utf-8", "ignore")[-400:])
    os.replace(tmp, src_out)
    return total


def layer_list(cut, n, fps):
    """위 트랙에 겹치는 조각 (방송본부 12/22·12/23 11번: 다른 장면의 OAP 글자·소리를 원하는 자리에 겹쳐 넣기).
    → [(붙일 시각 초, 가져올 시작 초, 가져올 끝 초, 자르기 [x,y,w,h] 또는 None, 소리 'none'/'mix'/'only')]  (모두 본편 원래 시간대)"""
    out = []
    for it in (cut or {}).get("layers", []) or []:
        if not it or it.get("off"):
            continue
        try:
            at, s0, s1 = int(it["at"]), int(it["s0"]), int(it["s1"])
        except Exception:
            continue
        s0, s1 = max(0, min(s0, s1)), min(n - 1, max(s0, s1))
        if s1 <= s0 or not (0 <= at < n):
            continue
        cr = it.get("crop")
        if cr:
            try:
                cr = [int(round(float(v))) for v in cr[:4]]
                cr = cr if cr[2] >= 8 and cr[3] >= 8 else None
            except Exception:
                cr = None
        out.append((at / fps, s0 / fps, (s1 + 1) / fps, cr, it.get("audio") if it.get("audio") in ("mix", "only") else "none"))
    return out


def _acodecs(auds):
    acod = []
    for j, A in enumerate(auds):
        c = A["codec"]
        if c.startswith("pcm_"):
            acod += [f"-c:a:{j}", c]
        elif c in ("aac", "ac3", "mp2", "eac3", "flac", "alac", "opus", "mp3"):
            acod += [f"-c:a:{j}", {"mp3": "libmp3lame", "opus": "libopus"}.get(c, c)] + ([f"-b:a:{j}", str(A["br"])] if A["br"] else [])
        else:
            acod += [f"-c:a:{j}", "aac", f"-b:a:{j}", str(A["br"] or 256000)]
    return acod


def apply_layers(src_out, cut, n, fps, ofr, enc, fmt, W, H, info, job, run_prog):
    """완성된 결과 영상(원래 시간대)에 위 트랙 조각을 겹쳐 같은 이름으로 바꿔 놓음 (컷 편집보다 먼저 — 그래야 뺀 구간도 같이 빠짐)"""
    ls = layer_list(cut, n, fps)
    if not ls:
        return 0
    main = _info(src_out)
    auds = main["audio"]
    fc = []
    K = len(ls)
    fc.append(f"[1:v]split={K}" + "".join(f"[ls{k}]" for k in range(K)) if K > 1 else "[1:v]null[ls0]")
    base = "[0:v]"
    for k, (at, a, b, cr, au) in enumerate(ls):
        crop = f",crop={cr[2]}:{cr[3]}:{cr[0]}:{cr[1]}" if cr else ""
        x, y = (cr[0], cr[1]) if cr else (0, 0)
        fc.append(f"[ls{k}]trim=start={a:.6f}:end={b:.6f},setpts=PTS-STARTPTS+{at:.6f}/TB{crop},format={fmt}[lc{k}]")
        nb = f"[vb{k}]"
        fc.append(f"{base}[lc{k}]overlay=x={x}:y={y}:eof_action=pass:repeatlast=0:format=auto{nb}")
        base = nb
    vout = base
    amap = []
    for j in range(len(auds)):
        mixes = [(k, it) for k, it in enumerate(ls) if it[4] in ("mix", "only")]
        if not mixes:
            amap += ["-map", f"0:a:{j}"]
            continue
        only = [(it[0], it[0] + (it[2] - it[1])) for _, it in mixes if it[4] == "only"]
        ex = "+".join(f"between(t,{s:.4f},{e:.4f})" for s, e in only)
        fc.append(f"[0:a:{j}]" + (f"volume=0:enable='{ex}'" if only else "anull") + f"[ab{j}]")
        if len(mixes) > 1:
            fc.append(f"[1:a:{j}]asplit={len(mixes)}" + "".join(f"[as{j}_{m}]" for m in range(len(mixes))))
        srcs = [f"[as{j}_{m}]" for m in range(len(mixes))] if len(mixes) > 1 else [f"[1:a:{j}]"]
        labs = []
        for m, (k, (at, a, b, cr, au)) in enumerate(mixes):
            ms = int(round(at * 1000))
            fc.append(f"{srcs[m]}atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS,adelay={ms}:all=1[al{j}_{m}]")
            labs.append(f"[al{j}_{m}]")
        fc.append(f"[ab{j}]" + "".join(labs) + f"amix=inputs={1 + len(labs)}:normalize=0:duration=first:dropout_transition=0[ao{j}]")
        amap += ["-map", f"[ao{j}]"]
    stem, ext = os.path.splitext(src_out)
    tmp = stem + ".layering" + ext
    enc, vf = media.split_vf(enc)
    if vf:
        fc.append(f"{vout}{vf}[vfo]"); vout = "[vfo]"
    cmd = [_ff(), "-y", "-loglevel", "error", "-i", src_out, "-i", src_out, "-filter_complex", ";".join(fc), "-map", vout, *amap,
           *enc, *_acodecs(auds), *(["-r", ofr] if ext.lower() == ".mxf" else []), *media.mux_args(info, tmp), tmp]
    r = run_prog(cmd, main["dur"], job, "위 트랙(겹친 조각) 반영 중")
    if r.returncode != 0:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("위 트랙 반영 실패: " + r.stderr.decode("utf-8", "ignore")[-400:])
    os.replace(tmp, src_out)
    return K
