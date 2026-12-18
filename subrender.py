"""자막을 영상에 입히기: 자막 스타일(글꼴·크기·위치·색·테두리·상자)과 자막 한 장면을 그림으로 만들어 YUV 프레임에 섞기.
검수 화면 미리보기(subs.html)와 같은 비율 기준(영상 높이 대비)을 씀"""
import os, json, glob, hashlib
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
STYLE_PATH = os.path.join(ROOT, "settings", "sub_style.json")

BOX_COLOR = "#ffff00"   # 글 상자 기본 글자 색 (화면 subs.html BX_DEF 와 같음)

DEFAULT_STYLE = {
    "font": "KOMACON.ttf",             # fonts 폴더 또는 윈도우 글꼴 파일 이름 (방송본부 기준 12/18: 만화진흥원체)
    "size": 0.0481,                    # 글자 크기 = 영상 높이 × size (1080 영상에서 52)
    "bottom": 0.102,                   # 자막 아래 끝이 영상 아래에서 영상 높이 × bottom 만큼 위
    "color": "#ffffff",
    "outline": "#000000",
    "outline_w": 0.05,                 # 테두리 두께(바깥쪽) = 글자 크기 × outline_w
    "box": False,                      # 모든 자막 뒤에 상자
    "box_color": "#000000",
    "box_alpha": 0.6,
    "nar_box_alpha": 0.85,             # 나레이션 줄(상자 표시한 줄)의 상자 진하기
    "line_gap": 1.18,                  # 줄 간격 (글자 크기 배수)
    # ---- 꾸미기 (기본은 다 꺼짐 → 예전과 똑같이 나옴)
    "fill": "solid",                   # 글자 채우기: solid(한 색) / grad(위→아래 두 색)
    "color2": "#ffd24a",               # 그라데이션 아래쪽 색
    "shadow": True,                    # 그림자
    "shadow_color": "#000000",
    "shadow_alpha": 0.3,
    "shadow_dist": 0.05,               # 그림자 거리 = 글자 크기 × (오른쪽 아래로)
    "shadow_blur": 0.01,               # 그림자 번짐 = 글자 크기 ×
    "box_pad": 0.45,                   # 상자 안쪽 여백 = 글자 크기 ×
    "box_round": 0.0,                  # 상자 모서리 둥글기 = 글자 크기 ×
    "std": "1218",                     # 기준 모양 판 — 이 값이 다르면(예전 PC) 한 번만 기준 모양으로 바꿈
}

# 윈도우에 흔히 있는 한글 글꼴 (있는 것만 목록에 보임)
WIN_FONTS = [("맑은 고딕", "malgun.ttf"), ("맑은 고딕 굵게", "malgunbd.ttf"), ("나눔고딕", "NanumGothic.ttf"),
             ("나눔고딕 굵게", "NanumGothicBold.ttf"), ("나눔스퀘어", "NanumSquareR.ttf"), ("나눔스퀘어 굵게", "NanumSquareB.ttf"),
             ("나눔바른고딕", "NanumBarunGothic.ttf"), ("굴림", "gulim.ttc"), ("돋움", "dotum.ttc"), ("바탕", "batang.ttc")]


def load_style():
    st = dict(DEFAULT_STYLE)
    try:
        saved = json.load(open(STYLE_PATH, encoding="utf-8"))
    except Exception:
        saved = None
    if saved is not None and saved.get("std") != DEFAULT_STYLE["std"]:
        # 방송본부 기준 모양(12/18)으로 한 번만 바꿈 — 그 뒤에 고친 모양은 그대로 남음
        try:
            json.dump(st, open(STYLE_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except Exception:
            pass
        return st
    if saved:
        st.update(saved)
    return st


def save_style(st):
    os.makedirs(os.path.dirname(STYLE_PATH), exist_ok=True)
    cur = load_style()
    cur.update({k: v for k, v in st.items() if k in DEFAULT_STYLE})
    json.dump(cur, open(STYLE_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return cur


def font_dirs():
    ds = [os.path.join(ROOT, "fonts")]
    w = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    ds.append(w)
    la = os.environ.get("LOCALAPPDATA")
    if la:
        ds.append(os.path.join(la, "Microsoft", "Windows", "Fonts"))
    return ds


def _reg_fonts():
    """윈도 글꼴 목록(레지스트리)에 적힌 글꼴 중 글꼴 폴더 밖에 있는 것 {파일 이름: 경로} (설치 프로그램이 다른 곳에 깔아 둔 글꼴)"""
    out = {}
    try:
        import winreg
    except ImportError:
        return out
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            k = winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts")
        except OSError:
            continue
        i = 0
        while True:
            try:
                _, v, _ = winreg.EnumValue(k, i)
            except OSError:
                break
            i += 1
            if isinstance(v, str) and os.path.isabs(v) and v.lower().endswith((".ttf", ".otf", ".ttc")) and os.path.exists(v):
                out.setdefault(os.path.basename(v), v)
    return out


def font_path(name):
    for d in font_dirs():
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    p = _reg_fonts().get(name)
    if p:
        return p
    return os.path.join(ROOT, "fonts", "NotoSansKR-Medium.otf")   # 그 PC에 없는 글꼴이면 생성기에 들어 있는 본고딕으로


FONT_CACHE = os.path.join(ROOT, "settings", "font_list.json")
KO_NAMES = dict((f, l) for l, f in WIN_FONTS)


def _font_info(p):
    """글꼴 파일 → (이름, 한글이 되는지). 못 읽으면 None"""
    from PIL import ImageFont
    try:
        f = ImageFont.truetype(p, 40)
        fam, sty = f.getname()
        from PIL import Image, ImageDraw

        def look(ch):                                # 그 글자를 그린 모양 (없는 글자는 빈 네모 같은 '없음' 모양으로 그려짐)
            im = Image.new("L", (60, 60), 0)
            ImageDraw.Draw(im).text((5, 5), ch, font=f, fill=255)
            return im.tobytes()
        ko = look("한") != look("\U0010FFFD") and any(look("한"))
        name = fam + ("" if not sty or sty.lower() in ("regular", "normal", "book", "roman") else " " + sty)
        return name, bool(ko)
    except Exception:
        return None


def _ko_name(p):
    """글꼴 파일 안에 적힌 한글 이름 (예: KOMACON.ttf → 만화진흥원체). 없으면 None
    (글꼴 목록은 영어 이름으로만 읽어서 '만화진흥원체'처럼 한글 이름으로 찾으면 안 나왔음)"""
    import struct
    try:
        with open(p, "rb") as f:
            b = f.read(12)
            base = 0
            if b[:4] == b"ttcf":                     # 글꼴 묶음(.ttc)은 첫 글꼴
                f.seek(12); base = struct.unpack(">I", f.read(4))[0]
                f.seek(base); b = f.read(12)
            n = struct.unpack(">H", b[4:6])[0]
            dirs = f.read(16 * n)
            for i in range(n):
                tag, _, off, ln = struct.unpack(">4sIII", dirs[16 * i:16 * i + 16])
                if tag == b"name":
                    f.seek(off); nb = f.read(ln); break
            else:
                return None
        cnt, so = struct.unpack(">HH", nb[2:6])
        got = {}
        for i in range(cnt):
            pid, eid, lid, nid, ln, off = struct.unpack(">6H", nb[6 + 12 * i:18 + 12 * i])
            if nid not in (1, 16):
                continue
            raw = nb[so + off:so + off + ln]
            if pid == 3 and lid == 0x0412:
                s = raw.decode("utf-16-be", "ignore")
            elif pid == 1 and lid == 23:             # 맥용 한국어 이름
                s = raw.decode("cp949", "ignore")
            else:
                continue
            s = s.strip().strip("\x00")
            if s and any("\uac00" <= ch <= "\ud7a3" for ch in s):
                got.setdefault((nid, pid), s)
        s = got.get((16, 3)) or got.get((1, 3)) or got.get((16, 1)) or got.get((1, 1))
        if s:
            for w in (" Regular", " Normal"):
                if s.endswith(w):
                    s = s[:-len(w)]
        return s or None
    except Exception:
        return None


def font_list():
    """고를 수 있는 글꼴: 생성기에 들어 있는 글꼴 + 이 PC에 설치된 글꼴 전부 (한글이 되는 것 먼저).
    글꼴이 수백 개라 처음 한 번만 읽고 기억해 둠 (글꼴 폴더가 바뀌면 다시 읽음)"""
    files = []
    for d in font_dirs():
        for ext in ("*.ttf", "*.otf", "*.ttc", "*.TTF", "*.OTF", "*.TTC"):
            files += glob.glob(os.path.join(d, ext))
    files += list(_reg_fonts().values())
    seen, uniq = set(), []
    for p in files:
        b = os.path.basename(p)
        if b.lower() not in seen:
            seen.add(b.lower()); uniq.append(p)
    key = "v2:" + hashlib.md5("|".join(sorted(f"{os.path.basename(p)}:{os.path.getsize(p)}" for p in uniq)).encode()).hexdigest()
    try:
        c = json.load(open(FONT_CACHE, encoding="utf-8"))
        if c.get("key") == key:
            return c["list"]
    except Exception:
        pass
    out = []
    for p in uniq:
        inf = _font_info(p)
        if not inf:
            continue
        nm, ko = inf
        b = os.path.basename(p)
        mine = os.path.dirname(p) == os.path.join(ROOT, "fonts")
        label = KO_NAMES.get(b) or ("본고딕(Noto Sans KR) " + b.split("-")[-1].split(".")[0] if b.startswith("NotoSansKR") else nm)
        kn = None if (KO_NAMES.get(b) or b.startswith("NotoSansKR")) else _ko_name(p)
        if kn:                                       # 한글 이름이 있으면 한글 이름 (영어 이름)으로 → 어느 쪽으로 찾아도 나옴
            sty = nm.split(" ")[-1] if " " in nm and nm.split(" ")[-1] in ("Bold", "Light", "Medium", "Thin", "Black", "Heavy", "SemiBold", "ExtraBold", "ExtraLight", "Italic") else ""
            label = (kn if not sty or kn.endswith(sty) else kn + " " + sty) + f" ({nm})"
        out.append({"file": b, "label": label + ("" if ko else "  (한글 안 됨)"), "ko": ko, "mine": mine})
    out.sort(key=lambda x: (not x["mine"], not x["ko"], x["label"].lower()))
    try:
        os.makedirs(os.path.dirname(FONT_CACHE), exist_ok=True)
        json.dump({"key": key, "list": out}, open(FONT_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    except Exception:
        pass
    return out


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _wrap(t, n=20):
    """한 줄이 n자를 넘으면 가운데 가까운 띄어쓰기에서 두 줄로 (자막 화면 미리보기와 같은 규칙)"""
    if len(t) <= n or " " not in t:
        return [t]
    sp = [i for i, ch in enumerate(t) if ch == " "]
    i = min(sp, key=lambda x: abs(x - len(t) / 2))
    return [t[:i], t[i + 1:]]


class Overlay:
    """자막 목록(cues: [{start,end,ko,nar}], 초 단위)을 프레임 번호로 찾아 YUV 프레임에 입힘. 같은 자막 그림은 한 번만 만듦"""

    def __init__(self, cues, W, H, fps, style=None):
        cues = [c for c in cues if (c.get("ko") or "").strip()]
        self.cues = sorted([c for c in cues if not c.get("pos")], key=lambda c: c["start"])
        self.boxes = [c for c in cues if c.get("pos")]          # 글 상자: 같은 시간에 여러 개, 자막과 함께 입힘
        self.W, self.H, self.fps = W, H, fps
        self.st = style or load_style()
        self.cache = {}
        self.font = None

    def _font(self):
        if self.font is None:
            from PIL import ImageFont
            self.font = ImageFont.truetype(font_path(self.st["font"]), max(8, int(round(self.H * self.st["size"]))))
        return self.font

    def _font_of(self, st):
        """줄마다 다른 글꼴·크기 (한 번 연 글꼴은 다시 안 염)"""
        from PIL import ImageFont
        key = (st["font"], max(8, int(round(self.H * st["size"]))))
        fc = self.__dict__.setdefault("_fonts", {})
        if key not in fc:
            fc[key] = ImageFont.truetype(font_path(key[0]), key[1])
        return fc[key]

    def at(self, i):
        import bisect
        t = (i + 0.5) / self.fps
        if not hasattr(self, "_starts"):
            self._starts = [c["start"] for c in self.cues]
        k = bisect.bisect_right(self._starts, t) - 1
        for j in range(k, max(-1, k - 4), -1):        # 겹친 자막이 있어도 가장 늦게 시작한 것
            if self.cues[j]["start"] <= t < self.cues[j]["end"]:
                return j
        return -1

    def render(self, k):
        """k번째 자막 → (BGR 실수, 투명도, X0, Y0) — 크로마 칸에 맞게 짝수 위치 (k가 ("b", j)면 j번째 글 상자)"""
        if k in self.cache:
            return self.cache[k]
        c, W, H = (self.boxes[k[1]] if isinstance(k, tuple) else self.cues[k]), self.W, self.H
        own = c.get("style") or {}                   # 이 줄만 따로 정한 모양 (없으면 전체 모양)
        st = {**self.st, **own}
        f = self._font() if not ("font" in own or "size" in own) else self._font_of(st)
        img, X0, Y0 = make_image(c["ko"], bool(c.get("nar")), st, W, H, f, c.get("pos"))
        a = np.asarray(img, np.float32)
        X0, Y0 = max(0, X0 - X0 % 2), max(0, Y0 - Y0 % 2)
        a = a[:max(0, min(a.shape[0], H - Y0)), :max(0, min(a.shape[1], W - X0))]
        h2, w2 = a.shape[0] - a.shape[0] % 2, a.shape[1] - a.shape[1] % 2
        a = a[:h2, :w2]
        bgr = np.ascontiguousarray(a[..., [2, 1, 0]])
        alpha = np.ascontiguousarray(a[..., 3] / 255.0)
        if len(self.cache) > 40:                     # 너무 쌓이지 않게
            self.cache.clear()
        self.cache[k] = (bgr, alpha, X0, Y0)
        return self.cache[k]

    def apply(self, yf, i):
        """프레임 i에 자막이 있으면 입히고 True"""
        t = (i + 0.5) / self.fps
        ks = [("b", j) for j, c in enumerate(self.boxes) if c["start"] <= t < c["end"]]
        k = self.at(i)
        if k >= 0:
            ks.append(k)                              # 자막은 글 상자 위에
        done = False
        for k in ks:
            bgr, alpha, X0, Y0 = self.render(k)
            if alpha.size:
                yf.blend(X0, Y0, bgr, alpha)
                done = True
        return done


def make_image(text, nar, st, W, H, font=None, pos=None):
    """자막 한 장면 그림 (RGBA) + 영상 안 위치 (X0, Y0). 영상에 입힐 때와 자막 화면 미리보기가 똑같이 이걸 씀
    겹치는 순서 (아래→위): 상자 → 그림자 → 테두리 → 글자(한 색 또는 위→아래 그라데이션)"""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    st = {**DEFAULT_STYLE, **(st or {})}
    f = font or ImageFont.truetype(font_path(st["font"]), max(8, int(round(H * st["size"]))))
    fs = f.size
    lines = (text or "").strip().split("\n") or [""]      # 줄 바꿈은 작업자가 엔터로 나눈 곳만 (방송본부 12/16: 자동 줄 바꿈 없음, 한 줄 최대 18자)
    sw = max(1, int(round(fs * st["outline_w"]))) if st["outline_w"] > 0 else 0
    lh = int(round(fs * st["line_gap"]))
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    widths = [tmp.textlength(l, font=f) for l in lines]
    box = st["box"] or nar
    pad = int(round(fs * st["box_pad"])) if box else 0
    no_stroke = box and nar
    swe = 0 if no_stroke else sw                      # 실제로 그리는 테두리 두께
    sh_on = st["shadow"] and not (box and nar)
    sd, sb = (int(round(fs * st["shadow_dist"])), int(round(fs * st["shadow_blur"]))) if sh_on else (0, 0)
    m = (sd + 3 * sb + 2) if sh_on else 0          # 그림자가 잘리지 않게 바깥 여유
    # ---- 글자 자리는 테두리·상자·여백과 상관없이 고정 (방송본부 12/18: 테두리·상자를 바꿔도 자막은 그대로, 바깥에 생기기만)
    n = len(lines)
    if pos:                                         # 글 상자: 화면 아무 곳 (pos = 가운데 위치, 영상 너비·높이 대비 0~1)
        cx = W * float(pos[0])
        y1 = H * float(pos[1]) - (lh * (n - 1) + fs) / 2 - 0.15 * fs
    else:                                           # 아래 자막: 예전 기본 모양(테두리 5%, 상자 없음)과 같은 자리
        cx = W / 2
        y1 = H - H * st["bottom"] - lh * (n - 1) - fs - int(round(fs * 0.05)) - 2
    ys = [y1 + j * lh for j in range(n)]
    xs = [cx - widths[j] / 2 for j in range(n)]
    rb = f.getbbox("가힣")                          # 한글 글자의 위·아래 끝 (줄 내용과 상관없이 같은 높이 → 상자 위·아래 여백이 똑같게)
    ink_t, ink_b = ys[0] + rb[1], ys[-1] + rb[3]
    ink_l, ink_r = min(xs), max(xs[j] + widths[j] for j in range(n))
    bx0, by0, bx1, by1 = ink_l - swe - pad, ink_t - swe - pad, ink_r + swe + pad, ink_b + swe + pad   # 상자 (글자 + 테두리 + 같은 여백)
    e = max(swe, 0) + 4 + int(fs * 0.4)             # 테두리·글자 아래 끝이 잘리지 않게
    gx0, gy0 = int(min(bx0, ink_l - e)) - m - 1, int(min(by0, ys[0] - e)) - m - 1
    gx1, gy1 = int(max(bx1, ink_r + e)) + m + 2, int(max(by1, ys[-1] + fs + e)) + m + 2
    cw, chh = gx1 - gx0, gy1 - gy0
    # 글자 모양(채우기)·테두리 모양을 흑백 그림으로
    fillm = Image.new("L", (cw, chh), 0)
    strokem = Image.new("L", (cw, chh), 0)
    df, ds = ImageDraw.Draw(fillm), ImageDraw.Draw(strokem)
    for j, l in enumerate(lines):
        x, y = xs[j] - gx0, ys[j] - gy0               # 줄마다 가운데 (하이픈 두 줄도 — 방송본부 12/16)
        df.text((x, y), l, font=f, fill=255)
        if swe:
            ds.text((x, y), l, font=f, fill=255, stroke_width=swe, stroke_fill=255)
    img = Image.new("RGBA", (cw, chh), (0, 0, 0, 0))
    if box:
        a = st["nar_box_alpha"] if nar else st["box_alpha"]
        bl = Image.new("RGBA", (cw, chh), (0, 0, 0, 0))
        r = int(fs * st["box_round"])
        ImageDraw.Draw(bl).rounded_rectangle([round(bx0 - gx0), round(by0 - gy0), round(bx1 - gx0), round(by1 - gy0)], radius=r, fill=_rgb(st["box_color"]) + (int(round(255 * a)),))
        img = Image.alpha_composite(img, bl)
    shape = strokem if swe else fillm
    if sh_on:
        sm = Image.new("L", (cw, chh), 0)
        sm.paste(shape, (sd, sd))
        if sb:
            sm = sm.filter(ImageFilter.GaussianBlur(sb))
        sm = sm.point(lambda v: int(v * st["shadow_alpha"]))
        img = Image.alpha_composite(img, Image.merge("RGBA", (*Image.new("RGB", (cw, chh), _rgb(st["shadow_color"])).split(), sm)))
    if swe:
        img = Image.alpha_composite(img, Image.merge("RGBA", (*Image.new("RGB", (cw, chh), _rgb(st["outline"])).split(), strokem)))
    if st["fill"] == "grad":                       # 글자 위쪽 끝 → 아래쪽 끝으로 두 색이 바뀜 (줄마다)
        col = np.zeros((chh, cw, 3), np.float32)
        c1, c2 = np.array(_rgb(st["color"]), np.float32), np.array(_rgb(st["color2"]), np.float32)
        col[:] = c1
        for j in range(len(lines)):
            y0 = ys[j] - gy0
            bb = f.getbbox(lines[j] or "가")
            t0, t1 = y0 + bb[1], y0 + bb[3]
            ys = np.arange(max(0, t0), min(chh, t1 + 1))
            if len(ys):
                tt = ((ys - t0) / max(1, t1 - t0)).clip(0, 1)[:, None, None]
                col[ys] = c1 * (1 - tt) + c2 * tt
        rgb = Image.fromarray(np.clip(col + 0.5, 0, 255).astype(np.uint8), "RGB")
    else:
        rgb = Image.new("RGB", (cw, chh), _rgb(st["color"]))
    img = Image.alpha_composite(img, Image.merge("RGBA", (*rgb.split(), fillm)))
    X0, Y0 = gx0, gy0
    if X0 < 0 or Y0 < 0:                            # 화면 밖으로 나간 부분은 잘라 냄
        img = img.crop((max(0, -X0), max(0, -Y0), cw, chh))
        X0, Y0 = max(0, X0), max(0, Y0)
    return img, X0, Y0


def cues_of(subs_json):
    """subs.json → 입힐 자막 목록 (한국어가 있는 줄만)"""
    try:
        d = json.load(open(subs_json, encoding="utf-8"))
    except Exception:
        return []
    return [{"start": float(l["start"]), "end": float(l["end"]), "ko": l.get("ko", ""), "nar": bool(l.get("nar")),
             "style": {k: v for k, v in (l.get("style") or {}).items() if k in DEFAULT_STYLE}}
            for l in d.get("lines", []) if (l.get("ko") or "").strip()] + [
        {"start": float(b["start"]), "end": float(b["end"]), "ko": b.get("ko", ""), "nar": False, "pos": [float(b.get("x", .5)), float(b.get("y", .5))],
         "style": {"color": BOX_COLOR, **{k: v for k, v in (b.get("style") or {}).items() if k in DEFAULT_STYLE}}}
        for b in d.get("boxes", []) if (b.get("ko") or "").strip()]   # 글 상자 (화면 속 일본어 글자 번역 — 원하는 자리에)
