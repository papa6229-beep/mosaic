"""번역에 일본어 '소리'가 그대로 한글로 남았는지 찾기 (예: 気持ちいい → '기모치이이', やばい → '야바이')
일본어 읽는 소리와 한국어 낱말을 둘 다 거친 소리 기호로 바꿔서, 한국어 낱말이 일본어 소리 안에 그대로 들어 있으면 '소리 그대로'로 봄"""
import re

try:                                    # 한자 읽는 법 (없으면 가나만으로 비교)
    import pykakasi
    _K = pykakasi.kakasi()
except Exception:
    _K = None

# 일본어 소리 → 거친 소리 기호 (자음 무리 + 모음)
_CONS = [("sh", "S"), ("ch", "S"), ("ts", "S"), ("j", "S"), ("z", "S"), ("s", "S"),
         ("ky", "K"), ("gy", "K"), ("k", "K"), ("g", "K"),
         ("d", "T"), ("t", "T"), ("ny", "N"), ("n", "N"), ("hy", "H"), ("f", "H"), ("h", "H"), ("by", "H"), ("py", "H"),
         ("b", "H"), ("p", "H"), ("my", "M"), ("m", "M"), ("ry", "R"), ("r", "R"), ("y", ""), ("w", "")]


def _ja_code(src):
    if _K is not None:
        rom = "".join(x.get("hepburn", "") for x in _K.convert(src))
    else:                                # 가나만: 히라가나·가타카나를 그대로 소리로 (한자는 버림)
        rom = "".join(x.get("hepburn", "") for x in []) or ""
    rom = re.sub(r"[^a-z]", "", rom.lower())
    out, i = "", 0
    while i < len(rom):
        for a, b in _CONS:
            if rom.startswith(a, i):
                out += b; i += len(a); break
        else:
            c = rom[i]
            if c in "aiueo":
                out += c
            i += 1
    out = re.sub(r"([aiueo])\1+", r"\1", out)          # 길게 끄는 소리는 하나로
    return re.sub(r"([A-Z])\1+", r"\1", out)           # っ(겹친 자음)도 하나로


_CHO = "KKNTTRMHHSSSSSKTHH"   # ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ (아래에서 직접 다룸)
_CHO_MAP = {0: "K", 1: "K", 2: "N", 3: "T", 4: "T", 5: "R", 6: "M", 7: "H", 8: "H", 9: "S", 10: "S", 11: "",
            12: "S", 13: "S", 14: "S", 15: "K", 16: "T", 17: "H", 18: "H"}
_JUNG = ["a", "e", "a", "e", "o", "e", "o", "e", "o", "a", "e", "e", "o", "u", "o", "e", "i", "u", "u", "i", "i"]
#        ㅏ   ㅐ   ㅑ   ㅒ   ㅓ   ㅔ   ㅕ   ㅖ   ㅗ   ㅘ   ㅙ   ㅚ   ㅛ   ㅜ   ㅝ   ㅞ   ㅟ   ㅠ   ㅡ   ㅢ   ㅣ
_JONG_N = {4, 21}                       # ㄴ, ㅇ 받침 → 'ん' 처럼 N


def _ko_code(w):
    out = ""
    for ch in w:
        o = ord(ch) - 0xAC00
        if not (0 <= o < 11172):
            continue
        cho, jung, jong = o // 588, (o % 588) // 28, o % 28
        out += _CHO_MAP[cho] + _JUNG[jung] + ("N" if jong in _JONG_N else "")
    return re.sub(r"([aiueo])\1+", r"\1", out)


# 자주 나오는 '소리 그대로' 낱말 (두 글자라 위 비교로는 놓치기 쉬운 것)
_KNOWN = re.compile(r"다메|이쿠|이꾸|이끄|야바이|스고이|키모치|기모치|못토|하야쿠|쿠다사이|오쿠니|소코|촛토|카와이|하즈카시|오이시|다이죠부|이타이|키타|요시|마테|야메테|야메떼|다메에|이쿠우")
_KO_OK = set("""그만 다시 너무 진짜 정말 좋아 아파 여기 거기 저기 빨리 천천히 조금 많이 이제 아직 계속 그래 그렇게 이렇게 어떻게 하지마 안돼 싫어 몰라 미안 고마워""".split())


def hits(src, ko):
    """소리 그대로 옮긴 것 같은 한국어 낱말 목록 (없으면 빈 목록)"""
    if not src or not ko:
        return []
    found = [m.group(0) for m in _KNOWN.finditer(ko)]
    jc = _ja_code(src)
    kata = [_ja_code(x) for x in re.findall(r"[\u30a1-\u30faー]{3,}", src)]   # 가타카나 외래어(マッサージ→마사지)는 소리 그대로가 맞음
    if jc:
        for w in re.findall(r"[가-힣]+", ko):
            if w in _KO_OK or len(w) < 3:
                continue
            kc = _ko_code(w)
            if len(kc) >= 4 and kc in jc and not any(kc in k for k in kata):
                found.append(w)
    return list(dict.fromkeys(found))
