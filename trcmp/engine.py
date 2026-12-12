"""번역 비교기 — 번역 엔진: 포그 자막 스튜디오의 클로드 번역과 똑같은 방식(지침서 + 대본 전체 + 형식 안내 → 16줄씩 번역)을
클로드와 이 PC 모델 모두에 똑같이 적용. (subs.py 의 해당 부분을 그대로 옮겨 옴 — 고칠 땐 두 곳 같이)"""
import os, re, json, time, urllib.request, urllib.error

ROOT = os.path.dirname(os.path.abspath(__file__))
BATCH = 16
CTX = 8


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
        if re.search(r"[가-힣A-Za-z0-9]", p):
            parts.append(p)
    return fix_spelling(" || ".join(parts))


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


GUIDE_CUSTOM = os.path.join(ROOT, "settings", "guide.md")     # 화면에서 고쳐 저장한 지침서
GUIDE_DEFAULT = os.path.join(ROOT, "guide_default.md")        # 포그 자막 스튜디오 지침서(claude_guide.md) — 업데이트 때 같이 받아 옴


def load_guide(default=False):
    for p in ((GUIDE_DEFAULT,) if default else (GUIDE_CUSTOM, GUIDE_DEFAULT)):
        try:
            t = open(p, encoding="utf-8").read()
            if t.strip():
                return t
        except Exception:
            pass
    return ""


class Refused(Exception):
    pass


def parse(out, n):
    got, fl = {}, {}
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)．:：]\s*(.*)", line)
        if not m or not 1 <= int(m.group(1)) <= n:
            continue
        i, t = int(m.group(1)) - 1, m.group(2)
        if "⟦미성년⟧" in t:
            fl[i], got[i] = "minor", ""
            continue
        if "⟦?⟧" in t or "확인 필요" in t:
            fl[i] = "unsure"
            t = re.sub(r"⟦\?⟧|\(?확인 필요[^)]*\)?", "", t)
        t = re.sub(r"\[alt:[^\]]*\]?", "", t)
        t = re.sub(r"[぀-ヿ㐀-鿿]+", "", t)
        got[i] = clean_ko(t)
    return got, fl


class Engine:
    """한 모델로 대본 전체 번역. call(system, user, max_tokens) 만 모델마다 다름"""
    name = ""

    def __init__(self, guide, ban):
        self.base = guide + CLAUDE_FORMAT + "\n# 절대 금지어 (설정 목록 — 원문에 있어도 절대 쓰지 않음)\n" + ", ".join(ban) + "\n"
        self.script = ""
        self.calls, self.secs, self.usd = 0, 0.0, 0.0

    def set_script(self, lines, title=""):
        head = (f"\n\n# 영상 파일 이름: {title}\n(품번·배우 이름이 들어 있을 수 있다. 받아쓰기가 이름을 잘못 들었으면 이걸로 바로잡는다)" if title else "")
        t = "\n".join(f"{i + 1}. " + (f"{l['who']}: " if l.get("who") else "") + re.sub(r"\s+", " ", l["src"])
                      + (f" [alt: {l['alt']}]" if l.get("alt") else "") for i, l in enumerate(lines))
        self.script = head + "\n\n# 영상 전체 대사 (자동 받아쓰기 · 먼저 끝까지 읽고 흐름을 파악할 것 · 번역은 아래 'Translate'로 주는 줄만)\n" + t

    @staticmethod
    def user(batch, ctx):
        u = ""
        if ctx:
            u += "Earlier lines (context only, do not translate):\n" + "\n".join(f"- {a} → {b}" for a, b in ctx) + "\n\n"
        return u + "Translate:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch))

    def call(self, system, user, max_tokens):
        raise NotImplementedError

    def _ask(self, batch, ctx):
        t0 = time.time()
        try:
            return self.call(self.base + self.script, self.user(batch, ctx), 150 * len(batch) + 200)
        finally:
            self.calls += 1
            self.secs += time.time() - t0

    def run(self, lines, title="", progress=None):
        """lines: [{src, alt?, who?}] → [{ko, flag}]"""
        self.set_script(lines, title)
        inp = [clean_ja(l["src"]) + (f" [alt: {l['alt']}]" if l.get("alt") else "") for l in lines]
        out, done = [], []
        for k in range(0, len(lines), BATCH):
            batch = inp[k:k + BATCH]
            try:
                got, fl = parse(self._ask(batch, done[-CTX:]), len(batch))
            except Refused:
                got, fl = {}, {}
            for i, t in enumerate(batch):
                if i not in got:                                   # 빠진 줄만 한 줄씩 다시
                    try:
                        g1, f1 = parse(self._ask([t], (done + [(lines[k + j]["src"], out[k + j]["ko"]) for j in range(i)])[-CTX:]), 1)
                        got[i] = g1.get(0, "")
                        if 0 in f1:
                            fl[i] = f1[0]
                    except Refused:
                        got[i], fl[i] = "", "refused"
                out.append({"ko": got[i], "flag": fl.get(i, "")})
            done += [(lines[k + i]["src"], out[k + i]["ko"]) for i in range(len(batch))]
            if progress:
                progress(min(k + BATCH, len(lines)), len(lines))
        return out

    def close(self):
        pass


class ClaudeEngine(Engine):
    def __init__(self, guide, ban, key, eng):
        super().__init__(guide, ban)
        self.key = key
        self.model, self.pin, self.pout, n = CLAUDE[eng]
        self.name = "클로드 " + n
        self.use = {"in": 0, "out": 0, "cw": 0, "cr": 0}
        if not key:
            raise RuntimeError("클로드 키가 없어요 — 위 설정에 넣어 주세요")

    def call(self, system, user, max_tokens):
        body = json.dumps({"model": self.model, "max_tokens": max_tokens,
                           "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                           "messages": [{"role": "user", "content": user}]}).encode("utf-8")
        last = None
        for k in range(4):
            req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
                "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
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
                    raise RuntimeError("클로드 키가 맞지 않아요")
                last = RuntimeError(f"클로드 응답 오류 {e.code}: {msg[:150]}")
                if e.code not in (429, 500, 502, 503, 529):
                    raise last
                time.sleep(5 * (k + 1))
                continue
            except Exception as e:
                last = RuntimeError(f"클로드 연결 실패: {e}")
                time.sleep(5 * (k + 1))
                continue
            u = d.get("usage") or {}
            for a, b in (("in", "input_tokens"), ("out", "output_tokens"), ("cw", "cache_creation_input_tokens"), ("cr", "cache_read_input_tokens")):
                self.use[a] += int(u.get(b) or 0)
            us = self.use
            self.usd = (us["in"] * self.pin + us["cw"] * self.pin * 1.25 + us["cr"] * self.pin * 0.1 + us["out"] * self.pout) / 1e6
            if d.get("stop_reason") == "refusal":
                raise Refused()
            return "".join(b.get("text", "") for b in d.get("content") or [] if b.get("type") == "text")
        raise last


class LocalEngine(Engine):
    def __init__(self, guide, ban, name, exe, gguf, gpu_all, job=None):
        super().__init__(guide, ban)
        import llm
        self.name = name
        self.tr = llm.Translator(job, exe=exe, gguf=gguf, ctx=32768, gpu_all=gpu_all)

    def call(self, system, user, max_tokens):
        return self.tr.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens)

    def close(self):
        self.tr.close()
