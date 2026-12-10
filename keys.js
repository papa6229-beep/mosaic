// 단축키를 작업자(이 PC)마다 바꿔 쓰기 — 블러 검수·자막 편집 화면 공통
// 바꾼 키만 settings/app.json 의 "keys"에 저장. 바꾼 키를 누르면 원래 키를 누른 것처럼 동작하고, 다른 일로 옮겨 간 원래 키는 쉬게 함
(function () {
  const PUNCT = { BracketLeft: "[", BracketRight: "]", Comma: ",", Period: ".", Equal: "=", Minus: "-", Slash: "/", Backslash: "\\",
    Semicolon: ";", Quote: "'", Backquote: "`", Space: "Space", NumpadAdd: "Num+", NumpadSubtract: "Num-" };
  const SHOW = { ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓", Delete: "Del", Escape: "Esc", " ": "Space" };
  function comboOf(ev) {             // 누른 키 → "Ctrl+Shift+K" 같은 이름 (한글 입력 상태여도 같은 이름)
    const c = ev.code || "";
    let k;
    if (/^Key[A-Z]$/.test(c)) k = c.slice(3);
    else if (/^Digit\d$/.test(c)) k = c.slice(5);
    else if (/^Numpad\d$/.test(c)) k = "Num" + c.slice(6);
    else if (PUNCT[c]) k = PUNCT[c];
    else k = ev.key === " " ? "Space" : ev.key;
    if (!k || ["Control", "Shift", "Alt", "Meta"].includes(k)) return null;
    return (ev.ctrlKey || ev.metaKey ? "Ctrl+" : "") + (ev.altKey ? "Alt+" : "") + (ev.shiftKey ? "Shift+" : "") + k;
  }
  function fakeOf(combo, real) {      // "Shift+ArrowLeft" → 원래 화면 코드가 받는 키 정보
    const ps = combo.split("+"); let k = ps.pop(); if (k === "") k = "+";
    const m = new Set(ps);
    let key = k, code = "";
    if (/^[A-Z]$/.test(k)) { key = k.toLowerCase(); code = "Key" + k; }
    else if (/^\d$/.test(k)) code = "Digit" + k;
    else if (/^Num\d$/.test(k)) { key = k.slice(3); code = "Numpad" + k.slice(3); }
    else if (k === "Space") { key = " "; code = "Space"; }
    else if (k === "Num+") { key = "+"; code = "NumpadAdd"; }
    else if (k === "Num-") { key = "-"; code = "NumpadSubtract"; }
    else { const c = Object.keys(PUNCT).find(q => PUNCT[q] === k); code = c || k; }
    return { key, code, ctrlKey: m.has("Ctrl"), metaKey: false, altKey: m.has("Alt"), shiftKey: m.has("Shift"),
             target: real.target, repeat: real.repeat, preventDefault: () => real.preventDefault(), stopPropagation: () => real.stopPropagation(), fake: true };
  }
  const nice = c => !c ? "없음" : c.split("+").map(p => SHOW[p] || p).join(" + ");
  let PAGE = "", ACTS = [], USER = {}, capture = null;
  const defOf = id => (ACTS.find(a => a.id === id) || {}).def || "";
  const curOf = id => (id in USER ? USER[id] : defOf(id));
  function typing() { const a = document.activeElement; return a && (/TEXTAREA|INPUT|SELECT/.test(a.tagName) || a.isContentEditable); }
  function wrap(handler) {
    return function (ev) {
      if (capture) return;                                   // 설정 창에서 새 키를 받는 중
      const combo = comboOf(ev);
      if (!combo || typing() && !(ev.ctrlKey || ev.metaKey || ev.altKey)) return handler(ev);   // 글자 입력 중엔 그대로
      for (const a of ACTS) if (a.id in USER && USER[a.id] === combo) return handler(fakeOf(a.def, ev));   // 바꾼 키 → 원래 키처럼
      if (ACTS.some(a => a.id in USER && a.def === combo)) return;   // 다른 키로 옮겨 간 원래 키는 쉼
      return handler(ev);
    };
  }
  function css() {
    if (document.getElementById("kmCss")) return;
    const s = document.createElement("style"); s.id = "kmCss";
    s.textContent = `#kmBack{position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:9999;display:flex;align-items:center;justify-content:center}
#kmBox{background:#22201e;color:#eee;border:1px solid #444;border-radius:10px;width:min(560px,94vw);max-height:88vh;display:flex;flex-direction:column;font-size:14px}
#kmBox h3{margin:0;padding:12px 16px;border-bottom:1px solid #3a3633;font-size:16px}
#kmList{overflow:auto;padding:6px 16px}
.kmR{display:grid;grid-template-columns:1fr 150px 54px;gap:8px;align-items:center;padding:4px 0;border-bottom:1px solid #2e2b29}
.kmR button,#kmFoot button{background:#2f2c29;color:#eee;border:1px solid #555;border-radius:6px;padding:5px 8px;cursor:pointer;font:inherit}
.kmR .kmK.on{border-color:#f59e0b;color:#f59e0b}.kmR .kmK.chg{color:#7dd3fc}
#kmFoot{display:flex;gap:8px;align-items:center;padding:10px 16px;border-top:1px solid #3a3633}
#kmMsg{flex:1;color:#aaa;font-size:13px}`;
    document.head.appendChild(s);
  }
  function open() {
    css();
    let draft = { ...USER };
    const back = document.createElement("div"); back.id = "kmBack";
    back.innerHTML = `<div id="kmBox"><h3>단축키 설정 <span style="font-weight:400;color:#aaa;font-size:13px">— 이 PC(작업자)에만 저장돼요</span></h3>
      <div id="kmList"></div>
      <div id="kmFoot"><span id="kmMsg">바꿀 키를 누른 뒤, 쓰고 싶은 키를 누르세요 (Esc = 취소)</span>
      <button id="kmReset">모두 기본값</button><button id="kmCancel">닫기</button><button id="kmSave" style="background:#f59e0b;color:#111;border-color:#f59e0b">저장</button></div></div>`;
    document.body.appendChild(back);
    const cur = id => (id in draft ? draft[id] : defOf(id));
    const say = t => { back.querySelector("#kmMsg").textContent = t; };
    function draw() {
      back.querySelector("#kmList").innerHTML = ACTS.map(a => `<div class="kmR" data-id="${a.id}"><span>${a.label}</span>
        <button class="kmK${a.id in draft && draft[a.id] !== a.def ? " chg" : ""}" title="눌러서 바꾸기 (기본: ${nice(a.def)})">${nice(cur(a.id))}</button>
        <button class="kmX" title="이 단축키 끄기">끄기</button></div>`).join("");
    }
    draw();
    back.querySelector("#kmList").onclick = e => {
      const r = e.target.closest(".kmR"); if (!r) return; const id = r.dataset.id;
      if (e.target.classList.contains("kmX")) { draft[id] = ""; draw(); say(`'${ACTS.find(a => a.id === id).label}' 단축키를 껐어요`); return; }
      if (!e.target.classList.contains("kmK")) return;
      e.target.classList.add("on"); e.target.textContent = "키를 누르세요…";
      capture = ev => {
        ev.preventDefault(); ev.stopPropagation();
        if (ev.key === "Escape") { capture = null; draw(); say("취소했어요"); return; }
        const c = comboOf(ev); if (!c) return;               // Ctrl·Shift만 누른 건 기다림
        capture = null;
        const other = ACTS.find(a => a.id !== id && cur(a.id) === c);
        if (other) { draft[other.id] = ""; say(`'${nice(c)}'는 '${other.label}'에 쓰던 키라, 그쪽은 꺼 뒀어요`); }
        else say(`'${ACTS.find(a => a.id === id).label}' → ${nice(c)}`);
        draft[id] = c; draw();
      };
    };
    const close = () => { capture = null; document.removeEventListener("keydown", cap, true); back.remove(); };
    const cap = ev => { if (capture) capture(ev); };
    document.addEventListener("keydown", cap, true);
    back.querySelector("#kmReset").onclick = () => { draft = {}; draw(); say("모두 기본값으로 바꿨어요 — 저장을 눌러야 적용돼요"); };
    back.querySelector("#kmCancel").onclick = close;
    back.querySelector("#kmSave").onclick = () => {
      const out = {}; for (const a of ACTS) if (a.id in draft && draft[a.id] !== a.def) out[a.id] = draft[a.id];
      fetch("/settings/keys", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ page: PAGE, keys: out }) })
        .then(r => r.json()).then(r => { if (r.error) throw r.error; USER = out; close(); if (window.msg) window.msg("단축키를 저장했어요", "ok"); })
        .catch(e => say("저장 실패: " + e));
    };
    back.addEventListener("pointerdown", e => { if (e.target === back) close(); });
  }
  function init(page, acts) {
    PAGE = page; ACTS = acts;
    fetch("/settings/keys").then(r => r.json()).then(r => { USER = (r.keys || {})[page] || {}; }).catch(() => {});
  }
  const fake = combo => fakeOf(combo, { target: document.body, repeat: false, preventDefault() {}, stopPropagation() {} });   // 메뉴·기능 찾기에서 그 단축키를 누른 것처럼
  window.KEYMAP = { init, wrap, open, nice, keyOf: id => curOf(id), fake, acts: () => ACTS };
})();
