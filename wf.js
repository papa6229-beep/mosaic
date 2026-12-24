// 블러 검수 화면 · 자막 화면이 같이 쓰는 것
//  WF.saveDialog — 작업 파일 저장 창 (작업 이름 · 내 이름·역할 · 방송본부 규칙 파일 이름 · NAS 폴더 골라 저장)
//  WF.notes      — 의견 목록 (국장·검수자·작업자가 타임코드 위치에 남기는 메모, 작업 파일로 주고받음)
(function () {
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const css = `
  .wfm-bk{position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:9000;display:flex;align-items:center;justify-content:center}
  .wfm{background:#1c1917;border:1px solid #44403c;border-radius:12px;padding:20px 22px;width:min(560px,94vw);color:#e7e5e4;font-size:14px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
  .wfm h3{margin:0 0 14px;font-size:17px}
  .wfm label{display:block;margin:10px 0 4px;color:#a8a29e;font-size:13px}
  .wfm input,.wfm select{width:100%;box-sizing:border-box;background:#0c0a09;color:#e7e5e4;border:1px solid #57534e;border-radius:6px;padding:7px 9px;font:inherit}
  .wfm .two{display:flex;gap:10px}.wfm .two>div{flex:1}
  .wfm .fn{margin-top:14px;padding:9px 11px;background:#0c0a09;border:1px dashed #57534e;border-radius:6px;word-break:break-all;color:#fde047;font-weight:600}
  .wfm .hint{color:#a8a29e;font-size:12px;margin-top:4px}
  .wfm .bt{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
  .wfm button{background:#292524;color:#e7e5e4;border:1px solid #57534e;border-radius:6px;padding:8px 12px;font:inherit;cursor:pointer}
  .wfm button.pri{background:#ca8a04;border-color:#ca8a04;color:#1c1917;font-weight:700}
  .wfm button:hover{filter:brightness(1.15)}
  .wfn-row{display:flex;align-items:center;gap:6px;margin:4px 0}
  .wfn-row.on{background:rgba(34,197,94,.12);border-radius:6px}
  .wfn-row .go{white-space:nowrap;font-variant-numeric:tabular-nums;color:#86efac;border-color:#166534}
  .wfn-row input{flex:1;min-width:60px;box-sizing:border-box;background:#0c0a09;color:#e7e5e4;border:1px solid #57534e;border-radius:6px;padding:6px 8px;font:inherit;font-size:14px}
  .wfn-row .by{color:#a8a29e;font-size:12px;white-space:nowrap;max-width:90px;overflow:hidden;text-overflow:ellipsis}
  .wfn-empty{color:#a8a29e;font-size:13px}
  .wfn-stack .wfn-row{flex-wrap:wrap;padding:4px 0;border-bottom:1px solid #292524}
  .wfn-stack .wfn-row .by{flex:1;max-width:none}
  .wfn-stack .wfn-row input{order:9;flex:1 1 100%}`;
  const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);

  const ROLE_TAG = { "컷편집": "컷편집 완료", "국장": "국장확인" };
  const clean = s => String(s || "").replace(/[\\/:*?"<>|\r\n\t]+/g, " ").replace(/^[ .]+|[ .]+$/g, "").replace(/\s{2,}/g, " ").slice(0, 120);
  function nameFor(title, credits, roles) {          // 서버 workfile.name_for 와 같은 규칙
    const who = roles.filter(r => credits[r]).map(r => [r, credits[r]]);
    const rest = who.filter(x => x[0] !== "컷편집");
    return [clean(title) || "작업", ...(rest.length ? rest : who).map(([r, n]) => `${ROLE_TAG[r] || r}(${clean(n)})`)].join("_") + ".fog";
  }

  function saveDialog(jid, before, msg, part) {   // part: { here() → {f, tc} 또는 null, tc(f) } — 있으면 "이 구간만 파트로 저장" 칸을 보임
    return fetch(`/workfile/${jid}/info`).then(r => r.json()).then(inf => {
      if (inf.error) throw inf.error;
      const bk = document.createElement("div"); bk.className = "wfm-bk";
      bk.innerHTML = `<div class="wfm" role="dialog" aria-label="작업 파일 저장">
        <h3>작업 파일 저장</h3>
        <label>작업 이름 <span class="hint">— 품번_배우_파트 (한 원본에서 나눈 파트는 이름을 다르게)</span></label>
        <input id="wfT" value="${esc(inf.title)}" placeholder="예: SIP-017_노노세 아이_파트3">
        <div class="two"><div><label>내 이름 <span class="hint">(이 PC에 기억)</span></label><input id="wfN" value="${esc(inf.me.name)}" placeholder="${esc(inf.me.pc)}"></div>
          <div><label>이번에 한 일</label><select id="wfR"><option value="">(적지 않음)</option>${inf.roles.map(r => `<option${r === inf.me.role ? " selected" : ""}>${r}</option>`).join("")}</select></div></div>
        ${part ? `<label style="display:flex;align-items:center;gap:6px;color:#e7e5e4"><input type="checkbox" id="wfP" style="width:auto"> 이 구간만 파트로 따로 저장 <span class="hint">— 지금 작업은 그대로 두고, 구간 밖은 빼서 새 작업 파일로 (작업 이름은 다르게)</span></label>
        <div id="wfPB" style="display:none"><div class="two"><div><label>파트 시작</label><div style="display:flex;gap:6px"><input id="wfPa" readonly placeholder="재생선을 옮기고 →"><button id="wfPaB" title="지금 재생선 위치를 파트 시작으로">재생선</button></div></div>
          <div><label>파트 끝</label><div style="display:flex;gap:6px"><input id="wfPb" readonly placeholder="재생선을 옮기고 →"><button id="wfPbB" title="지금 재생선 위치를 파트 끝으로">재생선</button></div></div></div>
          <div class="hint">창을 닫지 않고 아래 작업바에서 재생선을 옮긴 뒤 「재생선」을 눌러도 돼요</div></div>` : ""}
        <label>저장될 파일 이름 <span class="hint">— 방송본부 규칙대로 자동</span></label>
        <div class="fn" id="wfF"></div>
        <div class="hint" id="wfW"></div>
        <div class="bt"><button class="pri" id="wfPick">NAS 폴더 골라 저장…</button>
          ${inf.share_dir ? `<button id="wfShare" title="${esc(inf.share_dir)}">공유 폴더에 바로 저장</button>` : ""}
          <button id="wfDown">내려받기</button><span style="flex:1"></span><button id="wfX">취소</button></div></div>`;
      document.body.appendChild(bk);
      const $ = id => bk.querySelector("#" + id);
      const upd = () => {
        const cr = Object.assign({}, inf.credits), r = $("wfR").value;
        if (r) cr[r] = $("wfN").value.trim() || inf.me.pc;
        $("wfF").textContent = nameFor($("wfT").value, cr, inf.roles);
        $("wfW").textContent = inf.last_dir ? `처음 열리는 폴더: ${inf.last_dir} (마지막으로 저장·연 곳)` : inf.share_dir ? `처음 열리는 폴더: ${inf.share_dir}` : "";
      };
      ["wfT", "wfN"].forEach(i => $(i).addEventListener("input", upd)); $("wfR").addEventListener("change", upd); upd();
      const P = { a: null, b: null };
      if (part) {
        $("wfP").onchange = () => {                     // 파트 고르는 동안엔 창 뒤 화면(작업바·영상)을 그대로 만질 수 있게
          const on = $("wfP").checked, dlg = bk.querySelector(".wfm");
          $("wfPB").style.display = on ? "" : "none";
          bk.style.background = on ? "transparent" : ""; bk.style.pointerEvents = on ? "none" : ""; dlg.style.pointerEvents = "auto";
          bk.style.alignItems = on ? "flex-start" : ""; bk.style.justifyContent = on ? "flex-end" : ""; dlg.style.margin = on ? "70px 20px 0 0" : "";
        };
        const take = k => { const h = part.here(); if (!h) return msg("본편을 보고 있을 때 재생선 위치를 잡을 수 있어요", "bad"); P[k] = h.f; $(k === "a" ? "wfPa" : "wfPb").value = h.tc; };
        $("wfPaB").onclick = () => take("a"); $("wfPbB").onclick = () => take("b");
      }
      const close = () => bk.remove();
      $("wfX").onclick = close; bk.addEventListener("pointerdown", e => { if (e.target === bk && !(part && $("wfP").checked)) close(); });
      bk.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Escape") close(); });
      const go = where => {
        const body = { title: $("wfT").value, name: $("wfN").value, role: $("wfR").value, where };
        if (part && $("wfP").checked) {
          if (P.a == null || P.b == null) return msg("파트 시작과 끝을 「재생선」으로 정해 주세요", "bad");
          if (clean($("wfT").value) === clean(inf.title)) return msg("파트는 작업 이름을 다르게 적어 주세요 (예: …_파트1)", "bad");
          body.part = [Math.min(P.a, P.b), Math.max(P.a, P.b)];
        }
        close();
        if (where === "pick") msg("저장 창을 띄웠어요 — 안 보이면 Alt+Tab 으로 찾아 주세요");
        return Promise.resolve(before && before()).then(() => fetch(`/workfile/${jid}/save`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }))
          .then(r => r.json()).then(r => {
            if (r.error) throw r.error;
            if (r.cancel) return msg("저장을 취소했어요");
            if (r.saved) return msg(`${body.part ? "파트 작업 파일" : "작업 파일"} 저장했어요 (${r.parts.join(" · ")}) → ${r.saved}`, "ok");
            const a = document.createElement("a"); a.href = r.download; a.download = r.name; document.body.appendChild(a); a.click(); a.remove();
            msg(`작업 파일을 내려받았어요: ${r.name}`, "ok");
          }).catch(e => msg("작업 파일 저장 실패: " + e, "bad"));
      };
      $("wfPick").onclick = () => go("pick"); if ($("wfShare")) $("wfShare").onclick = () => go("share"); $("wfDown").onclick = () => go("download");
      $("wfT").focus(); $("wfT").select();
    }).catch(e => msg("작업 파일 저장 실패: " + e, "bad"));
  }

  // 의견 목록. opt: { jid, el(목록 넣을 곳), now()→{t} 또는 {o}, go(note), tc(note)→글자(없으면 서버 것), changed(list), msg }
  function notes(opt) {
    const C = { list: [], sel: -1 };
    const memoT = {};
    const api = body => fetch(`/review/${opt.jid}/notes`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(r => r.json()).then(r => { if (r.error) throw r.error; return r; });
    C.render = () => {
      const el = opt.el; if (!el) return;
      el.innerHTML = C.list.length ? C.list.map((n, i) => `<div class="wfn-row${i === C.sel ? " on" : ""}" data-i="${i}">
        <button class="sm go" data-a="go" title="이 위치로">▶ ${esc((opt.tc && opt.tc(n)) || n.tc)}</button>
        <input data-a="memo" value="${esc(n.memo || "")}" title="${esc(n.memo || "")}" placeholder="의견 적기 (예: 블러 작음 / 오타)">
        <span class="by" title="${esc(n.by || "")}">${esc(n.by || "")}</span>
        <button class="sm danger" data-a="x" title="의견 지우기">✕</button></div>`).join("")
        : `<div class="wfn-empty">의견이 없어요 — <kbd>3</kbd> 키를 누르면 지금 위치에 생겨요. 국장님·검수자가 남긴 의견도 여기에 떠요.</div>`;
      opt.changed && opt.changed(C.list);
    };
    C.load = () => fetch(`/review/${opt.jid}/notes`).then(r => r.json()).then(r => { C.list = r.notes || []; C.render(); }).catch(() => {});
    C.add = () => {
      const p = opt.now(); if (!p) return;
      return api(Object.assign({ op: "add", memo: "" }, p)).then(r => {
        C.list = r.notes; C.sel = C.list.findIndex(n => n.id === r.id); C.render();
        const inp = opt.el && opt.el.querySelector(`.wfn-row[data-i="${C.sel}"] input`); if (inp) inp.focus();
        opt.msg(`${C.list[C.sel] ? C.list[C.sel].tc : ""} 의견 추가 — 내용을 적어 주세요`, "ok");
      }).catch(e => opt.msg("의견 저장 실패: " + e, "bad"));
    };
    C.go = i => { if (!C.list[i]) return; C.sel = i; opt.go(C.list[i]); C.render(); };
    C.del = i => { const n = C.list[i]; if (!n) return; api({ op: "del", id: n.id }).then(r => { C.list = r.notes; if (C.sel >= C.list.length) C.sel = -1; C.render(); }).catch(e => opt.msg("의견 지우기 실패: " + e, "bad")); };
    if (opt.el) {
      opt.el.addEventListener("click", e => {
        const r = e.target.closest(".wfn-row"); if (!r) return; const i = +r.dataset.i, a = e.target.dataset.a;
        if (a === "go") C.go(i); else if (a === "x") C.del(i);
      });
      opt.el.addEventListener("input", e => {
        if (e.target.dataset.a !== "memo") return;
        const n = C.list[+e.target.closest(".wfn-row").dataset.i]; if (!n) return;
        n.memo = e.target.value; clearTimeout(memoT[n.id]);
        memoT[n.id] = setTimeout(() => api({ op: "set", id: n.id, memo: n.memo }).catch(err => opt.msg("의견 저장 실패: " + err, "bad")), 500);
      });
      opt.el.addEventListener("keydown", e => { if (e.target.dataset.a === "memo") { e.stopPropagation(); if (e.key === "Enter" || e.key === "Escape") e.target.blur(); } });
    }
    return C;
  }
  window.WF = { saveDialog, notes };
})();
