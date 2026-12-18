"""포그 일괄 비교용 (방송본부 샘플): 폴더 안(하위 폴더 포함)의 '원본영상_*' 을 지금 포그 첫 화면 기본 설정 그대로
자동 블러 → 결과를 960x540 작은 사본으로 <폴더>\\_비교용\\<분류>\\포그결과_*.mp4 에 저장 (+ 블러 위치 기록 json).
송출본과 같은 방법으로 비교해 '덮는 범위·삐져나옴·따라가기·시작/끝 시점·크기·진하기·번짐'을 재기 위함.
큰 결과 파일은 사본을 만든 뒤 지움 (원본은 건드리지 않음). 이미 만든 것은 건너뜀 (중간에 꺼져도 이어서).
사용: 포그일괄비교.bat 위에 샘플 폴더(예: D:\\소스 영상)를 끌어다 놓기"""
import os, sys, json, time, shutil, subprocess, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
EXTS = (".mp4", ".mxf", ".mov", ".mkv", ".avi", ".mts", ".m2ts", ".ts", ".wmv")
OUT = "_비교용"


def main():
    from shrink import _args, _dir, _low_priority
    base = _dir(_args())
    while not base:
        print("샘플 폴더를 이 창에 끌어다 놓은 뒤 엔터를 눌러 주세요.")
        try:
            base = _dir([input("> ")])
        except Exception:
            return 1
    _low_priority()
    srcs = []
    for dp, dn, fn in os.walk(base):
        dn[:] = [d for d in dn if d != OUT and not d.startswith(".")]
        for f in sorted(fn):
            if f.startswith("원본") and f.lower().endswith(EXTS):
                srcs.append(os.path.join(dp, f))
    if not srcs:
        print("'원본…' 으로 시작하는 영상이 없어요.")
        return 1
    import cv2, media, app, cover2
    import logging
    for lg in ("ultralytics", "ultralytics.utils"):          # 'half is deprecated' 안내 문구가 진행 줄을 덮지 않게
        logging.getLogger(lg).setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore")
    SET = os.environ.get("FOG_SET", "")                          # 새설정 비교: 포그일괄비교_새설정.bat 가 넘김
    cover2.SIZE_K = float(os.environ.get("FOG_SCALE", 0.8))
    cover2.BLUR_FRAC = float(os.environ.get("FOG_BLUR", 0.2))
    cover2.FEATHER_W = float(os.environ.get("FOG_FEATHER", 0.55))
    cover2.FEATHER_PX = 200 * cover2.FEATHER_W / 0.7
    cover2.HAIR, cover2.FAST_SCAN, cover2.FAST_SAVE, cover2.HAIR_REACH = True, False, False, 0.8
    job = {}
    app.ensure_model(job)
    for lg in ("ultralytics", "ultralytics.utils"):          # 모델을 불러온 뒤에도 한 번 더 (불러올 때 설정이 되돌아감)
        logging.getLogger(lg).setLevel(logging.ERROR)
    print(f"원본 {len(srcs)}개를 블러 처리해요 (하나씩 차례로) — 크기 {cover2.SIZE_K} · 세기 {cover2.BLUR_FRAC} · 번짐 {cover2.FEATHER_W}" + (f" · 결과 이름: 포그결과{SET}_…" if SET else ""))
    t_all = time.time()
    for k, src in enumerate(srcs, 1):
        rel = os.path.relpath(os.path.dirname(src), base)
        od = os.path.join(base, OUT, rel)
        os.makedirs(od, exist_ok=True)
        name = os.path.splitext(os.path.basename(src))[0]
        tag = name.split("_", 1)[1] if "_" in name else name
        dst_small = os.path.join(od, "포그결과" + SET + "_" + tag + ".mp4")
        if os.path.exists(dst_small):
            print(f"[{k}/{len(srcs)}] {rel}\\{name} — 이미 있어서 건너뜀")
            continue
        print(f"[{k}/{len(srcs)}] {rel}\\{name} 처리 중…", flush=True)
        t = time.time()
        work = os.path.join(ROOT, "tmp", "fog_batch")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work, exist_ok=True)
        app._set_hw(src, job)
        n = int(cv2.VideoCapture(src).get(cv2.CAP_PROP_FRAME_COUNT))
        ana = app._make_ana(src, work)
        boxes, all_boxes, exps, n2 = app.detect_all(src, job, n, None, [], ana)
        app._finish_ana(ana, work, n2)
        n = n2 if n2 > 0 else n
        bj = os.path.join(work, "boxes.json")
        json.dump(boxes, open(bj, "w"))
        json.dump(all_boxes, open(os.path.join(work, "boxes_all.json"), "w"))
        if exps is not None:
            json.dump(exps, open(os.path.join(work, "exposures.json"), "w"))
        big = os.path.join(work, "out" + os.path.splitext(src)[1])
        app.render(src, bj, big, job, n, {})
        if not os.path.exists(big):
            print("   결과 영상을 못 만들었어요 — 다음으로 넘어가요")
            continue
        tmp = dst_small + ".part.mp4"
        subprocess.run([media.ffmpeg_exe(), "-y", "-v", "error", "-i", big, "-an", "-vf", "scale=960:540",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", tmp], check=False)
        if os.path.exists(tmp):
            os.replace(tmp, dst_small)
        jd = os.path.join(od, "포그자료" + SET + "_" + tag)                  # 원본 모자이크 위치·블러 계획 (작은 파일들)
        os.makedirs(jd, exist_ok=True)
        for f in ("boxes_all.json", "blur_plan.json", "exposures.json", "segments.json"):
            if os.path.exists(os.path.join(work, f)):
                shutil.copy2(os.path.join(work, f), os.path.join(jd, f))
        shutil.rmtree(work, ignore_errors=True)
        print(f"   끝 ({(time.time() - t) / 60:.1f}분)", flush=True)
    print(f"\n모두 끝 ({(time.time() - t_all) / 60:.0f}분). 결과: {os.path.join(base, OUT)} 안의 '포그결과_…' 와 '포그자료_…' 폴더")
    return 0


if __name__ == "__main__":
    try:
        r = main()
    except Exception:
        import traceback
        traceback.print_exc()
        print("오류가 났어요. 이 창을 캡처해서 보내 주세요.")
        r = 1
    if os.name == "nt":
        input("\n엔터를 누르면 닫혀요")
    sys.exit(r)
