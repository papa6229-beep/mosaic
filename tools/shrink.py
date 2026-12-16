"""비교용 작은 사본 만들기: 폴더 안(하위 폴더 포함)의 영상을 모두 960x540 작은 mp4로 만들어 <폴더>\\_비교용 에 같은 구조로 저장
방송본부 원본·송출 영상을 Claude가 가져가 블러 위치·크기·농도를 비교할 수 있게 (원본 파일은 건드리지 않음)
사용: 비교용사본.bat 위에 폴더를 끌어다 놓거나, 실행 후 폴더 경로를 붙여 넣기"""
import os, sys, subprocess, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTS = (".mp4", ".mxf", ".mov", ".mkv", ".avi", ".mts", ".m2ts", ".ts", ".wmv")
OUT = "_비교용"


def _args():
    cands = []
    if os.name == "nt":                                   # 한글·띄어쓰기 경로를 윈도우 원래 명령줄에서 읽기
        try:
            import ctypes
            from ctypes import wintypes
            f = ctypes.windll.kernel32.GetCommandLineW; f.restype = wintypes.LPCWSTR
            g = ctypes.windll.shell32.CommandLineToArgvW
            g.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]; g.restype = ctypes.POINTER(wintypes.LPWSTR)
            n = ctypes.c_int(); av = g(f(), ctypes.byref(n)); w = [av[k] for k in range(n.value)]
            k = next((k for k, a in enumerate(w) if a.lower().endswith("shrink.py")), None)
            if k is not None:
                cands += w[k + 1:] + [" ".join(w[k + 1:])]
        except Exception:
            pass
    return cands + sys.argv[1:] + [" ".join(sys.argv[1:])]


def _dir(cands):
    for c in cands:
        c = c.strip().strip('"').strip("'").strip()
        if c.startswith("& "):
            c = c[2:].strip().strip("'")
        if c and os.path.isdir(c):
            return c
    return None


def _low_priority():
    if os.name == "nt":                                   # 이 PC를 계속 쓸 수 있게 낮은 우선순위로
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
        except Exception:
            pass


def main():
    root = _dir(_args())
    while not root:
        print("영상 폴더를 이 창에 끌어다 놓거나 경로를 붙여 넣은 뒤 엔터를 눌러 주세요. (예: D:\\소스 영상)")
        try:
            root = _dir([input("> ")])
        except Exception:
            return 1
        if not root:
            print("그 폴더를 못 찾았어요.")
    import media
    ff = media.ffmpeg_exe()
    _low_priority()
    files = []
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if x != OUT]
        files += [os.path.join(d, f) for f in sorted(fs) if f.lower().endswith(EXTS)]
    print(f"영상 {len(files)}개 — 작은 사본을 {os.path.join(root, OUT)} 에 만들어요. (원본은 그대로)")
    t0 = time.time()
    for k, src in enumerate(files, 1):
        rel = os.path.relpath(src, root)
        dst = os.path.join(root, OUT, os.path.splitext(rel)[0] + ".mp4")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"[{k}/{len(files)}] 이미 있음: {rel}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"[{k}/{len(files)}] {rel} ...", end="", flush=True)
        t = time.time()
        # 인터레이스(송출 MXF)는 풀어서, 장 수는 그대로 (원본과 프레임 단위로 맞춰 보기 위해)
        cmd = [ff, "-y", "-v", "error", "-threads", "2", "-i", src, "-an",
               "-vf", "bwdif=mode=send_frame:parity=auto:deint=interlaced,scale=960:540:flags=area,format=yuv420p",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-threads", "2", dst + ".tmp.mp4"]
        r = subprocess.run(cmd)
        if r.returncode == 0:
            os.replace(dst + ".tmp.mp4", dst)
            print(f" 끝 ({time.time() - t:.0f}초, {os.path.getsize(dst) / 1e6:.0f}MB)")
        else:
            print(" 실패")
            try:
                os.remove(dst + ".tmp.mp4")
            except OSError:
                pass
    print(f"\n모두 끝났어요 ({(time.time() - t0) / 60:.1f}분). 이 창은 닫아도 돼요.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        if os.name == "nt":
            input("엔터를 누르면 창이 닫혀요.")
