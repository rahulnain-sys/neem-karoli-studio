"""Look over a finished video: a contact sheet with one frame per shot, and checks for jumps, flashing, black frames and loudness."""
import glob, os, re, subprocess
import cv2
import numpy as np
from . import pipeline

LOUD = (-15.5, -12.5)                                              # LUFS that Reels and Shorts play back unchanged


def faults(change, bright, cuts, fps):
    """Problems in a video. change[i]: how much frame i+1 differs from frame i (0-255); bright[i]: mean level of frame i."""
    out = []
    near = lambda t: any(-.1 < t-c < .6 for c in cuts) or t < .6
    jumps = [(i+1)/fps for i in range(8, len(change)-8)
             if not near((i+1)/fps) and change[i] > 3.2*np.median(change[i-8:i+9])+1.2]
    if jumps:
        out.append("sudden jumps at "+", ".join(f"{t:.1f}s" for t in jumps[:8]))
    k = 3
    up = np.array([i/fps for i in range(k, len(bright)) if bright[i]-bright[i-k] > 20 and not near(i/fps)])
    up = up[np.diff(up, prepend=-9) > .12]
    if any(((up >= t) & (up < t+1)).sum() > 3 for t in up):
        out.append("more than 3 flashes in a second: unsafe for sensitive viewers")
    n = sum(b < 4 for b in bright[5:-int(fps*.6)])
    if n:
        out.append(f"{n} black frames")
    return out


def loudness(path):
    r = subprocess.run([pipeline.ffmpeg(), "-hide_banner", "-i", path, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r)
    return float(m[-1]) if m else None


def newest(ep):
    v = glob.glob(os.path.join(pipeline.ROOT, "output", "*", ep, ep+".mp4"))
    return max(v, key=os.path.getmtime) if v else None


def review(path):
    """Writes review.jpg next to the video; returns (sheet path, list of problems)."""
    ep = os.path.splitext(os.path.basename(path))[0]
    tl = pipeline.build(pipeline.load(os.path.join(pipeline.ROOT, "content", "episodes", ep+".yaml")))
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS)
    want = {int((s["t0"]+.55*s["dur"])*fps): i for i, s in enumerate(tl["shots"])}
    tiles, change, bright, prev, k = {}, [], [], None, 0
    while True:
        ok, f = c.read()
        if not ok:
            break
        s = cv2.resize(f, (270, 480), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bright.append(float(g.mean()))
        g = g[45:345]                                              # without captions and the channel label
        if prev is not None:
            change.append(float(np.abs(g-prev).mean()))
        prev = g
        if k in want:
            q = tl["shots"][want[k]]
            s = cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA)
            cv2.putText(s, f"{want[k]+1}  {q['plate']}  {q.get('take') or ''}", (6, 632), 0, .46, (255, 255, 255), 1, cv2.LINE_AA)
            tiles[want[k]] = s
        k += 1
    T = [tiles[i] for i in sorted(tiles)]
    cols = 6
    T += [np.zeros_like(T[0])]*(-len(T) % cols)
    out = os.path.join(os.path.dirname(path), "review.jpg")
    cv2.imwrite(out, np.vstack([np.hstack(T[i:i+cols]) for i in range(0, len(T), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    bad = faults(np.array(change), np.array(bright), [s["t0"] for s in tl["shots"]], fps)
    L = loudness(path)
    if L is None or not LOUD[0] <= L <= LOUD[1]:
        bad.append(f"loudness {L} LUFS, should be about -14")
    if abs(k/fps-tl["total"]) > .5:
        bad.append(f"video is {k/fps:.1f}s but the script needs {tl['total']:.1f}s")
    return out, bad
