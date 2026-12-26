"""Body poses for the MakeHuman skeleton. Turns are rotation sequences about the rest-pose world axes
(x = person's left, -y = forward, z = up), given for the right side (negative x) and mirrored.
Flexing a limb forward is a negative x turn."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot


def seq(*steps):
    """seq(("z", 20), ("x", -80)) = first turn about z, then about x"""
    R = np.eye(3)
    for a, d in steps:
        R = Rot.from_euler(a, d, degrees=True).as_matrix() @ R
    return R


def both(turns):
    """Right-side turns plus their mirror image on the left."""
    F = np.diag([-1., 1, 1])
    out = dict(turns)
    for b, R in turns.items():
        if b.endswith(".R"):
            out[b[:-2]+".L"] = F @ R @ F
    return out


def fingers(curl, thumb=(0, 0, 0), side="R", spread=0.0, straight=()):
    """Curl fingers 2..5 (index..little). In the A-pose the palm faces the thigh and slightly back."""
    out = {}
    for i in (2, 3, 4, 5):
        c = 0 if i in straight else curl
        for j, k in ((1, .85), (2, 1.0), (3, .7)):
            out[f"finger{i}-{j}.{side}"] = ("curl", c*k, spread*(i-3.3) if j == 1 else 0)
    for j in (1, 2, 3):
        out[f"finger1-{j}.{side}"] = ("curl", thumb[j-1], 0)
    return out


def _unit(v):
    v = np.asarray(v, float)
    return v/np.linalg.norm(v)


def _swing(a, b):
    """Smallest rotation taking direction a to b."""
    a, b = _unit(a), _unit(b)
    c = np.cross(a, b)
    s_, d = np.linalg.norm(c), a @ b
    return np.eye(3) if s_ < 1e-8 else Rot.from_rotvec(c/s_*np.arctan2(s_, d)).as_matrix()


def arm(P, side, upper, fore, hand, palm):
    """Aim an arm: directions of the upper arm, forearm, fingers and palm in world space (person's right = -x)."""
    s_ = "."+side
    sh, el, wr = P["upperarm01"+s_][0], P["lowerarm01"+s_][0], P["wrist"+s_][0]
    i1, m1, l1 = P["finger2-1"+s_][0], P["finger3-1"+s_][0], P["finger5-1"+s_][0]
    G1 = _swing(el-sh, upper)
    G2 = _swing(G1 @ (wr-el), fore) @ G1
    n0 = np.cross(i1-wr, l1-wr)*(1 if side == "R" else -1)
    f0 = _unit(m1-wr)
    n0 = _unit(n0-(n0 @ f0)*f0)
    f1 = _unit(hand)
    n1 = np.asarray(palm, float)
    n1 = _unit(n1-(n1 @ f1)*f1)
    fr = lambda f, n: np.stack([f, n, np.cross(f, n)], 1)
    G3 = fr(f1, n1) @ fr(f0, n0).T
    # share the wrist twist with the forearm so the skin does not candy-wrap
    ax = _unit(fore)
    q = Rot.from_matrix(G3 @ _swing(G2 @ f0, G3 @ f0).T @ G2.T).as_rotvec() if False else Rot.from_matrix(G3 @ G2.T).as_rotvec()
    tw = float(q @ ax)
    H2 = Rot.from_rotvec(ax*tw*.55).as_matrix() @ G2
    return {"upperarm01"+s_: G1, "lowerarm01"+s_: G1.T @ G2, "lowerarm02"+s_: G2.T @ H2, "wrist"+s_: H2.T @ G3}


def reach(P, side, wrist, elbow_hint):
    """Two-bone reach: directions of upper arm and forearm that put the wrist on a point in space."""
    s_ = "."+side
    sh, el, wr = P["upperarm01"+s_][0], P["lowerarm01"+s_][0], P["wrist"+s_][0]
    a, b = np.linalg.norm(el-sh), np.linalg.norm(wr-el)
    d = np.asarray(wrist, float)-sh
    L = np.clip(np.linalg.norm(d), abs(a-b)+.05, a+b-.02)
    u = _unit(d)
    x = (a*a-b*b+L*L)/(2*L)
    h = np.asarray(elbow_hint, float)
    h = _unit(h-(h @ u)*u)
    e = sh+u*x+h*np.sqrt(max(a*a-x*x, 0))
    return e-sh, sh+u*L-e


LEGS = both({"upperleg01.R": seq(("z", -82), ("x", -86), ("z", -46)), "lowerleg01.R": seq(("x", 136)), "foot.R": seq(("x", 26))})


def flip(v):
    return np.array(v, float)*[-1, 1, 1]


def make(name, P):
    """Bone turns for a named pose on the body whose joints are P."""
    lap = lambda side: arm(P, side, *[(q if side == "R" else flip(q)) for q in ((-.34, -.20, -.92), (.60, -.74, -.18), (.86, -.42, -.20), (.10, .35, .93))])
    t = {**lap("R"), **lap("L"), **fingers(24, (4, 10, 10), "R"), **fingers(24, (4, 10, 10), "L")}
    if name.startswith("seated"):
        t.update(LEGS)
    if "rest" in name:                                               # arms hanging at the sides
        for sd, k in (("R", 1), ("L", -1)):
            f = lambda q: np.array(q, float)*[k, 1, 1]
            t.update(arm(P, sd, f((-.20, .02, -.98)), f((-.05, -.22, -.97)), f((.02, -.20, -.98)), f((1, .05, 0))))
            t.update(fingers(16, (4, 6, 6), sd))
    if name.endswith("stir"):                                        # both hands on a long ladle
        for sd, w, e in (("R", (-1.05, -3.3, 3.2), (-.9, .2, -.5)), ("L", (.35, -3.6, 2.5), (.9, .2, -.5))):
            up, fo = reach(P, sd, w, e)
            t.update(arm(P, sd, up, fo, (0, -.85, -.5), (1 if sd == "R" else -1, .1, .1)))
            t.update(fingers(62, (22, 26, 24), sd))
    if name.endswith("ticket"):                                      # one hand out, asking
        up, fo = reach(P, "R", (-1.35, -3.6, 3.7), (-.7, .1, -.7))
        t.update(arm(P, "R", up, fo, (.15, -.97, .10), (.1, -.05, 1)))
        t.update(fingers(10, (0, 6, 6), "R"))
    if name.endswith("bless"):                                       # abhaya: open palm, "do not fear"
        t.update(arm(P, "R", (-.36, -.34, -.87), (-.16, -.62, .77), (-.04, -.16, .99), (.10, -1, -.12)))
        t.update(fingers(7, (0, 6, 4), "R", spread=2.0))
    if name.endswith("teach"):                                       # upadesh: index finger raised
        t.update(arm(P, "R", (-.34, -.36, -.87), (-.06, -.66, .75), (.02, -.22, .97), (.62, -.78, .0)))
        t.update(fingers(78, (30, 38, 34), "R", straight=(2,)))
    if name.endswith("namaste"):                                     # palms together in front of the heart
        for sd, k in (("R", 1), ("L", -1)):
            f = lambda q: np.array(q, float)*[k, 1, 1]
            zs = P["upperarm01.R"][0][2]-5.49                         # shorter people join their hands lower
            up, fo = reach(P, sd, f((-.315, -2.55, 4.35+zs)), f((-.85, .10, -.55)))
            t.update(arm(P, sd, up, fo, f((0, -.30, .95)), f((1, .02, .0))))
            t.update(fingers(-6, (0, 0, 0), sd))                      # flat palms that just touch, thumbs beside the fingers
            along = _unit(P["finger3-1."+sd][0]-P["wrist."+sd][0])
            t["finger1-1."+sd] = Rot.from_rotvec(along*np.radians(38)*k).as_matrix()
    return t


NAMES = ("stand", "stand_namaste", "seated", "seated_bless", "seated_teach", "seated_namaste")
