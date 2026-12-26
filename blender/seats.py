"""What Baba sits on: his wooden takht with a white sheet, or a woven mat on the ground."""
import numpy as np
import pbr
from hero import value_noise


def _sheeted(w, d, h, r, drop, seed, m, z0):
    """Mattress covered by a loose cotton sheet with soft wrinkles and a hanging edge."""
    from mesh import make_mesh
    nx, ny = int((w+2*drop)/.12), int((d+2*drop)/.12)
    U, V = np.meshgrid(np.linspace(-w/2-drop, w/2+drop, nx), np.linspace(-d/2-drop, d/2+drop, ny), indexing="ij")
    ox, oy = np.maximum(np.abs(U)-w/2, 0), np.maximum(np.abs(V)-d/2, 0)
    o = np.hypot(ox, oy)
    x, y = np.clip(U, -w/2, w/2), np.clip(V, -d/2, d/2)
    dx, dy = np.sign(U)*ox, np.sign(V)*oy
    n = np.maximum(o, 1e-6)
    a = np.minimum(o/r, np.pi/2)
    out, down = r*np.sin(a), r*(1-np.cos(a))+np.maximum(o-r*np.pi/2, 0)
    P = np.stack([x+dx/n*out, y+dy/n*out, z0-down], -1).reshape(-1, 3)
    k = value_noise(np.c_[P[:, :2]*.55, P[:, 2]*.2], seed)-.5
    k2 = value_noise(np.c_[P[:, 0]*1.7+3, P[:, 1]*.8, P[:, 2]*.3], seed+1)-.5
    fl = np.clip(down.ravel()/1.2, 0, 1)
    crease = np.abs(value_noise(np.c_[P[:, 0]*.9+P[:, 1]*.5, P[:, 1]*.35, P[:, 2]*.2], seed+2)-.5)
    P[:, 2] += (.22*k+.16*k2-.55*np.exp(-(crease/.035)**2)*.12)*(1-fl)
    wav = np.sin((P[:, 0]+P[:, 1])*2.6+4*k)*.10*fl
    P[:, 0] += np.sign(P[:, 0])*wav*(ox.ravel() > 0)
    P[:, 1] += np.sign(P[:, 1])*wav*(oy.ravel() > 0)
    i = np.arange((nx-1)*ny).reshape(nx-1, ny)[:, :-1].ravel()
    o_ = make_mesh("sheet", P, np.c_[i, i+ny, i+ny+1, i+1], m)
    s = o_.modifiers.new("s", "SOLIDIFY")
    s.thickness = .02
    return o_


def takht(top, cx=0.0, cy=.4, w=18.0, d=13.5, cloth=(.93, .90, .84)):
    """Returns the objects; `top` is the height of the seat."""
    from world_kit import box, lathe
    wood = pbr.material("dark_wood", 9, 1.0, bright=.85)
    H = 4.2
    sheet = pbr.material("cotton_jersey", 3.0, .5, tint=cloth, sat=0, bright=1.6)
    out = [_sheeted(w-.6, d-.6, 1, .35, 1.0, 5, sheet, top)]
    out[0].location = (cx, cy, 0)
    out.append(box((cx, cy, top-.62), (w-.7, d-.7, .9), pbr.material("cotton_jersey", 3.0, .5, tint=cloth, sat=0, bright=1.4), .25))
    fr = top-1.32
    for y in (-1, 1):
        out.append(box((cx, cy+y*(d/2-.25), fr), (w, .5, .75), wood, .05))
    for x in (-1, 1):
        out.append(box((cx+x*(w/2-.25), cy, fr), (.5, d, .75), wood, .05))
    leg = [(.42, 0), (.46, .12), (.34, .35), (.40, .8), (.50, 1.35), (.36, 1.75), (.44, 2.1), (.52, 2.35), (.52, H-1.0)]
    for x in (-1, 1):
        for y in (-1, 1):
            out.append(lathe(leg, (cx+x*(w/2-.35), cy+y*(d/2-.35), top-H), wood, 28))
    return [o for o in out if o is not None]


def mat(top, cx=0.0, cy=.2):
    """Woven red and natural sitting mat with a fringe-like edge."""
    from world_kit import box
    a = pbr.material("hessian_230", 2.6, 1.6, tint=(.62, .13, .09), bright=1.5)
    b = pbr.material("hessian_230", 2.6, 1.6, tint=(.95, .78, .50), bright=1.3)
    return [box((cx, cy, top-.10), (17.5, 13.0, .16), b, .05), box((cx, cy, top-.06), (15.9, 11.4, .17), a, .04)]


SEATS = {"takht": (takht, 4.2), "mat": (mat, .18)}
