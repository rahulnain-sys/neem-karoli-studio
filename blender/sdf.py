"""Tiny signed-distance-field sculpting kit: smooth primitives -> watertight mesh."""
import numpy as np
from skimage.measure import marching_cubes


class Grid:
    def __init__(self, lo, hi, step):
        self.lo, self.step = np.array(lo, np.float32), step
        ax = [np.arange(l, h, step, dtype=np.float32) for l, h in zip(lo, hi)]
        self.x, self.y, self.z = np.meshgrid(*ax, indexing="ij", sparse=True)

    def sphere(self, c, r):
        return np.sqrt((self.x-c[0])**2+(self.y-c[1])**2+(self.z-c[2])**2)-r

    def ellipsoid(self, c, r, rot=None):
        p = [self.x-c[0], self.y-c[1], self.z-c[2]]
        if rot is not None:
            p = [p[0]*rot[0][i]+p[1]*rot[1][i]+p[2]*rot[2][i] for i in range(3)]
        k0 = np.sqrt(sum((q/s)**2 for q, s in zip(p, r)))
        k1 = np.sqrt(sum((q/s**2)**2 for q, s in zip(p, r)))
        return k0*(k0-1)/np.maximum(k1, 1e-6)

    def capsule(self, a, b, ra, rb=None):
        rb = ra if rb is None else rb
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        d = b-a
        t = ((self.x-a[0])*d[0]+(self.y-a[1])*d[1]+(self.z-a[2])*d[2])/max(float(d@d), 1e-9)
        t = np.clip(t, 0, 1)
        return np.sqrt((self.x-a[0]-t*d[0])**2+(self.y-a[1]-t*d[1])**2 +
                       (self.z-a[2]-t*d[2])**2)-(ra+(rb-ra)*t)

    def path(self, pts, radii, k=0.03):
        d = None
        for i in range(len(pts)-1):
            c = self.capsule(pts[i], pts[i+1], radii[i], radii[i+1])
            d = c if d is None else union(d, c, k)
        return d

    def mesh(self, d):
        v, f, _, _ = marching_cubes(np.ascontiguousarray(d), 0.0, spacing=(self.step,)*3)
        return v+self.lo, f[:, ::-1]


def union(a, b, k=0.1):
    h = np.clip(0.5+0.5*(b-a)/k, 0, 1)
    return b+(a-b)*h-k*h*(1-h)


def cut(a, b, k=0.05):
    """a minus b, smoothly."""
    h = np.clip(0.5-0.5*(a+b)/k, 0, 1)
    return a+(-b-a)*h+k*h*(1-h)


def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def rot(axis, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
