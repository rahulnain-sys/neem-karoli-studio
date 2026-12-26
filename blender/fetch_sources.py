"""Download the free building blocks the 3D library is made from (only needed to change the 3D side).

  MakeHuman / MPFB2 body, sliders, skeleton   CC0
  Poly Haven panoramas and surface materials  CC0
  Depth-Anything-V2-Small                     Apache-2.0
  UperNet-Swin-Small (scene parsing)          MIT
"""
import io, os, sys, zipfile, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MH = os.path.join(ROOT, ".cache", "3d", "mh")
MODELS = os.path.join(ROOT, ".cache", "models")


def body():
    if os.path.exists(os.path.join(MH, "3dobjs", "base.obj")):
        return
    print("body model...", flush=True)
    with urllib.request.urlopen("https://codeload.github.com/makehumancommunity/mpfb2/zip/refs/heads/master") as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    pre = next(n for n in z.namelist() if n.endswith("src/mpfb/data/"))
    for n in z.namelist():
        if n.startswith(pre) and not n.endswith("/"):
            p = os.path.normpath(os.path.join(MH, n[len(pre):]))
            if p.startswith(MH+os.sep):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(z.read(n))


def nets():
    for d, repo in (("depth", "depth-anything/Depth-Anything-V2-Small-hf"), ("upernet", "openmmlab/upernet-swin-small")):
        for f in ("config.json", "preprocessor_config.json", "model.safetensors"):
            p = os.path.join(MODELS, d, f)
            if not os.path.exists(p):
                print(d, f, flush=True)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{f}", p+".part")
                os.replace(p+".part", p)


if __name__ == "__main__":
    body()
    nets()
    sys.path[:0] = [os.path.join(ROOT, "library"), os.path.join(ROOT, "blender")]
    import panos, pbr
    print("panoramas (about 3 GB)...", flush=True)
    panos.fetch()
    print("materials...", flush=True)
    for m in pbr.INDEX():
        pbr.files(m)
    print("ready")
