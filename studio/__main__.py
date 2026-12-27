"""python -m studio                 -> make the next batch of videos (default 3)
   python -m studio -n 2            -> make 2
   python -m studio 04 ...          -> make specific episodes (id prefix or a path)
   python -m studio list            -> show the library and what is already done
   python -m studio check [ids]     -> validate scripts and print durations (new scripts are voiced first)
   python -m studio review 04       -> check a finished video: contact sheet + jumps, flashing, loudness
   python -m studio cover 04        -> make only the cover picture again
   python -m studio places          -> show every place, its views, tags and how often it was used
   python -m studio write [-n 3]    -> have Claude write new scripts into the library"""
import argparse, datetime, glob, json, os
from . import director, pipeline, voice, writer

ROOT = pipeline.ROOT
LIB = os.path.join(ROOT, "content", "episodes")
HIST = os.path.join(ROOT, "content", "history.json")


def library():
    return sorted(glob.glob(os.path.join(LIB, "*.yaml")))


def history():
    if not os.path.exists(HIST):
        return {}
    with open(HIST, encoding="utf-8") as f:
        return json.load(f)


def resolve(q):
    if os.path.exists(q):
        return q
    m = [p for p in library() if os.path.basename(p).startswith(q)]
    if len(m) != 1:
        raise SystemExit(f"'{q}' matches {len(m)} episodes; run: ./run.sh list")
    return m[0]


def main():
    ap = argparse.ArgumentParser(prog="run.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*")
    ap.add_argument("-n", type=int, default=pipeline.CFG["videos_per_run"])
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "output"))
    a = ap.parse_args()
    cmd = a.what[0] if a.what else ""
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    if cmd == "list":
        h = history()
        for p in library():
            print(("✔ " if name(p) in h else "· ")+name(p), " ", h.get(name(p), ""))
        return
    if cmd == "check":
        for p in [resolve(q) for q in a.what[1:]] or library():
            tl = pipeline.build(pipeline.load(p))
            ok = 40 <= tl["total"] <= 120
            print(f"{'✔' if ok else '✗'} {name(p):34s} {tl['total']:5.1f}s", flush=True)
            old = director.seen_before(tl["id"], tl["plates"]) if name(p) not in history() else []
            if old:
                print("  ! already shown in another video, pick a fresh view (./run.sh places): "+", ".join(f"shot {i} {v} ({k[:2]})" for i, v, k in old), flush=True)
        return
    if cmd == "review":
        from . import review
        for ep in [name(resolve(q)) for q in a.what[1:]] or sorted(history()):
            v = review.newest(ep)
            if not v:
                print(f"- {ep}: no video in output/")
                continue
            sheet, bad = review.review(v)
            print(f"{'✗' if bad else '✔'} {ep}: {'; '.join(bad) or 'no problems found'}   {os.path.relpath(sheet, ROOT)}", flush=True)
        return
    if cmd == "cover":
        from . import review
        for p in [resolve(q) for q in a.what[1:]]:
            v = review.newest(name(p))
            if not v:
                raise SystemExit(f"{name(p)}: no video in output/ yet")
            ep = pipeline.load(p)
            path = os.path.join(os.path.dirname(v), "cover.jpg")
            pipeline.cover(pipeline.build(ep), path, ep.get("cover"))
            print(f"✔ {os.path.relpath(path, ROOT)}", flush=True)
        return
    if cmd == "places":
        from . import library as lib
        use = [v for ps in director.ledger().values() for v in ps]
        for k, p in lib.places().items():
            print(f"{k:20s} {''.join(p['views']):5s} used {sum(v.split('.')[0] == k for v in use):2d}x  {p['name']}  [{', '.join(p['tags'])}]")
        return
    if cmd == "write":
        writer.write(a.n)
        return
    if a.what:
        todo = [resolve(q) for q in a.what]
    else:
        todo = [p for p in library() if name(p) not in history()][:a.n]
        if len(todo) < a.n:
            print(f"Library has {len(todo)} unused scripts, writing {a.n-len(todo)} new...")
            todo += writer.write(a.n-len(todo))
    if not todo:
        raise SystemExit("Nothing to make: add scripts to content/episodes, or pass an id to re-make one.")
    voice.ensure_models()
    day = os.path.join(a.out, datetime.date.today().isoformat())
    voice.prepare([pipeline.load(p) for p in todo])       # one model load for the whole batch
    made = []
    for p in todo:
        made.append(pipeline.produce(p, day))
        h = history()
        h[name(p)] = datetime.date.today().isoformat()
        json.dump(h, open(HIST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nतैयार! Ready to post:")
    for m in made:
        print("  "+os.path.relpath(m, os.getcwd()))


if __name__ == "__main__":
    main()
