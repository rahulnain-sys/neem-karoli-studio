"""Keeps the library topped up: asks Claude (the `claude` CLI) for new episode scripts,
validates them, and saves them as YAML. The same guide is used by the Claude Code skill."""
import glob, os, re, shutil, subprocess, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "content", "episodes")


def place_list():
    """Every place with its angles and tags, least used first."""
    from . import director, library
    use = [v for ps in director.ledger().values() for v in ps]
    P = library.places()
    n = {k: sum(v.split(".")[0] == k for v in use)/len(P[k]["views"]) for k in P}
    return "\n".join(f"- {k}.{'|'.join(P[k]['views'])}: {P[k]['name']} [{', '.join(P[k]['tags'])}]" for k in sorted(P, key=n.get))


def write(n):
    from . import pipeline
    if not shutil.which("claude"):
        print("  The script library is used up and the `claude` CLI is not installed, so no new scripts can be written automatically.\n"
              "  Either open this folder in Claude Code and run /baba-shorts, or add YAML files to content/episodes.")
        return []
    guide = open(os.path.join(ROOT, "content", "WRITING_GUIDE.md"), encoding="utf-8").read()
    made = []
    for _ in range(n):
        have = sorted(glob.glob(os.path.join(LIB, "*.yaml")))
        titles = "\n".join("- "+pipeline.read_yaml(p)["title"] for p in have)
        num = max([int(m.group(1)) for p in have if (m := re.match(r"(\d+)", os.path.basename(p)))], default=0)+1
        kind = "gyan" if num % 2 == 0 else "story"
        ask = (f"{guide}\n\n## Places (least used first; choose from the top when they fit)\n{place_list()}\n\n## Task\nWrite ONE new episode of type `{kind}`. Do not repeat these:\n{titles}\n\n"
               "Reply with only the YAML document. First line must be a comment: `# slug: short-latin-slug`.")
        err = ""
        for attempt in range(3):
            r = subprocess.run(["claude", "-p", ask+err], capture_output=True, text=True, cwd=ROOT)
            y = re.sub(r"^```\w*\n|\n?```\s*$", "", r.stdout.strip())
            try:
                ep = yaml.safe_load(y)
                bad = pipeline.validate(ep) if isinstance(ep, dict) else ["not a YAML mapping"]
            except yaml.YAMLError as e:
                bad = [str(e)]
            if not bad:
                m = re.search(r"slug:\s*([a-z0-9-]+)", y)
                p = os.path.join(LIB, f"{num:02d}-{m.group(1) if m else 'katha'}.yaml")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(y+"\n")
                sec = pipeline.build(pipeline.load(p))["total"]
                if 40 <= sec <= 120:
                    print(f"  + {os.path.basename(p)} ({sec:.0f}s)")
                    made.append(p)
                    break
                os.remove(p)
                bad = [f"spoken length was {sec:.0f}s; it must be 45-110s"]
            err = "\n\nYour previous answer had these problems, fix them:\n- "+"\n- ".join(bad)
        else:
            print("  could not get a valid script from Claude: "+"; ".join(bad))
    return made
