"""Devanagari -> phoneme/viseme sequence. Hindi spelling is phonetic, so lip shapes can be
derived straight from the script (with schwa deletion)."""
import re

V = {"अ": "a", "आ": "A", "इ": "i", "ई": "I", "उ": "u", "ऊ": "U", "ऋ": "ri", "ए": "e", "ऐ": "E", "ओ": "o", "औ": "O", "ऑ": "O", "ऍ": "E"}
M = {"ा": "A", "ि": "i", "ी": "I", "ु": "u", "ू": "U", "ृ": "ri", "े": "e", "ै": "E", "ो": "o", "ौ": "O", "ॉ": "O", "ॅ": "E"}
LAB, LDN = set("पफबभम"), set("व")
FRIC = set("सशषज़झछच")
NAS = set("नमणङञ")
SON = set("यरलवहळड़ढ़")
CONS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ")
HAL, NUK, ANU, CHB, VIS = "्", "़", "ं", "ँ", "ः"

# vowel -> (viseme, relative duration)
VIS_V = {"a": ("a1", .75), "A": ("a3", 1.5), "i": ("e1", .8), "I": ("e2", 1.35), "u": ("o1", .8), "U": ("o1", 1.35),
         "e": ("e2", 1.3), "E": ("e2", 1.3), "o": ("o2", 1.35), "O": ("o2", 1.4)}


def syllables(word):
    """[(consonants, vowel or None)]"""
    out, cons = [], []
    w = re.sub("[^\u0900-\u097f]", "", word)
    i = 0
    while i < len(w):
        c = w[i]
        if c in CONS:
            cons.append(c)
            j = i+1
            if j < len(w) and w[j] == NUK:
                j += 1
            if j < len(w) and w[j] == HAL:
                i = j+1
                continue
            if j < len(w) and w[j] in M:
                out.append([cons, M[w[j]]])
                i = j+1
            else:
                out.append([cons, "a?"])
                i = j
            cons = []
        elif c in V:
            out.append([cons, V[c]])
            cons = []
            i += 1
        elif c in (ANU, CHB):
            if out:
                if out[-1][1] == "a?":
                    out[-1][1] = "a"
                if c == ANU:
                    cons = cons+["न"]
            i += 1
        else:
            i += 1
    if cons:
        out.append([cons, None])
    # schwa deletion: final, and V C(a?) C V
    n = len(out)
    for k in range(n-1, -1, -1):
        if out[k][1] == "a?":
            if k == n-1 and n > 1 and len(out[k][0]) < 2:
                out[k][1] = None
            elif 0 < k < n-1 and out[k-1][1] and out[k+1][1] not in (None, "a?") and len(out[k][0]) == 1 and len(out[k+1][0]) == 1:
                out[k][1] = None
            else:
                out[k][1] = "a"
    return out


def phones(word):
    """[(viseme, acoustic class, relative duration)]; class in S(ilence/stop) F(ricative) N(asal/sonorant) V(owel)."""
    r = []
    for cons, v in syllables(word):
        for c in cons:
            if c in LAB:
                r.append(("rest", "N" if c == "म" else "S", .7))
            elif c in LDN:
                r.append(("f", "N", .5))
            elif c in FRIC:
                r.append(("e1", "F", .75))
            elif c in NAS or c in SON:
                r.append(("a1", "N", .5))
            else:
                r.append(("a1", "S", .55))
        if v == "ri":
            r += [("a1", "N", .4), ("e1", "V", .7)]
        elif v:
            m, d = VIS_V[v]
            r.append((m, "V", d))
    return r or [("a1", "V", 1.0)]
