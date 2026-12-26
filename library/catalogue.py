"""One picture showing every place and camera angle in the library -> library/catalogue.jpg"""
import os, sys
import cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio import library

T, G, L = (132, 235), 6, 34
COLS = 18


def main():
    P = library.places()
    f = lambda s, b=False: ImageFont.truetype(os.path.join(library.ROOT, "assets", "fonts", "Mukta-ExtraBold.ttf" if b else "Mukta-Medium.ttf"), s, layout_engine=ImageFont.Layout.RAQM)
    order = sorted(P, key=lambda k: (P[k]["kind"] == "set", "object" in P[k].get("tags", []), list(P).index(k)))
    rows, x = [[]], 0
    for k in order:
        n = len(P[k]["views"])
        if x+n > COLS:
            rows.append([])
            x = 0
        rows[-1].append(k)
        x += n
    W, H = COLS*(T[0]+G)+G, len(rows)*(T[1]+L+G)+92
    im = Image.new("RGB", (W, H), (18, 16, 14))
    d = ImageDraw.Draw(im)
    total = sum(len(p["views"]) for p in P.values())
    d.text((G+4, 14), f"दृश्य संग्रह: {len(P)} स्थान, {total} कैमरा कोण", font=f(44, True), fill=(255, 205, 64))
    y = 92
    for r in rows:
        x = G
        for k in r:
            w = len(P[k]["views"])*(T[0]+G)-G
            s = 17
            while f(s).getlength(P[k]["name"]) > w and s > 9:
                s -= 1
            d.text((x, y), P[k]["name"], font=f(s), fill=(240, 232, 214))
            for v in P[k]["views"]:
                a = cv2.imread(os.path.join(library.PLATES, f"{k}.{v}.webp"))
                a = cv2.resize(a, T, interpolation=cv2.INTER_AREA)[..., ::-1]
                im.paste(Image.fromarray(a), (x, y+L-6))
                d.text((x+4, y+L-8), v, font=f(15, True), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
                x += T[0]+G
        y += T[1]+L+G
    im.save(os.path.join(library.ROOT, "library", "catalogue.jpg"), quality=86)
    print(f"{len(P)} places, {total} views")


if __name__ == "__main__":
    main()
