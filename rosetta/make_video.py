"""Build the 36s showcase video from the charts + demo images.

usage: python -m rosetta.make_video  (writes docs/rosetta.mp4)
"""
import json, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
W, H = 1280, 720
FPS = 30
BG = (10, 10, 11)
FG = (236, 234, 230)
DIM = (141, 138, 132)
HOT = (255, 93, 143)
COOL = (142, 202, 230)

FONTS = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
MONO = ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]


def font(size, bold=True, mono=False):
    for p in (MONO if mono else FONTS):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def text(d, xy, s, size=32, fill=FG, bold=True, mono=False, anchor="la"):
    d.text(xy, s, font=font(size, bold, mono), fill=fill, anchor=anchor)


def slide_title(n_runs):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    text(d, (72, 210), "Two AIs invented", 74)
    text(d, (72, 292), "a language for images.", 74)
    text(d, (72, 386), "We cracked it.", 74, HOT)
    text(d, (76, 500), f"{n_runs} populations · 3 channel sizes · 1 GPU · no labels", 22, DIM, mono=True)
    return im


def slide_grid():
    data = json.loads((DOCS / "demo.json").read_text())
    items = data["items"]
    # prefer images whose message is shared, so the grid looks like a language
    from collections import Counter
    cnt = Counter(tuple(i["msg"]) for i in items)
    items = sorted(items, key=lambda i: -cnt[tuple(i["msg"])])[:12]
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    text(d, (72, 54), "same message → same kind of photo", 34)
    text(d, (72, 100), "sender emits 1–2 symbols, listener finds the photo", 20, DIM, mono=True)
    cw = (W - 72 * 2 - 5 * 12) // 6
    for k, it in enumerate(items):
        x = 72 + (k % 6) * (cw + 12); y = 160 + (k // 6) * (cw + 44)
        try:
            t = Image.open(DOCS / "img" / it["img"]).convert("RGB").resize((cw, cw))
        except Exception:
            continue
        im.paste(t, (x, y))
        chip = " ".join(f"#{s}" for s in it["msg"])
        d.rounded_rectangle([x, y + cw - 30, x + 92, y + cw - 6], 6, fill=(0, 0, 0))
        text(d, (x + 8, y + cw - 27), chip, 15, COOL, mono=True)
    return im


def slide_image(path, title, sub=None):
    """Chart slides: fill the frame with the chart itself (it carries its own title)."""
    im = Image.new("RGB", (W, H), BG)
    src = Image.open(path).convert("RGB")
    src = src.resize((W, int(src.height * W / src.width)), Image.LANCZOS)
    im.paste(src, (0, (H - src.height) // 2 if src.height < H else 0))
    d = ImageDraw.Draw(im)
    if sub:
        text(d, (28, H - 34), sub, 16, DIM, mono=True)
    return im


def slide_dictionary(res):
    """Readable dictionary cards instead of the dense heatmap."""
    best = max(res["runs"], key=lambda k: res["runs"][k]["meta"]["val_acc"])
    r = res["runs"][best]
    used = [(i, u) for i, u in enumerate(r["usage"]) if u > 0.01]
    used.sort(key=lambda x: -x[1])
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    text(d, (64, 44), "The Rosetta stone", 36)
    text(d, (64, 92), "what each invented word means (z-score shift, 118 concept probes)", 17, DIM, mono=True)
    y = 150
    for i, u in used[:9]:
        tops = r["tops"][i][:3]
        d.rounded_rectangle([64, y, 150, y + 40], 8, fill=(22, 22, 25), outline=(43, 43, 48))
        text(d, (76, y + 9), f"#{i}", 22, COOL, mono=True)
        text(d, (172, y + 8), "   ".join(f"{t['concept']} {t['effect']:+.1f}σ" for t in tops), 22, FG, mono=True)
        y += 62
    return im


def slide_end(summary, n_runs):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    text(d, (72, 150), "They never shared a word.", 52)
    text(d, (72, 220), "And still agreed on what things mean.", 52, HOT)
    y = 340
    for line, val in [("matched words, same top concept", f"{summary['top1_agree']*100:.0f}%  (chance {summary['top1_random']*100:.0f}%)"),
                      ("held-out listener accuracy", f"{summary['val_acc_mean']*100:.1f}%  (chance 3.1%)"),
                      ("independent populations", f"{n_runs}")]:
        text(d, (76, y), line, 22, DIM, mono=True); text(d, (760, y), val, 22, FG, mono=True); y += 44
    text(d, (76, 552), "demo   0xfani.github.io/rosetta", 22, COOL, mono=True)
    text(d, (76, 584), "code   github.com/0xfani/rosetta", 22, FG, mono=True)
    text(d, (76, 622), "#BuiltOnVast  @vast_ai", 20, DIM, mono=True)
    return im


def zoom(im, t, z0=1.0, z1=1.06):
    z = z0 + (z1 - z0) * t
    w, h = int(W / z), int(H / z)
    x = int((W - w) * (0.5 - 0.15 * t)); y = int((H - h) * 0.5)
    return im.crop((x, y, x + w, y + h)).resize((W, H), Image.LANCZOS)


def main():
    res = json.loads((DOCS / "results.json").read_text())
    g = res["groups"]["v32l2"]
    n_runs = sum(v["runs"] for v in res["groups"].values())
    slides = [
        (slide_title(n_runs), 4.0),
        (slide_grid(), 6.5),
        (slide_image(DOCS / "accuracy.png", "", "held-out 32-way accuracy · chance 3.1%"), 6.5),
        (slide_dictionary(res), 7.0),
        (slide_end(g, n_runs), 6.0),
    ]
    frames = []
    for idx, (img, dur) in enumerate(slides):
        n = int(dur * FPS)
        for k in range(n):
            frames.append(zoom(img, k / max(1, n - 1)))
        # crossfade into next
        if idx + 1 < len(slides):
            nxt = slides[idx + 1][0]
            for k in range(int(0.5 * FPS)):
                a = k / (0.5 * FPS)
                frames.append(Image.blend(frames[-1], nxt, a))
    out = DOCS / "rosetta.mp4"
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in frames:
        p.stdin.write(np.asarray(f, dtype=np.uint8).tobytes())
    p.stdin.close(); p.wait()
    print(f"wrote {out}  frames={len(frames)}  {len(frames)/FPS:.1f}s")


if __name__ == "__main__":
    main()
