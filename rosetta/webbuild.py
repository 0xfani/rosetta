"""Copy thumbnails + charts into web/ so the demo is a self-contained static site."""
import json, shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "docs"
IMG = WEB / "img"


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    data = json.loads((WEB / "demo.json").read_text())
    src = ROOT / "data" / "val2017"
    n = 0
    for item in data["items"]:
        s, d = src / item["img"], IMG / item["img"]
        if not d.exists():
            im = Image.open(s).convert("RGB")
            im.thumbnail((320, 320), Image.LANCZOS)
            im.save(d, quality=82, optimize=True)
            n += 1
    print(f"thumbs written: {n}, total: {len(list(IMG.glob('*.jpg')))}")


if __name__ == "__main__":
    main()
