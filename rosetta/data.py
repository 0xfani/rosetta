"""Data: COCO val2017 images -> CLIP features (cached)."""
import os, json, zipfile, urllib.request, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

ROOT = Path(os.environ.get("ROSETTA_DATA", Path(__file__).resolve().parent.parent / "data"))
IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"


def _download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    print(f"[data] downloading {url}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("content-length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done % (50 << 20) < (1 << 20):
                print(f"[data]   {done/1e6:.0f}/{total/1e6:.0f} MB", flush=True)
    tmp.rename(dest)
    return dest


def ensure_coco() -> Path:
    img_dir = ROOT / "val2017"
    if img_dir.exists() and len(list(img_dir.glob("*.jpg"))) > 1000:
        return img_dir
    z = _download(IMAGES_URL, ROOT / "val2017.zip")
    print("[data] unzipping", flush=True)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(ROOT)
    return img_dir


class ImageList(Dataset):
    """Returns (index, PIL image) for the first `limit` COCO images (sorted)."""

    def __init__(self, img_dir: Path, limit: int | None = None, transform=None):
        self.paths = sorted(img_dir.glob("*.jpg"))
        if limit:
            self.paths = self.paths[:limit]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return i, img


@torch.no_grad()
def extract_features(limit=None, batch=128, device="cuda", model_name="openai/clip-vit-base-patch32"):
    """Cache CLIP image embeddings as float16 numpy + list of paths."""
    ensure_coco()
    cache = ROOT / f"feats_{Path(model_name).name}_{limit or 'all'}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["feats"].astype(np.float32), list(z["paths"])
    from transformers import CLIPVisionModelWithProjection
    from torchvision import transforms

    proc_tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    ds = ImageList(ROOT / "val2017", limit=limit, transform=proc_tf)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=0)
    model = CLIPVisionModelWithProjection.from_pretrained(model_name).to(device).eval()

    feats, paths = [], []
    for step, (idx, imgs) in enumerate(dl):
        with torch.no_grad():
            f = model(pixel_values=imgs.to(device)).image_embeds
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.half().cpu().numpy())
        paths += [str(ds.paths[i]) for i in idx]
        if step % 5 == 0:
            print(f"[data] feats {step*batch}/{len(ds)}", flush=True)
    feats = np.concatenate(feats).astype(np.float32)
    np.savez(cache, feats=feats, paths=np.array(paths))
    return feats, paths


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=512)
    a = ap.parse_args()
    f, p = extract_features(limit=a.limit)
    print("features", f.shape, "paths", len(p))
