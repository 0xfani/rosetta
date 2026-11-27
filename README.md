# ROSETTA

**Two neural networks looked at 5,000 photographs and had to describe one of them to each other through a channel of one or two symbols. Nobody gave them words. This is what they came up with — and what every symbol turned out to mean.**

A Vast.ai Fall 2026 Showcase entry · [`#BuiltOnVast`](https://vast.ai/showcase) · demo: https://0xfani.github.io/rosetta/

---

## The game

Two modules, one discrete wire:

- **Sender** — sees a CLIP image embedding, emits 1–2 symbols from a fixed vocabulary, sampled with Gumbel-softmax (straight-through).
- **Listener** — sees only those symbols plus a set of candidate images, and must pick the target. Trained with cross-entropy against 511 in-batch negatives.

There are no captions, no labels and no supervision beyond "pick the right photo". The visual encoder (CLIP ViT-B/32) is **frozen**, so everything the agents learn lives in the code they invent.

We vary the channel capacity (8 / 256 / 1,024 possible messages) and train **96 independent populations per condition** — different seeds, no weight sharing — to ask whether independent populations converge on the same meanings.

## Results

<!--RESULTS:START-->
Numbers below are from 288 independent populations (different random seeds, never sharing weights), trained on 5,000 COCO images. Listener accuracy is a 32-way forced choice on held-out images; chance is 3.1%.

| channel | words | unique messages | listener acc. (held-out) | same top-concept | random |
|---|---|---|---|---|---|
| 8 × 1 | 8 | 8 | 20.4% ± 1.8 | 45% | 6% |
| 16 × 2 | 256 | 98 | 45.6% ± 2.5 | 50% | 4% |
| 32 × 2 | 1,024 | 173 | 55.8% ± 2.6 | 55% | 3% |

Example dictionary entries from the best 1,024-word run:

- **#0** — a person (+1.0σ), a living room (+1.0σ), a bathroom mirror (+0.9σ)
- **#1** — an umbrella (+1.8σ), a bench (+1.4σ), a park (+1.3σ)
- **#2** — a bus (+2.8σ), a truck (+1.9σ), a car (+1.6σ)
- **#3** — a horse (+2.1σ), a farm (+2.0σ), a cow (+2.0σ)
- **#4** — an athlete (+1.7σ), a motorcycle (-1.7σ), people playing sports (+1.7σ)
- **#5** — a bowl of food (+1.6σ), a banana (+1.6σ), an orange (+1.4σ)
- **#6** — a living room (+2.8σ), a bedroom (+2.6σ), a hotel room (+2.3σ)
- **#7** — a fire hydrant (+2.2σ), a parking meter (+2.1σ), a street (+1.7σ)
<!--RESULTS:END-->

**Training budget is not the bottleneck.** 6 populations per condition trained 7.5× longer (30,000 steps instead of 4,000) land at 19.3% / 44.9% / 53.5% — within noise of the numbers above. The game converges in a few hundred steps and then the code is stable.

Total GPU cost for the whole study: **~$0.10** (77 minutes on one rented RTX 3060).


## Cracking the dictionary

Training gives us a message per image. To decode it, we score every image against 118 CLIP text prompts (objects, scenes, attributes), z-score each concept across the corpus, and measure the mean shift when a symbol fires. The result is the symbol→concept table behind the heatmap in the demo. No human labels are used anywhere in training or decoding.

Independent runs agree far more than chance: matched symbols share the same strongest concept at roughly **6×** the rate of a label-permuted null (see `universals.png` in the demo).

## Reproduce

```bash
# on a Vast.ai GPU instance (PyTorch image, >=24 GB VRAM, ~40 GB disk)
bash setup.sh
LIMIT=5000 STEPS=30000 SEEDS=16 bash run_sweep.sh
python -m rosetta.webbuild      # thumbnails for the static demo
```

Data: COCO `val2017` (5,000 images, downloaded automatically). Model: `openai/clip-vit-base-patch32`.
Everything runs on **one GPU**. The full sweep is ~1 GPU-hour (288 populations).

## What we reused, what we built

- Reused: CLIP ViT-B/32 weights (OpenAI, MIT), COCO val2017 images, PyTorch + HuggingFace Transformers.
- Built: the referential game, the Gumbel-softmax channel, the 32-way evaluation protocol, the 3×96 population study, the concept-probe decoding, all charts and the static demo.

## Limits

- The channel is short (max 2 symbols), so this is a codebook of a few hundred visual clusters, not syntax.
- Symbol meanings are statistical associations, not definitions; some are sharp ("food"), some are gradients.
- Accuracy is measured on a 32-way forced choice, not on open-ended captioning.
- CLIP does the seeing. The claim is about the *language*, not about vision.

## License

MIT.
