# Image and video models: licences and fit (checked 2026-12-06)

What LocalMesh's media services run, and the candidates looked at, for a GPU node with one 24 GB RTX 4090
shared with the chat model through the GPU governor). Personal and small-business use; nothing here excludes
the EU.

| Model | Use | Licence | Memory | Verdict |
|---|---|---|---|---|
| **FLUX.2 [klein] 4B** (base) | images, editing, references | Apache 2.0 (the 9B sibling is non-commercial) | ~13 GB, less in FP8 | **In use**: the image worker LocalMesh was tested with runs `black-forest-labs/FLUX.2-klein-base-4B`. Nothing to change. |
| **Z-Image Turbo** (Tongyi-MAI, 6B) | images, photorealism, text in images, 8 steps | Apache 2.0 | ~13.5-16 GB BF16, 6-8 GB FP8 | Optional second image model: worth a side-by-side test on the same prompts before adopting it. Fits in the image turn. |
| **Wan 2.2 TI2V-5B** | video, text and image to video | Apache 2.0 | 12 GB loaded, ~15 GB peak at 832x1056 / 3 s | **In use** for video and character loops (image-to-video fixed on 2026-12-06: it doubled its memory). |
| **LTX-2.x** (Lightricks) | video with audio | LTX-2 Community License (2026-01-05): free under USD 10M yearly revenue, worldwide, local use allowed; outputs published must say they are machine-generated; derivatives under the same licence | 32 GB FP8 minimum per Lightricks, 80 GB recommended | **Not now**: does not fit a 24 GB card without heavy quantization, and the licence adds duties Apache 2.0 does not. Revisit with a bigger card. |

Sources: the model cards and licence texts on Hugging Face and GitHub (Tongyi-MAI/Z-Image, black-forest-labs/FLUX.2-klein-4B,
Lightricks/LTX-2 `LICENSE-2`), Black Forest Labs' FLUX.2 [klein] announcement, Lightricks' open video models guide.
Memory figures for that GPU node are measured; the others are the vendors' figures.
