# MagicGarment: fine-tuning a single-image 3D garment model

One photo of a garment in, a 3D garment out, and from it the volume ratios Silhouette uses.

The model is Tencent's **Hunyuan3D-2.1** shape generator (a 3.3B-parameter flow-matching DiT over a point-cloud
VAE, conditioned on DINOv2 image features). Out of the box it makes solid objects and does poorly on thin, open
garments. This project fine-tunes it with LoRA on **MagicGarment** (arXiv 2610.19623: 1,518 standalone 3D garments
in 17 types, with multi-view renders), the benchmark whose paper shows that adapting Hunyuan3D to garments cuts the
error a lot. The paper's code and weights aren't released, so this is our own implementation of that recipe.

## The pipeline

| step | code | where it runs |
|---|---|---|
| download the four zips training uses, unpack only the files needed (password from stdin) | `slurm/setup.sh data`, `mg/unpack.py` | login node |
| check the file layout | `mg/inspect_data.py`, `mg/layout.py` | login node |
| meshes → thin closed shells, surface samples, ground-truth points, cut-out views, shape measures, split | `mg/prepare.py`, `mg/geometry.py`, `mg/shape_profile.py` | CPU array job |
| shells → Hunyuan3D VAE latents (8 draws each) + the VAE's own error ceiling | `mg/encode_latents.py` | 1 GPU |
| zero-shot baseline on the test split | `mg/infer.py` + `mg/evaluate.py` | 4 GPUs |
| LoRA fine-tuning (flow matching, DDP, gradient checkpointing, resumable) | `mg/train.py`, `mg/hy3d.py` | 4 GPUs |
| fine-tuned model on the test split, compared with zero-shot | `mg/infer.py`, `mg/evaluate.py --compare` | 4 GPUs |
| one photo → mesh + volume for Silhouette | `mg/infer.py --image` | 1 GPU |

Everything is driven from the Mac with `scripts/rutgers.py` (one SSH login, then each step is one command).
The steps, in order, are in [docs/RUN.md](docs/RUN.md). How the volume number relates to Silhouette's is in
[docs/SILHOUETTE.md](docs/SILHOUETTE.md).

## What gets measured

On the held-out test garments (10%, stratified by type; the paper's split isn't public), each from one rendered
view: Chamfer distance (L1, L2) and F-score at 0.01/0.02/0.05 in the unit cube, both as generated and after the
best axis rotation + ICP, plus the error of the volume, hem, length and width-curve ratios. The comparison that
counts is zero-shot vs fine-tuned on the same split with the same code; the paper's own numbers use a scale and
split we can't reproduce exactly. `encode_latents --check` gives the floor no fine-tuned DiT can beat: the error of
the frozen VAE alone.

## Licences

* **MagicGarment**: research licence, non-commercial, no redistribution of the data or anything modified from it,
  one site's copies only. Getting the password through the authors' form is agreeing to it. So: the data stays
  in one place on the cluster, `.gitignore` keeps `data/` and generated test meshes out of git, and `fetch` never
  copies data back.
* **Hunyuan3D-2.1**: Tencent Hunyuan 3D 2.1 Community Licence. Downloading and using the weights is accepting it.
  It doesn't cover the EU, UK or South Korea, and needs a separate licence above 1M monthly users. Fine-tuned
  adapters are "model derivatives" under it.
* **This code**: yours.
