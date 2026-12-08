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

## Results

Test split, 153 garments, one rendered view each; Chamfer ×1000 in the unit cube. Fine-tuned = LoRA rank 64 on
the DiT's attention and MLP layers, 8,000 steps at effective batch 16 on 4 GPUs (about 6 hours on RTX PRO 5000s).

| | zero-shot | fine-tuned | frozen VAE alone (floor) |
|---|---|---|---|
| Chamfer L1, aligned | 13.48 | **11.90** | 8.25 |
| F-score@0.01, aligned | 0.579 | **0.595** | 0.841 |
| F-score@0.02, aligned | 0.798 | **0.837** | 0.994 |
| Chamfer L1, as generated | 29.53 | **15.83** | |
| F-score@0.01, as generated | 0.330 | **0.505** | |
| width-curve error (the garment's profile) | 0.226 | **0.103** | |
| volume ratio error, mean | 0.345 | **0.120** | |
| volume ratio error, median | **0.043** | 0.050 | |

The floor is measured on 40 test garments (cheongsams, hanfu, long skirts, long trousers). What fine-tuning buys
is the garment's proportions and placement: the profile error halves, garments come out in the right pose and
scale without alignment, and the wild volume misses go away. Typical volume error doesn't improve, and fine
surface detail moves little; the biggest gains are on the types the base model handles worst (short skirts
0.35 → 0.47, short trousers 0.44 → 0.59 F-score@0.01), while hoodies and long dresses lose a little.
A 600-step pilot already got most of the profile gain but lost fine detail; the long run recovered it.

### Error bars (for the paper)

The table above is one training run. Two more runs that differ only in the training seed, and a paired test on
the same 153 garments, turn it into numbers with error bars:

    python3 scripts/rutgers.py submit main_s1      # train_main.yaml with seed 1, then the test set
    python3 scripts/rutgers.py submit main_s2      # seed 2
    python3 scripts/rutgers.py fetch
    python -m mg.evaluate --compare results/zeroshot results/lora_main results/lora_main_s1 results/lora_main_s2 --bootstrap
    python -m mg.evaluate --seeds results/lora_main results/lora_main_s1 results/lora_main_s2

`--bootstrap` writes `results/significance.md`: each run against the first, with 95% bootstrap intervals on each
mean and on the per-garment difference, a paired sign-flip p-value and the share of garments that improve
(`mg/stats.py`, numpy only, fixed seed). `--seeds` writes `results/seeds.md`: mean ± std over the three runs.
Both run on the Mac from the fetched `metrics.json` files; nothing from the dataset is needed.

## Licences

* **MagicGarment**: research licence, non-commercial, no redistribution of the data or anything modified from it,
  one site's copies only. Getting the password through the authors' form is agreeing to it. So: the data stays
  in one place on the cluster, `.gitignore` keeps `data/` and generated test meshes out of git, and `fetch` never
  copies data back.
* **Hunyuan3D-2.1**: Tencent Hunyuan 3D 2.1 Community Licence. Downloading and using the weights is accepting it.
  It doesn't cover the EU, UK or South Korea, and needs a separate licence above 1M monthly users. Fine-tuned
  adapters are "model derivatives" under it.
* **This code**: yours.
