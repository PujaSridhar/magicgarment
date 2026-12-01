# Running it, in order

Everything runs from Terminal on your Mac, inside the `magicgarment` folder. `scripts/rutgers.py` logs in to
the cluster once (your password and Duo, in your own terminal) and reuses that connection for every later
command, for 8 hours. If a command says the connection is down, run `connect` again.

Each batch ends with something to send back, so the next batch can be adjusted to what the cluster showed.

## Before batch 1 (one time, in a browser)

Request the MagicGarment extraction password with the form linked from the dataset's GitHub README. Sending that
form is you agreeing to its research licence: non-commercial use, no redistribution of the data or anything
made from it, copies kept at one site. Batch 1 also downloads Hunyuan3D-2.1's weights, which is accepting the
Tencent Hunyuan 3D 2.1 Community Licence.

## Batch 1: set up, download, look at the data

```
cd ~/Downloads && tar xzf magicgarment.tar.gz && cd magicgarment
export RUTGERS_NETID=YOUR_NETID
python3 scripts/rutgers.py connect
python3 scripts/rutgers.py push
python3 scripts/rutgers.py setup env
python3 scripts/rutgers.py weights
python3 scripts/rutgers.py check
python3 scripts/rutgers.py data
python3 scripts/rutgers.py tail logs/data-download.log
python3 scripts/rutgers.py inspect
```

1. Unpacks the code (adjust the path if the download went somewhere else), or `git clone` the repo.
2. Tells the script your NetID. Put this line in `~/.zshrc` to skip it next time.
3. Logs in: password and Duo, once.
4. Copies the code to `/common/users/YOUR_NETID/magicgarment` (never `data/`, `photos/`, results or models).
5. Builds the Python environment on the login node and checks the GPU build of torch (about 10 minutes).
6. Downloads the Hunyuan3D-2.1 shape model and DINOv2 into the cluster cache (several GB).
7. Shows what is in place and how much disk space is free there.
8. Starts the download in the background. The dataset's Drive folder holds about 188 GB; this fetches only the four
   zips training uses (cameras, masks, RGB views, meshes: about 49 GB) and stops early if space runs short.
9. Shows how the download is going. Repeat until the log ends with `download finished`. If it stops with a Google
   Drive quota error, wait an hour and run step 8 again; it resumes where it stopped.
10. Lists what is inside each zip (no password needed, nothing unpacked). **Send me this output.** From it I pick
    the files to unpack, so the meshes and views fit on the disk, and give you the unpack command.

## Batch 1b: unpack

```
git pull
python3 scripts/rutgers.py push
python3 scripts/rutgers.py unpack --delete-archives --include '*.obj' --include 'RGB/*' --include 'Mask/*' --include 'cameras/*'
python3 scripts/rutgers.py tail logs/unpack.log
python3 scripts/rutgers.py inspect
```

1. Gets the faster unpacker.
2. Copies it to the cluster.
3. Asks for the extraction password here, checks it on the cluster before writing anything, then unpacks in the
   background: the meshes (.obj only, no textures), the photos, the masks and the cameras, about 146 GB, deleting
   each zip once it is unpacked. Your Mac can sleep after this step.
4. Repeat until the log ends with `unpack finished`.
5. Counts garments, types, views and masks. **Send me this output.**

## Batch 2: prepare, encode, zero-shot baseline

```
python3 scripts/rutgers.py submit prepare
python3 scripts/rutgers.py status
python3 scripts/rutgers.py submit encode
python3 scripts/rutgers.py wait ENCODE_JOB
python3 scripts/rutgers.py submit zeroshot
python3 scripts/rutgers.py wait ZEROSHOT_JOB
python3 scripts/rutgers.py fetch
```

1. Turns every garment into a thin closed shell, ground-truth points, cut-out views, shape measures and the
   train/val/test split (16 CPU jobs, then one that writes the split). If Slurm rejects a job with no GPU, add
   `--gpu a100:1`.
2. Repeat until no prepare jobs are left.
3. Encodes every shell with Hunyuan's VAE (8 random draws each), then scores the VAE alone on 40 test garments:
   the best any fine-tuned model can do.
4. Use the job number from step 3.
5. Runs the untouched model on every test garment and scores it.
6. Use the job number from step 5.
7. Copies the scores to `results/` on the Mac. **Send me `results/vae_ceiling.json` and
   `results/zeroshot/summary.md`.**

## Batch 3: train

```
python3 scripts/rutgers.py submit pilot
python3 scripts/rutgers.py wait PILOT_JOB
python3 scripts/rutgers.py fetch
python3 scripts/rutgers.py submit main
python3 scripts/rutgers.py wait MAIN_JOB
python3 scripts/rutgers.py fetch --adapters
```

1. A short run (600 steps, rank-32 adapters on attention) that checks memory, speed and that the loss falls,
   then scores the result.
2. Use the job number from step 1.
3. **Send me `results/comparison.md` and `runs/lora_pilot/metrics.jsonl`.** I'll adjust the main run from them.
4. The main run: 8,000 steps, rank-64 adapters on attention and MLP, validation every 500 steps, resumable. If
   it hits the time limit, submit it again and it picks up from its last checkpoint.
5. Use the job number from step 4.
6. Brings back the scores, the training curves and the best adapter (`runs/lora_main/adapter_best.pt`).
   `results/comparison.md` is the zero-shot vs fine-tuned table.

## Other commands

* `python3 scripts/rutgers.py logs JOB` shows a job's log; `cancel JOB` stops it; `gpus` lists the GPU nodes.
* `python3 scripts/rutgers.py submit zeroshot --limit 20` runs any step on 20 garments as a quick test.
* `python3 scripts/rutgers.py --dry-run submit main` prints what would run without connecting.

## Your own photos (stays on your Mac)

Your photos never go to the cluster or into git; `photos/` and image files are ignored by both. To get a 3D
volume from one, on a Mac with enough memory, after `setup` there (see `slurm/setup.sh` for the packages):

```
python3 -m mg.infer --adapter runs/lora_main/adapter_best.pt --out results/mine --image photos/skirt.jpg --kind bottom --remove-bg
```

It writes `results/mine/skirt_measures.json` with `volume`. Running the model on Apple's GPU is untested; if it
fails, say so and we'll pick another way. How this number maps onto Silhouette's volume is in `SILHOUETTE.md`.
