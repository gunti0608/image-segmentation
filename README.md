# Cutout training and occlusion tolerance in five-class segmentation

Nikhil Sagar Gunti (23088216), Research Methods in Data Science, image segmentation project.

## Question

Does training with occlusion make a segmentation network more tolerant of hidden object parts? I compare three cutout probabilities under one documented supervision rule and score every trained model on the same test images, clean and with seeded occluders at three severities.

The network labels each pixel as background (0), person (1), car (2), chair (3) or clock (4).

## Arms

| Arm | Cutout probability | What changes |
|---|---|---|
| p0.0 | 0.0 | baseline, no patches |
| p0.5 | 0.5 | half of the training crops receive the patches |
| p1.0 | 1.0 | every training crop receives the patches |

Held fixed for all arms: MNASNet 1.0 encoder with ImageNet weights and a DeepLabV3+ style decoder (ASPP at stride 16 with rates 3, 6 and 9, one stride 4 skip), SGD with momentum 0.9 and weight decay 5e-4, cosine annealing over two cycles (one warm restart), stepped per update, with each parameter group falling to 1% of its own starting rate, cross-entropy with class weights from training pixels (inverse square root of frequency, clipped), the number of updates, the batches and crops within a seed, and the evaluation. Seeds 2201, 2202 and 2203 for every arm. Patch side, number of patches and fill colour are in the config; the side is derived from the training object sizes in section 5 of the notebook.

Supervision rule: pixels under a cutout patch keep their true labels. The notebook explains why.

## Data placement

Put these next to the notebook or in `/content` on Colab:

* `RMDS_segmentation_dataset_semA_2026.zip` (or the extracted folder holding `annotations.json` and `images/`)
* `Gemini-images.zip`, or the `gemini/` folder with the ten images (`prompts.txt` and `provenance.txt` in that folder say what each image shows and where the files came from)

If the dataset is missing on Colab, the data cell in section 2 opens an upload prompt; the Gemini upload is asked for at the same time so that a long run never waits at the end. Outside Colab the notebook stops with a message saying what to place where.

## Colab steps

1. Open `Nikhil-cutout-occlusion.ipynb` in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload the two zip files to `/content` (or wait for the prompt).
3. Leave `START_CLEAN = True` in the first code cell and use Runtime, Run all.
4. Read the timing pilot line in section 8a. If the projected total is far above 120 minutes, lower `train.epochs` in the config cell and run all again.
5. When the last cell finishes, keep the downloaded `sn_evidence.zip` and save the executed notebook (File, Download, .ipynb). Do this at once, because an idle runtime loses `/content`.

If the session disconnects, set `START_CLEAN = False` and Run all again: every stage whose config and split hash match the ledger is read from disk.

## Run order

| Section | What it does |
|---|---|
| 1 | config table with environment overrides, stage ledger, evidence folders |
| 2 | finds the dataset and the Gemini images |
| 3 | builds five-class label maps from polygons and both RLE formats, overlap rule, decoding check figure |
| 4 | colour moment duplicate screen, greedy seeded 70/15/15 split, split table and manifest |
| 5 | exploration of the training split: object size against the patch, fragmented instances, co-occurrence, loss class weights |
| 6 | occlusion generator, supervision rule, preview |
| 7 | input pipeline, network, loss |
| 8 | scoring functions, training function, selection rule |
| 8a | timing pilot and the nine training runs, learning curves |
| 9 | selection on validation, then the test split once per run at four conditions |
| 10 | paired image bootstrap with the decision rule (interval below zero, a minimum effect of 1 point, clean cost within tolerance), clean and occluded prediction sheets |
| 11 | DPT-Large (ADE20K) comparator on the same test split |
| 12 | `segment_image` for any new image, Gemini predictions |
| 13 | evidence zip |

## Runtime

The full run used a Colab Tesla T4 GPU. The timing pilot measured 0.088 s per update and 2.6 s per validation pass and projected about 50 minutes in total (48 for training, 2 for test scoring), below the 60 to 120 minute window, so the 40 epochs were kept. The nine training runs took 53.2 minutes in the session (5.8 to 6.1 minutes each), and the test scoring, comparator, Gemini predictions and evidence zip followed in the same session.

## What the run writes

`sn_evidence/` (zipped to `sn_evidence.zip`): `config.json`, `environment.json`, `ledger.json`, `derived_settings.json`, `timing_pilot.json`, `selection.json`, `selected_model.pt`, `comparator_test_confusion.npz` (per-image 5x5 confusion counts of the comparator, clean and at the middle severity), `tables/` (decoded instance table, closest duplicate pairs, split manifest, split table, exploration table, run table, test tables per run, clean and drop summaries per arm, occluder coverage, bootstrap decision, comparator, Gemini class shares), `runs/` (history per run, per-image 5x5 confusion counts for validation at the kept epoch and for test at every condition, as npz), `figures/`, and `new_images/` (label maps and overlays). Checkpoints of all nine runs and the cached label maps stay in `sn_work/` and are not zipped.

## Segmenting a new image

After the notebook has run (or after loading `selected_model.pt` into `MnasDeepLabPlus`), call

```python
label_map = segment_image("my_photo.jpg")
```

It returns a label map at the photograph's original size with values 0 to 4 and writes `my_photo_label.png` and `my_photo_overlay.png` into `sn_evidence/new_images/`.

## Reproducibility

The split seed (2290), the training seeds, the occluder seed and the bootstrap seed are in the config, and the config hash together with the split hash keys the ledger. Within a seed, the three arms receive identical batches, scales, crops and flips because cutout draws come from a separate generator. GPU kernels are not bit-for-bit deterministic, so a rerun can differ slightly in the last digits.
