# tiny ghosts :ghost:

> **v2 preprocessing pipeline (new, Dec 2026):** fast, fully local image
> statistics + SQLite storage + configurable four-category pre-classification
> (`null` / `dark` / `twilight` / `daylight`) in the [`tgpre`](tgpre/) package.
> See [Quickstart](#quickstart-v2) below, [docs/legacy-audit.md](docs/legacy-audit.md)
> for how it differs from v1, and [docs/performance.md](docs/performance.md)
> for benchmarks.  The complete v1 implementation is preserved on the
> **`legacy-v1`** branch; the scripts under `pre/`, `gpt/`, `llava/`, `dsk/`,
> `post/` below are the v1 pipeline.

The American West is known for its deserts and canyons, but is also rich in biodiversity. 
Its inhabitants include fireflies. :bug::sparkles:

Western firefly populations are small and sparse.
Little is known about them. 
They often reside in remote areas (springs, arroyos, etc.) where access is limited, making their study and monitoring cumbersome.

In 2023, Cheryl Mollohan and Ron Day pioneered the use of low-light trail cameras to monitor firefly populations in Arizona over several weeks. 
Trail cameras capture flashes surprisingly well but produce thousands of pictures which then need to be classified (flash/no flash). 

## Purpose
`tiny-ghosts` is a project for automated detection of firefly flashes in trail cameras images using computer vision.
In this context, finding which pictures show firefly flashes is not an easy task.
The pictures have low contrast, show a complex background, with uneven and changing illumination (moon, lightning), and various kinds of hotspots and artifacts (headlights).

![typical trail camera picture showing two firefly flashes in the center](jpg/flash/DSCF0304.JPG)

## Pipeline

### organize and classify pictures
- `pre/organize_pictures.py`: appends date+time to picture filename and organizes by date folders
- `pre/calculate_image_stats.py`: calculate max, average, and std or pixel brightness of all pictures in root folder
- `pre/organize_pictures_from_imstats.py`: sorts pictures into 4 categories: null, days, dusk, dark

`null/` is for pictures with max pixel intensity below a threshold (usually 50); these pictures don't have any bright spot and hence no firefly. It can be up to 50% of the set. 
`days/` is for pictures in color; they are bright and flashes are hard to see, even by eye
`dusk/` grayscale pictures with significant texture; where VLMs are most useful and efficient
`dark/` almost completly dark pictures, inetnsity thersholding could also locate flashes

### Vision Language Models for flash identification
The past couple years have seen the emergence of vision language models, or VLMs.
They have a global, rather than local, understanding of images and excel at complex vision tasks, such as identifying firefly flashes.
They work great on the `dusk` and `dark` folders.
Different VLMs:

#### GPT
The most successful approach has been using the OpenAI API to pass images to their vision models and return a yes or no for the presence of flashes.
I have found that the model becomes increasingly accurate when images are split into patches (512x512 to match the API constraints), although the processing is slower.
A downside of this approach is the non-negligible cost, but depends on the model.

I'm investigating using the logits/softmax value to adapt the threshold of positive/negative, possibly away from p = 0.5.

`tg_vis_folder.py` calls the API. 
The best models are `4.1` and `4.1-mini` (cheaper). `4o` is also good. `4.1-nano` not so much.

#### Llava
[Llava](https://llava-vl.github.io) is a vision model based on Llama. 
It performs reasonably well to identify patches, although not as well as GPT. 
It is free and runs on a MacBook Pro M2.

#### Deepseek
I am testing the newer VLMs from Deepseek, especially Janus and VL2.
Janus, called by API from a Hugging Face Space, is very good on `dusk` pictures. 
See `dsk/` folder

### Post processing
Once images have been processed, it is advised to use the `post/verif-eye.py` GUI to manually check if positive pictures are true positives.
Aftwerwards, running `xlsx_report.py` will extract metadata from all psoitive pictures and put the data in a spreasheet.

## Evals
To evaluate VLMs' performance, I use two approaches

### Comparison with ground truth
Comparing VLMs classification with human-labelled image sets. Coming soon.

### Needle in a haystack
I use synthetic data of a bright blob on a dark background and change the location of the blob.
Surpringly, models have significant blind spots in parts of an image. 
Results coming soon in `evals/haystack/`

## To-Do
- blob detection + CNN classification, based on [`firefleye-net`](https://github.com/rapsar/firefl-eye-net)
- set up a benchmark for VLM performance of firefly detection tasks
- resolve the problem of stars/planes, which look very much alike flashes


---

## Quickstart (v2)

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,exif]"

# 1. compute + store statistics for an archive (incremental, resumable,
#    originals never modified; ~50-250 img/s on Apple Silicon)
.venv/bin/python -m tgpre.cli --db /path/to/tg.db --deployment mycam \
    scan --root /path/to/archive --workers 4

# 2. assign categories from STORED statistics (no JPEG re-decoding)
.venv/bin/python -m tgpre.cli --db /path/to/tg.db --deployment mycam \
    --config config/preprocessing.toml classify

# 3. report category counts
.venv/bin/python -m tgpre.cli --db /path/to/tg.db --deployment mycam report

# tests & benchmark
.venv/bin/python -m pytest tests/ -q
.venv/bin/python benchmark/benchmark_imstats.py --input /path/to/archive --n 40
```

### Categories (routing, not biological classification)

| category | meaning | subsequent processing |
|---|---|---|
| `null` | near-black, no localized signal (conservative) | skip |
| `dark` | near-black + localized luminous signal | classical CV / blob analysis |
| `twilight` | visible background texture | vision-language model |
| `daylight` | well-illuminated scene | reference images / segmentation |

All thresholds live in [`config/preprocessing.toml`](config/preprocessing.toml)
and are **provisional** — validate them against real archive statistics
before trusting assignments (the interactive imstats explorer is the next
planned step).  Every classification stores its reason, deciding feature
values, config hash and uncertainty flags in SQLite, so threshold changes
can be re-applied without re-decoding images.

### Layout

```
tgpre/            v2 package: config, imstats (engine), features, classify,
                  database (SQLite), pipeline, cli
config/           preprocessing.toml (all thresholds)
benchmark/        benchmark_imstats.py (worker scaling, bottleneck probe)
tests/            57 pytest tests (engine, classification, DB, pipeline)
docs/             legacy-audit.md, performance.md
pre/ gpt/ ...     legacy v1 scripts (preserved on branch legacy-v1)
```

## Stage 2 — Decisions API detection (`dec/`)

Probabilistic firefly detection via OpenAI Decisions API (`gpt-6-luna`),
built on the preprocessing DB.  See [docs/decisions.md](docs/decisions.md).
Routing policy: `twilight` and `daylight` go through the Decisions API;
`dark` is routed to classical CV / blob analysis (deferred) and `null` is
skipped — both opt-in via config for audits.

```bash
# plan + cost estimate only (no API calls):
.venv/bin/python -m tgpre.cli --db .tgpre/wakefield.db --deployment wakefield \
    detect --dec-config config/decisions.toml --pre-config config/wakefield-springs.toml \
    --dry-run --limit 20

# live (requires OPENAI_API_KEY; start small!):
... detect --limit 20 --mode predicate        # or --mode choice / both
... detect-summary                            # results at current thresholds

# labeled-set benchmark infrastructure:
.venv/bin/python benchmark/evaluate_decisions.py --db .tgpre/wakefield.db \
    --labels labels.csv --profile E --dry-run
```

Modes: `predicate` (probability), `choice` (negative/positive/ambiguous +
probabilities), `both`.  Detection identity = (image_id, config_hash,
target_hash); thresholds apply at read time.  97 tests passing (mocked API).
Live smoke test pending credentials + authorization.
