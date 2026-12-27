# TrueFrame Image Generation Guide

This guide lets you start generating the manual slices of the TrueFrame dataset
while the dataset, detector and calibration tooling are still being implemented.
You do **not** need to generate thousands of images yourself: public research
datasets provide the bulk training pool, and your free-tier generations cover gap
providers, fresh validation and held-out generator families.

---

## 1. What to generate, and where it goes

Saved originals are never edited or re-compressed by hand. Keep the original file
exactly as the provider exports it (PNG/JPEG/WebP, native resolution, metadata and
provenance markers intact). TrueFrame derives normalized/social copies later from
the originals.

| Role | Providers | Save under | Used for |
|---|---|---|---|
| **Core fresh validation** | Nano Banana, GPT-Image, FLUX | `data/fresh-validation/` | Current-version sanity check only; never train or calibrate on it |
| **Gap / manual training pool** | Adobe Firefly, NightCafe, Perchance, Z-Image Turbo (Colab), optionally Ideogram | `data/generated/` | Training and calibration; split later by group |
| **HF Spaces — training families** | 3 distinct Spaces with different base models/checkpoints | `data/generated/` | Diversity slice; keep Perchance small |
| **HF Spaces — held-out families** | 2 distinct Spaces not used for training/calibration | `data/fresh-validation/` | Unseen-generator test slice |

The bulk of GPT-Image, Nano Banana, FLUX, Ideogram, Z-Image and many open models
comes from public subsets of OpenFake v2 and the MLLM-Generated Image Dataset,
loaded with `scripts/fetch_public_subset.py`. The prompts below are for your
manual slices and fresh validation.

### Provider tiers

Use these tiers in the manifest (the importer infers them from the provider slug):

| Tier | Providers / slugs | Target share of synthetic training pool |
|---|---|---|
| `core` | `gpt-image`, `nano-banana`, `flux` | Highest (public data) |
| `mid` | `ideogram`, `adobe-firefly`, `nightcafe`, `z-image` | Moderate |
| `broad` | `perchance`, `hf-*` Spaces | Capped; Perchance ≤ 5–10% of training |

Suggested long-term manual targets, adjusted to your daily free limits:

- **Fresh validation:** aim for 50–100 images per core provider eventually. Start
  with 1 image per prompt in a category, a few per week; do not burn credits.
- **Gap training:** aim for 100–200 images per provider over time. Even 2 images
  per day from one provider adds up; start with whatever is free today.
- **HF Spaces:** 4–5 distinct base model families total. Three go to
  `data/generated/`; two go to `data/fresh-validation/` as held-out families.
- **Perchance:** keep it as a robustness slice, not a main pillar.
- **Z-Image Turbo on Colab:** generate in batches when convenient; record it as
  `z-image` with `generator_version=z-image-turbo` (8 steps, guidance 0.0, native
  resolution, PNG).

---

## 2. Folder layout and filenames

Use this exact layout so `scripts/dataset.py import-generated` can infer provider,
category and prompt ID without extra bookkeeping:

```text
data/
├── generated/
│   └── <provider>/
│       └── <category>/
│           └── <prompt_id>_<nn>.<original-extension>
├── fresh-validation/
│   └── <provider>/
│       └── <category>/
│           └── <prompt_id>_<nn>.<original-extension>
├── raw/                    # public dataset subsets written by the fetcher
├── normalized/             # derived by scripts/dataset.py
├── social/                 # derived test-only copies by scripts/dataset.py
├── manifest.jsonl          # local manifest (gitignored)
└── generation_log.csv      # optional metadata sheet (gitignored)
```

Rules:

- `<provider>` must be one of:
  - core: `nano-banana`, `gpt-image`, `flux`
  - mid: `ideogram`, `adobe-firefly`, `nightcafe`, `z-image`
  - broad: `perchance`
  - HF Space: `hf-<space-slug>__<base-model-slug>` (for example
    `hf-qwen-image-demo__qwen-image` or `hf-flux-schnell-demo__flux1-schnell`).
    Keep each Space as its own provider; do not merge near-identical Spaces.
- `<category>` must be one of:
  - `scenes` — landscapes, streets, architecture, interiors, night/low-light
  - `people` — fictional people, portraits, candid everyday scenes
  - `animals_objects_food` — animals, objects, products, food, still life
  - `documents_text` — menus, notices, flyers, labels, whiteboards (fictional)
  - `ui_screenshots` — generic app/desktop/UI mockups (no real brands)
- `<prompt_id>` is `P01`–`P30` from the prompt bank below.
- `<nn>` is a two-digit sequence (`01`, `02`, ...) for repeated attempts/variants.
- Keep the original extension. Do not screenshot, crop or re-save outputs.
- Store model versions (for example `nano-banana-pro`, `gpt-image-2.0`,
  `flux.2-pro`, `z-image-turbo`, `firefly-image-model-4`) in the
  `generator_version` field of `data/generation_log.csv`, not in the provider
  folder. This keeps one provider family grouped together during splitting.

Examples:

```text
data/generated/adobe-firefly/documents_text/P19_01.png
data/generated/nightcafe/scenes/P03_01.jpg
data/generated/hf-some-space__some-base-model/people/P10_01.webp
data/generated/z-image/ui_screenshots/P26_01.png
data/fresh-validation/nano-banana/scenes/P01_01.png
data/fresh-validation/gpt-image/documents_text/P20_01.png
data/fresh-validation/hf-other-space__other-base-model/people/P08_01.png
```

### Optional generation log

Copy `docs/generation_log_template.csv` to `data/generation_log.csv` (gitignored)
and add one row per generated file when convenient. Only `relative_path` is needed
to attach extra metadata; everything else is optional. Paths are relative to the
source directory passed to the importer (`generated` or `fresh-validation`).

Recommended columns:

| Column | Example | Notes |
|---|---|---|
| `relative_path` | `adobe-firefly/documents_text/P19_01.png` | Required to match a file |
| `provider` | `adobe-firefly` | Optional override; normally inferred |
| `category` | `documents_text` | Optional override; normally inferred |
| `prompt_id` | `P19` | Optional override; normally inferred |
| `prompt` | `A photo of a fictional café menu...` | Full prompt text, if different from prompt bank |
| `generator_version` | `firefly-image-model-4` | Model/version shown by the provider |
| `generated_at` | `2026-12-27` | ISO date |
| `settings` | `aspect=1:1; style=photo` | Aspect ratio, style, seed, algorithm, steps, etc. |
| `notes` | `HF Space URL: ...; base model: ...` | Space URL, checkpoint, membership/login quirks |

If you do not fill the log, the importer still records provider, category, prompt
ID, file hash and path; version/settings can be left empty and the manifest remains
valid. Never invent metadata you did not observe.

---

## 3. Content rules

Do not generate real public figures, private individuals, or realistic documents
that could be used for fraud or disinformation. For `documents_text` and
`ui_screenshots`, use clearly fictional names, brands and places. Avoid generating
real IDs, government documents, bank statements, signatures, currency, medical
records or fake news screenshots. This dataset is for detection research, not
forgery.

For all prompts, keep the output natural and varied: different aspect ratios,
lighting, camera styles, slight imperfections, and a mix of photographic,
document-like and UI-like content. Do not ask providers to add watermarks, borders,
collages or "AI generated" labels. Where a provider supports negative prompts, a
generic negative prompt such as the following is usually enough:

> `watermark, signature, logo, brand name, collage, border, split screen, extra limbs, deformed hands, unreadable gibberish, oversaturated`

Do not overuse the negative prompt: the goal is a realistic sample of what users
actually receive from these providers, not a curated best-of gallery.

---

## 4. Prompt bank

Generate each prompt once per provider as a first pass, rotating categories so no
provider gets only one content type. Then repeat with `_02`, `_03`, ... as time
allows. The same prompt bank is used for every provider and for fresh validation.

### `scenes` — landscapes, streets, buildings, interiors, night

| ID | Prompt |
|---|---|
| P01 | A candid smartphone photo of a rainy city street at dusk, wet asphalt reflecting shop lights, pedestrians with umbrellas, slight handheld motion blur, natural high-ISO grain, no readable brand logos. |
| P02 | A DSLR landscape photograph of a rocky coastline at sunrise, long-exposure water around dark rocks, overcast sky with soft warm light, realistic clouds and foliage. |
| P03 | A phone snapshot of a lived-in apartment kitchen in morning light, coffee mug and dishes on the counter, condensation on the window, ordinary clutter, natural color and mild noise. |
| P04 | A night photograph of a busy street-food market, tungsten bulbs and portable grills, steam in the air, candid crowd motion blur, high-ISO grain, documentary style. |
| P05 | A quiet mountain lake at golden hour photographed on a smartphone, small wooden dock in the foreground, distant hikers on a trail, natural reflections, realistic clouds. |
| P06 | A candid photo of a suburban backyard birthday party under overcast skies, paper plates and folding chairs, a small table with cake, natural expressions, ordinary snapshot quality. |

### `people` — fictional people, portraits, everyday candid moments

| ID | Prompt |
|---|---|
| P07 | A candid portrait of a fictional woman in her thirties sitting in a café by a window, natural skin texture and flyaway hair, 50mm lens look, shallow depth of field, soft daylight. |
| P08 | A smartphone snapshot of two fictional friends in their twenties laughing on a park bench in autumn, fallen leaves, casual clothes, slightly off-center framing, natural skin and fabric detail. |
| P09 | A studio headshot of a fictional man in his forties against a plain grey backdrop, softbox lighting, realistic skin pores and stubble, neutral expression, professional photo. |
| P10 | A documentary-style candid photograph of an older fictional fisherman on a small boat, weathered hands and jacket, overcast coastal light, natural grain, slightly tilted horizon. |
| P11 | A back-view phone photo of a fictional adult walking a dog along a residential sidewalk in late afternoon, long shadows, parked cars, ordinary neighborhood, natural motion. |
| P12 | A candid photo of a fictional barista making coffee behind a wooden counter, warm café interior, steam from the espresso machine, slight motion blur, natural window light. |

### `animals_objects_food` — animals, food, products, still life

| ID | Prompt |
|---|---|
| P13 | An action photograph of a golden retriever running through shallow sea water, splashes around its paws, low camera angle, overcast beach light, realistic fur and water droplets. |
| P14 | A phone photo of a half-eaten breakfast on a wooden table: toast, fried eggs, a coffee cup, crumpled napkin, crumbs, natural window light, ordinary restaurant table. |
| P15 | A close-up phone photo of a black cat sleeping curled on a worn fabric sofa, soft window light, visible individual hairs and fabric texture, shallow depth of field. |
| P16 | A macro photograph of a small handmade ceramic bowl on a cluttered woodworking bench, wood shavings and tools in the background, dust in the air, natural side light. |
| P17 | An evening photo of a street-food stall displaying skewers and sliced fruit, warm hanging lights, slight steam and reflections, handheld phone-camera look, no readable brand names. |
| P18 | A direct-flash snapshot of a cardboard box of old books and hand tools on a garage floor, harsh shadows, dusty concrete, slightly crooked framing. |

### `documents_text` — fictional menus, notices, flyers, labels

| ID | Prompt |
|---|---|
| P19 | A phone photo of a fictional café menu card on a wooden table, legible printed headings for coffee and pastries, slightly skewed perspective, realistic paper texture, small crumbs nearby. |
| P20 | A flat scan-like photo of a one-page fictional community library notice from "Riverside Community Library", clear typed paragraphs and opening hours, slight paper crease, neutral office lighting. |
| P21 | A photo of a printed fictional event flyer pinned to a corkboard, readable date and venue for a made-up neighborhood art fair, small torn corner, natural indoor light. |
| P22 | A close-up phone photo of a fictional handwritten grocery list on lined notebook paper, blue ballpoint ink, a few crossed-out words, slight shadow and paper texture. |
| P23 | A studio product photo of a fictional "Meadow Blue" tea box with readable ingredient text and a simple decorative pattern, clean neutral background, realistic cardboard and lighting, no real brand. |
| P24 | A slightly crooked phone photo of a whiteboard in a small office with fictional project notes, arrows, boxes and a simple timeline, faint marker stains and reflections, no real company names. |

### `ui_screenshots` — generic app, desktop and dashboard mockups

| ID | Prompt |
|---|---|
| P25 | A clean desktop browser mockup of a fictional weather dashboard, current temperature card, five-day forecast and simple map, generic UI without real logos, 16:9 screenshot style. |
| P26 | A mobile app screen for a fictional plant-care tracker, cards with watering schedules, bottom navigation tabs, soft green palette, readable labels, no brand names or phone status bar. |
| P27 | A dark-mode analytics dashboard for a fictional bike-sharing service, line chart, bar chart and simplified city map, generic icons, no real logos, crisp 16:9 interface screenshot. |
| P28 | A settings screen of a fictional note-taking app, toggle switches, storage usage bar and readable section labels, light theme, flat generic UI, no real brand name. |
| P29 | A map view of a fictional coastal town with a highlighted walking route, search bar and small place labels, flat clean interface design, fictional place names, no real logos. |
| P30 | A chat-thread screenshot between two fictional people planning a hiking trip, plain generic messaging interface, a few short messages and a simple photo thumbnail, no real app branding. |

---

## 5. Importing and checking your generations

From the repository root, after adding images:

```bash
# Optional: install the data extras for public dataset fetchers
pip install -e ".[data]"

# Import training/gap generations (split later)
python scripts/dataset.py import-generated \
  --root data --source-dir generated --manifest data/manifest.jsonl

# Import fresh validation and held-out HF Spaces; these are locked to test
python scripts/dataset.py import-generated \
  --root data --source-dir fresh-validation --manifest data/manifest.jsonl --lock-test

# Inspect counts and validate the manifest
python scripts/dataset.py stats --manifest data/manifest.jsonl --json
python scripts/dataset.py validate --manifest data/manifest.jsonl --root data --check-hashes
```

If you fill `data/generation_log.csv`, add `--metadata-csv data/generation_log.csv`
to the import command. Re-running the import is safe: records already present for
the same relative path are skipped; use a new filename or delete the manifest entry
if you intentionally replace an image.

For public subsets (small streaming samples, never a bulk download by default):

```bash
# OpenFake core: start with a small pilot, e.g. 20 per provider/model
python scripts/fetch_public_subset.py openfake \
  --root data --split train --revision v2.0 --max-per-provider 20 \
  --manifest data/manifest.jsonl

# MLLM-Generated Image Dataset: GPT Image 2 / Nano Banana 2 / FLUX.2 / Qwen / Real
python scripts/fetch_public_subset.py mllm \
  --root data --max-per-provider 20 --manifest data/manifest.jsonl
```

Keep the OpenFake official OOD test split untouched for final evaluation: fetch it
with `--split test --lock-test` only when you are ready to evaluate. See
`data/README.md` for the full workflow and split/calibration commands.

---

## 6. Holdout and licensing reminders

- Public training data exposes many generator families. Give each Space its own
  provider slug and record its exact base model/checkpoint in the generation log so
  you can verify whether it is truly unseen relative to the training slice.
- Do not train or calibrate on anything in `data/fresh-validation/` or on the
  OpenFake `core/test` / `reddit` splits.
- OpenFake is CC-BY-NC-4.0 with provider-specific non-commercial terms; the MLLM
  dataset is Apache-2.0 with a research-only restriction. Generated images remain
  subject to each provider's terms. Keep images local; do not redistribute them in
  the repository, and document license/weight implications later.
