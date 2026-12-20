# Erinnerungsatlas — Human-in-the-loop travel memory reconstruction

A personal Data Science learning project that reconstructs meaningful travel events from a large, unstructured photo collection. It combines metadata, visual embeddings, lightweight supervised learning and human feedback in a local Streamlit application. The interface is currently in German.

The objective is to reduce manual organization while preserving the user's control over subjective event boundaries and personal memories.

## Project highlights

| Metric | Result |
| :--- | :--- |
| Real-world dataset | 3,639 photographs |
| Event boundary classification | 68.8% → 81.3% accuracy |
| Geographic coverage | 16.7% → 36.1% |
| Software quality | 22 automated regression tests |

The hybrid classifier improved upon the temporal baseline
from 11/16 to 13/16 correct predictions on previously
unreviewed, unambiguous candidates.

GPS reconstruction increased the number of geographically
located photographs from 606 to 1,312, including estimated
positions.

These results are exploratory and based on a single private
trip. Generalization to other trips has not yet been validated.
The public synthetic demo is separate from the original experiments.

## Quick start (synthetic demo)

The repository intentionally contains no personal photographs, notes, locations, embeddings or trained model files. A deterministic generator creates a small, clearly labeled demo with 144 synthetic illustrations, six events, fictional metadata and two travel sections. Its handcrafted vectors and labels are **not CLIP output or experimental evidence**; they serve only to exercise the application and training pipeline without private data or model downloads.

Use a fresh clone or a separate copy of the project. The demo generator refuses to overwrite a populated `data/` directory.

The recorded development environment is Fedora Linux, Python 3.14.10, CPU. The requirement files pin direct dependencies to the recorded local versions; they are not a full transitive lock file. A clean installation of those exact versions has not yet been verified.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m demo.create_demo
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the main gallery, timeline (`Zeitleiste`), geographic atlas (`Reiseatlas`) or photobook (`Fotobuch`). The demo also exercises boundary training and ranking. Text-guided CLIP matching deliberately rejects the synthetic embeddings. Semantic text search requires the optional text-model dependencies below.

## Application preview

Screenshots using the synthetic demonstration dataset.

### Human-in-the-loop boundary detection

![Boundary review](docs/screenshots/boundary-review.png)

### Interactive event timeline

![Timeline](docs/screenshots/timeline.png)

### Geographic memory atlas

![Geographic atlas](docs/screenshots/atlas.png)

## Methods and architecture

```mermaid
flowchart TD
  A[Local photo collection] --> B[ExifTool metadata]
  A --> C[OpenCLIP image embeddings]
  B --> D[Temporal baseline]
  D --> E[Hybrid boundary candidates]
  C --> E
  E --> F[Human boundary reviews]
  F --> G[Regularized logistic regression]
  G --> H[Prioritized review suggestions]
  H --> F
  D --> I[Editable event state in SQLite]
  H --> I
  I --> J[Timeline and trip sections]
  B --> K[Conservative GPS reconstruction]
  I --> K
  J --> L[Local semantic search and optional photobook]
```

- **Metadata and feature engineering:** UTC timestamps, inter-photo gaps, missing GPS and camera metadata; a 30-minute baseline.
- **Computer vision:** normalized 512-dimensional OpenCLIP ViT-B/32 embeddings (`laion2b_s34b_b79k`), cosine distance across neighboring windows and event-level similarities.
- **Supervised learning:** logistic regression with log-transformed time gaps, visual change scores, fold-local standardization and balanced class weights; leave-one-original-event-out validation.
- **Active learning:** prioritize disagreements between the hybrid classifier and the seven-minute time heuristic, and near-threshold scores. Ambiguous labels are not forced into the binary training set.
- **Multimodal search and optimization:** multilingual MiniLM text embeddings for semantic search; ordered CLIP image-text segmentation using dynamic programming, including a no-split option. These are exploratory features.
- **Geospatial analysis:** conservative interpolation and nearest-time GPS estimation with explicit missing-data handling; representative event locations without inventing routes.
- **Application:** SQLite-backed photo assignments and notes, Streamlit editing, Plotly maps, timeline, independent HTML photobook export.

## Results from the private case study

The following aggregate results were recorded during the original development experiments on a single private trip of 3,639 photos. They cannot be independently reproduced from the public repository because the private inputs and fitted artifacts are intentionally withheld. The synthetic demo is separate and must not be used to substantiate these results.

### Event-boundary classification

After initial training on 29 unambiguous labels and one targeted review round, 44 labeled candidates were available. The final fixed random sample contained 20 previously unreviewed hybrid candidates; 16 had unambiguous binary labels (9 boundaries, 7 non-boundaries). Predictions for both model generations were frozen before these reviews.

| Method | Correct / 16 | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-minute heuristic | 11 | 68.8% | 66.7% | 88.9% | 0.762 |
| Hybrid logistic regression, round 1 | 12 | 75.0% | 72.7% | 88.9% | 0.800 |
| Hybrid logistic regression, round 2 | 13 | 81.3% | 80.0% | 88.9% | 0.842 |
| Time-only logistic regression, round 2 | 11 | 68.8% | 66.7% | 88.9% | 0.762 |
| Image-only logistic regression, round 2 | 13 | 81.3% | 100.0% | 66.7% | 0.800 |

Round 2 correctly classified one additional example compared with round 1 and did not lose any previously correct predictions. This is exploratory evidence, not a statistically established benefit of active learning. The small test is restricted to remaining generated candidates from the same trip; it does not measure recall over all photo transitions or generalization to other trips. The seven-minute heuristic was chosen during earlier exploratory analysis, and model scores are not calibrated probabilities. Event boundaries are inherently subjective.

### GPS reconstruction

606 photos had original GPS coordinates. Interpolation assigned 400 additional positions; adding a nearest-time reference within 120 seconds assigned 706 in total. The estimated coverage rose from 16.7% (EXIF only) to 36.1% (EXIF + estimates). A stricter visual-neighbor alternative achieved 27.8% coverage and was not adopted.

| Method | Reconstructed / 118 held-out GPS points | Within 50 m / 118 | P90 error among estimated points |
| --- | ---: | ---: | ---: |
| Interpolation | 81 | 79 | 8.7 m |
| Interpolation + nearest time | 110 | 107 | 8.6 m |
| Interpolation + visual neighbor | 97 | 95 | 8.6 m |

When entire ten-minute blocks were hidden, the adopted method estimated only 6 of 105 points. These tests compare estimates with stored EXIF measurements on the GPS-capable camera, not true physical positions or independently verified locations on the second camera.

## Run with your own photos (optional)

Use a **separate, empty `data/` directory in a fresh project copy**, not the demo and not an existing atlas. Keep original photo paths stable. The initial baseline is immutable because event identifiers are derived from original group membership and filenames.

For the full feature set, install ExifTool using your OS package manager and the matching CPU versions of PyTorch and torchvision. For example, on the recorded Linux environment:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
python -m pip install -r requirements.txt
mkdir -p data
```

Replace `/absolute/path/to/your/photos` with your own local folder. Original photographs are read, never modified.

```bash
exiftool -r -ext jpg -ext jpeg -ext png -n -json \
  -DateTimeOriginal -OffsetTimeOriginal -GPSLatitude -GPSLongitude \
  -ImageWidth -ImageHeight -FileType -Make -Model \
  /absolute/path/to/your/photos > data/exif.json
python src/segment_time.py
python src/compute_embeddings.py
python src/segment_visual.py
python src/segment_hybrid.py
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

First use the main gallery to initialize the database. Review candidates in `Szenenwechsel`; the training script requires both binary classes in at least two original events each. Only then run `python src/train_boundary_model.py`. The generated predictions are consumed by the review and timeline pages. Optional text features download their pretrained models on first use and execute inference locally. The map can optionally request an external basemap; the local coordinate view does not require that service.

**Do not rerun `segment_time.py` on an existing atlas.** Do not move photos or edit paths in only one file: absolute paths currently serve as identifiers across several data artifacts. A relocation/migration utility and multiple-trip support are out of scope. Back up `data/` before making changes.

## Development and tests

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic data, not the personal collection. They cover boundary training, model-run preservation, GPS reconstruction, ordered segmentation, ranking, event persistence and baseline protection, section membership and photobook export. They do not cover browser interactions or the actual neural-model inference.

Training archives every new run in `data/ml_runs/` (including metrics and a manifest), while maintaining the current filenames used by the UI. On the first versioned training run, existing legacy artifacts are preserved. Previously frozen test CSVs remain untouched. Do not retrain during a frozen evaluation. Run training with Streamlit stopped; concurrent writers are not supported.

## Repository structure

```text
app.py        Main event editor and visual search
src/          Metadata, segmentation, embeddings, model training and persistence
pages/        Streamlit workflows and geographic/timeline views
tests/        Synthetic regression tests
demo/         Reproducible, synthetic demo generator
data/         Local private data and generated artifacts (gitignored)
```

## Privacy and scope

Do not commit private photos, EXIF exports, notes, embeddings, GPS tables, database backups, prediction CSVs, model-run folders or personal screenshots. `.gitignore` is a precaution, not a replacement for checking tracked files and Git history before publishing. Only share screenshots made with the synthetic demo or deliberately cleared, consented material.

This is a local, single-trip research prototype and portfolio learning project, developed iteratively with AI-assisted implementation and human review/experimentation. It is not a production service. External validation, a clean-install check, browser-level tests and a portable photo-identity migration remain open. The photobook is an optional convenience feature, not the central research goal.
