# Campus Image Locator

A computer-vision system for estimating where a photograph was captured on the IIIT Hyderabad campus. The project combines region classification, latitude/longitude regression, and camera-orientation estimation across 15 campus regions.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Vision-CNNs%20%2B%20Transformers-6A5ACD" alt="Computer vision"/>
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest" alt="pytest"/>
</p>

## Problem

Given a campus image, predict four pieces of information:

1. **Region ID:** one of 15 manually defined campus regions.
2. **Latitude:** estimated capture latitude.
3. **Longitude:** estimated capture longitude.
4. **Camera angle:** estimated orientation, treated as a circular quantity.

The original dataset was collected and annotated for this project. Training data and model checkpoints are not committed because they are large and may have separate access restrictions.

## Approach

The experiments are organized by prediction task:

- **Region classification:** transfer learning with EfficientNet, ResNet, ConvNeXt and ViT-family backbones.
- **Coordinate regression:** CNN/transformer backbones, augmentation, robust regression losses and region-conditioned models.
- **Orientation estimation:** angle-regression experiments with circular error evaluation.
- **Ensembling:** combine predictions from multiple backbones. Orientation uses circular averaging in the reusable utilities to avoid the 0°/360° boundary problem.

The notebooks remain the source of the original experiments and training runs. The new campus_locator package extracts reusable validation, metric and ensemble utilities so they can be tested independently of Kaggle or a GPU notebook.

## Repository structure

~~~text
.
├── campus_locator/
│   ├── data.py             # Annotation schema and image validation
│   ├── ensemble.py         # Weighted and circular ensembling
│   └── metrics.py          # Coordinate, region and circular-angle metrics
├── direction/
│   ├── angle1.ipynb
│   ├── angle2.ipynb
│   └── solution.csv
├── latlong/
│   ├── latlong1.ipynb
│   ├── latlong2.ipynb
│   ├── latlong3.ipynb
│   ├── test-15-models.ipynb
│   └── solution.csv
├── regionID/
│   ├── region1.ipynb
│   └── solution.csv
├── scripts/
│   └── validate_annotations.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── README.md
~~~

## Data setup

The original notebooks use the Kaggle dataset mounted at:

~~~text
/kaggle/input/smainewdataset/Phase_2_data/
├── labels_train.csv
├── labels_val.csv
├── images_train/images_train/
└── images_val/images_val/
~~~

Each annotation CSV is expected to contain:

| Column | Meaning |
|---|---|
| filename | Image filename |
| timestamp | Capture timestamp |
| latitude | Annotated latitude |
| longitude | Annotated longitude |
| angle | Camera orientation |
| Region_ID | Region label from 1 to 15 |

Download or mount the dataset through the authorized Kaggle dataset workflow. Do not commit raw image collections, private model checkpoints, or credentials to this repository.

## Environment

Python 3.10+ is recommended. Create an isolated environment:

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
~~~

For GPU training, install the PyTorch and torchvision builds that match the CUDA version on the machine. Kaggle notebooks generally provide a preconfigured GPU environment; use the official PyTorch installation selector when setting up a local workstation.

## Validate annotations

Validate the CSV schema and labels:

~~~bash
python scripts/validate_annotations.py /path/to/labels_train.csv
~~~

Check that every annotation has a corresponding image:

~~~bash
python scripts/validate_annotations.py /path/to/labels_train.csv \
  --image-dir /path/to/images_train --check-images
~~~

## Reusable utilities

Circular angle error correctly handles wraparound: the difference between 359° and 1° is 2°, not 358°.

~~~python
from campus_locator.metrics import circular_mae, mean_squared_error, region_accuracy
from campus_locator.ensemble import circular_ensemble_angles, average_predictions, majority_vote

angle_error = circular_mae([359, 1], [1, 359])
coordinate_mse = mean_squared_error([1.0, 2.0], [1.5, 2.5])
region_score = region_accuracy([1, 2, 3], [1, 4, 3])

ensemble_angle = circular_ensemble_angles([[359], [1]])
ensemble_coordinates = average_predictions([[1.0, 2.0], [1.2, 2.2]])
ensemble_regions = majority_vote([[1, 2], [1, 3], [2, 2]])
~~~

## Tests

The reusable utilities have a lightweight CPU test suite:

~~~bash
pip install -r requirements-dev.txt
python -m pytest -q
~~~

GitHub Actions runs the unit tests and validates that every notebook is valid JSON. Full model training and GPU evaluation are intentionally not part of CI.

## Results and reproducibility

The committed solution CSVs are retained as experiment artifacts. They should not be treated as independently reproducible benchmark results without the corresponding dataset version, model checkpoints, preprocessing configuration, and validation split.

For a reproducible experiment, record:

- dataset/version and train/validation split,
- backbone and pretrained checkpoint,
- image transforms and augmentation policy,
- random seed and library versions,
- optimizer, learning-rate schedule and training epochs,
- checkpoint hash and evaluation metrics.

## Roadmap

- [ ] Consolidate notebook training code into importable train/evaluate modules.
- [ ] Add config files for each experiment and model backbone.
- [ ] Add deterministic train/validation split manifests and seed control.
- [ ] Add model-checkpoint metadata and reproducible inference scripts.
- [ ] Add geographic distance metrics alongside coordinate MSE.
- [ ] Add end-to-end inference tests using a tiny synthetic image fixture.
- [ ] Publish selected model cards with validation results and known failure cases.

## Research and acknowledgements

The project was developed around a manually annotated IIIT Hyderabad campus image dataset and explored CNN/transformer transfer learning, augmentation, region-conditioned regression, and model ensembling.
