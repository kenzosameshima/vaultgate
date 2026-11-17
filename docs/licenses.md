# Third-party models, data and licenses

VaultGate's own code is licensed under Apache-2.0. Nothing listed here is
redistributed by this repository: model weights are downloaded on demand by
`uv run tasks.py fetch-models` and verified against the SHA-256 pinned in
`config/models.yaml`; datasets are downloaded by the evaluation harness.

## Models

| Model | File | Source | License | Training data |
| ----- | ---- | ------ | ------- | ------------- |
| YuNet (face detection) | `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) | MIT | WIDER FACE |
| SFace (face embedding) | `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) | Apache-2.0 | not stated in the model card; see the SFace paper |
| Haar cascade `haarcascade_frontalface_default.xml` | shipped inside `opencv-python-headless` | [OpenCV](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) | Intel License Agreement for Open Source Computer Vision Library (BSD-style), as stated in the file header | not documented |

**Use restrictions.** The weights' licenses are permissive, but the datasets
behind them may not be. WIDER FACE is distributed for non-commercial research,
and face-recognition models are commonly trained on web-scraped celebrity
datasets with similar terms. Treat both models as suitable for research,
education and this portfolio, and review the training-data terms before any
commercial deployment.

The classic techniques (LBPH and Eigenfaces) are implemented in this
repository and have no third-party weights. Eigenfaces bases are fitted
locally by the evaluation harness.

## Datasets

| Dataset | Files | Source | Terms |
| ------- | ----- | ------ | ----- |
| Labeled Faces in the Wild (LFW) | `lfw.tgz`, `pairs.txt` (View 2) | University of Massachusetts Amherst; downloaded from the figshare mirror that scikit-learn uses, pinned in `config/datasets.yaml` | No license is stated; the authors distribute it for research. Cite: G. B. Huang, M. Ramesh, T. Berg and E. Learned-Miller, *Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments*, UMass Amherst Technical Report 07-49, 2007. |

LFW consists of news photographs of mostly public figures. The harness reads
the images locally under `data/datasets/` and never redistributes them;
`docs/metrics.md` and `docs/figures/` contain only aggregate numbers and curves.

## Software dependencies

Python, Rust and C++ dependencies are pinned by `uv.lock`, `core/Cargo.lock`
and the vcpkg baseline in `vision/vcpkg-configuration.json`. The main runtime
dependencies are permissively licensed: OpenCV (Apache-2.0), NumPy
(BSD-3-Clause), gRPC (Apache-2.0), protobuf (BSD-3-Clause), Pydantic (MIT),
PyYAML (MIT), cryptography (Apache-2.0 or BSD-3-Clause), tonic and prost (MIT).
