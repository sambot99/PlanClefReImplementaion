# PlantCLEF four-organ reimplementation

We reimplemented the plant identification workflow in [Automatic fused multimodal deep learning for plant identification](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1616020/full) using TensorFlow and Keras. Four MobileNetV3-Small classifiers process flower, leaf, fruit and stem images. The project then compares two ways to combine those classifiers: adapting the paper's selected fusion configuration and running a smaller Multimodal Fusion Architecture Search (MFAS).

Start with **[PlantCLEF_Reimplementation.ipynb](PlantCLEF_Reimplementation.ipynb)**. It contains the full workflow in one notebook: setup, data checks, per-organ training and evaluation, the adapted published design, reduced search, and final held-out tests. GitHub renders the notebook; run it in Kaggle with a GPU if you want to train.

## Recorded results

| Four-organ experiment | Test top-1 | Test top-5 | Test top-10 | Test macro-F1 |
|:--|--:|--:|--:|--:|
| Adapted published configuration | **68.79%** | **84.08%** | **88.23%** | **0.6020** |
| Retrained reduced-MFAS selection | 45.42% | 73.83% | 83.21% | 0.3693 |

Both runs used the project's held-out multimodal test split of 8,545 examples and a 979-class output. Separate unimodal test accuracies were 59.00% (Flower), 42.24% (Leaf), 50.35% (Fruit) and 26.49% (Stem).

The paper reports **82.61%** for its best model without modality dropout. That is a published reference, not a reproduced number. Our adapted model has different backbones and training settings, including 20 epochs, merged train and validation splits, and modality dropout during training. The reduced search used a smaller candidate space and two-epoch proxy training. Its ranking and final retrain are not a controlled test of one change in isolation.

## Run on Kaggle

1. Import `PlantCLEF_Reimplementation.ipynb`. Enable a GPU and turn on internet for the upstream clone. The recorded setup used TensorFlow 2.21.0, Keras 3.13.2 and two Tesla T4 GPUs.
2. Attach the processed PlantCLEF archive or the extracted TFRecords as an input you can access. In section 1, set `DATA_TAR` or `DATA_ROOT`. The archive is a tar, even if your copy has a `.zip` suffix. If you only have raw data, start with the [authors' preprocessing instructions](https://github.com/AlfredsLapkovskis/MultimodalPlantClassifier#4-generate-multimodal-plantclef). A fresh preprocessing run is not guaranteed to produce this project's split. The exports show `gdown` and tar extraction of an already processed archive, not the original raw-image preprocessing invocation. Use the optional `PLANTCLEF_DRIVE_SOURCE` secret only if downloading a file you are authorized to access.
3. Set `CHECKPOINT_INPUT` to a directory with the four Keras 3 checkpoints, or set `TRAIN_ORGANS` to train the missing backbones. The notebook accepts the team's `.keras` checkpoints for Flower and Leaf and either a `.keras` file or an unpacked checkpoint folder for Fruit and Stem.
4. Turn on only the jobs you plan to run. For the shortest evaluation route, provide all four checkpoints and enable `RUN_UNIMODAL_EVAL`. Use `RUN_PUBLISHED_FUSION` for the adapted architecture, and `RUN_MFAS_SEARCH` plus `RUN_MFAS_RETRAIN` for both search and retraining.
5. Save a Kaggle version with output or download the generated files before ending the session. For MFAS resumption, keep `results/results.json`, `weights/weights.json`, `mfas_checkpoint.json`, and the surrogate models when available. Results alone do not restore weights. Use `SAVE_MFAS_SNAPSHOT` to save the available search state in one ZIP. The historical export shows 67 saved scores and an interruption as a stage-four candidate began; four was the configured cap, not a claim that all four stages finished. The notebook checks for a matching saved fusion-weight entry before claiming a warm start.

### Expected data layout

```text
<DATA_ROOT>/
├── unimodal/<train|validation|test>/<Flower|Leaf|Fruit|Stem>.tfrecords
├── unimodal/<train|validation|test>/<Flower|Leaf|Fruit|Stem>.txt
├── multimodal/<train|validation|test>/data.tfrecords
└── multimodal/<train|validation|test>/data.txt
```

Use the TensorFlow-backed Keras 3 runtime. The Colab run used TensorFlow 2.15.1 and belongs to the experiment history; its Fruit/Stem archives are not interchangeable with the submitted Kaggle ones. The dataset, checkpoints and private download locations are not included. Do not publish them without checking the relevant permissions.

## Reproducibility note

The numbers above are from the historical runs. Four original Kaggle exports confirm the data archive setup, completed Flower/Fruit/Stem runs, the four unimodal evaluations, an MFAS smoke test, and the final MFAS retrain and test. The adapted published-design scores come from the recorded run; its export does not retain the test output. The exports do not contain the original raw-data preprocessing invocation, the complete Leaf training log, or the full MFAS results and weights files. The notebook format and code were checked, but the long training jobs were not rerun from the consolidated file.

## Credits and upstream license

- Alfreds Lapkovskis, Natalia Nefedova and Ali Beikmohammadi, *Automatic fused multimodal deep learning for plant identification*, Frontiers in Plant Science 16 (2025), article 1616020. DOI: [10.3389/fpls.2025.1616020](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1616020/full).
- [MultimodalPlantClassifier upstream code](https://github.com/AlfredsLapkovskis/MultimodalPlantClassifier), MIT. The notebook fetches reference revision `0c744c26b8caf51ac1bcb78de9614c2cd6836e39`.
- [PlantCLEF 2016 data information](https://www.imageclef.org/lifeclef/2016/plant). The paper uses the PlantCLEF 2015 subset distributed with the 2016 data.

The notice below applies to upstream code. It does not grant rights to redistribute images or model artifacts.

```text
MIT License

Copyright (c) 2024 Alfred Lapkovsky

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
