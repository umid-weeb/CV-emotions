# Model card: CameraCNNv2

**Purpose:** A classroom demonstration of four-way classification of visible facial expressions. The model was trained from random PyTorch weights. Apple's pretrained Vision framework is used only for face localization.

**Input and output:** A 32 × 32 grayscale face crop scaled to [0, 1]. The network emits four logits in order: Xursand (happy), Oddiy (neutral), Jahldor (angry), Xafa (sad). The demo uses softmax scores. They are not calibrated probabilities and are not accuracy measurements.

**Architecture:** Two convolutions per block, each followed by batch normalization and SiLU; max pooling between stages. The three stages have 24, 48, and 80 channels. A 2 × 2 adaptive average pool, dropout, and linear classification head complete the network.

## Training and evaluation

- The 90-epoch run used 3,005 FER-2013 examples and 42 classroom frames for training. It used batch size 64, AdamW, a cosine learning-rate schedule, class weighting, and label smoothing.
- A separate 200-image FER-2013 validation split selected epoch 46. The selection criterion weighted macro recall and the mean recall of sad and angry.
- The 300-image FER-2013 test subset (75 per class) was held out from training and checkpoint selection. It scored 170/300 (56.7%). This is not a score on the full FER-2013 benchmark.
- The classroom holdout result was 5/11. It was grouped by media source, not verified participant identity. The small sample is not evidence of performance on new people.

The [aggregate record](../train/run90/result.json) contains the validation history and test counts. The [source data notes](../data/README.md) explain what is omitted. The public checkpoint runs as-is, but reproducing the exact mixed training run requires the original private data.

## Limitations

Expression labels can be ambiguous and are not measurements of mood, intent, mental health, or identity. Camera angle and lighting can change predictions. The low neutral recall (15/75) and limited classroom testing mean this project should not be used to make decisions about people. Potential next steps include balanced participant-disjoint webcam evaluation and reporting uncertainty alongside calibration.
