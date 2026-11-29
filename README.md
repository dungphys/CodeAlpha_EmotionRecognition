---
# Emotion Recognition From Speech

Deep learning techniques for emotion recognition

**Author**: Anh Dung Le  
**Date**: November 2026  
**License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.en)  
@CodeAlpha 2026 Internship

***
## Table of Contents

1. [Objective](#1-objective)
2. [Data Information](#2-data-information)
3. [Feature Extraction](#3-feature-extraction)   
    3.1 [Metadata and data cleaning](#31-metadata-and-data-cleaning)   
    3.2 [Mel Frequency Cepstral Coefficients (MFCCs) extraction](#32-mel-frequency-cepstral-coefficients-mfccs-extraction)
4. [Baseline: SVC](#4-baseline-svc)
5. [Convolutional neural network (CNN)](#5-convolutional-neural-network-cnn)  
    5.1 [Preparation](#51-preparation)  
    5.2 [Model construction](#52-model-construction)  
    5.3 [Results and limitation](#53-results-and-limitation)  

    [References](#references)
      
***
<a id="s01"></a>
## <font color="orange"> 1. Objective </font>

The objective of this project is to build and compare machine learning and deep learning systems that automatically recognize human emotions from speech audio. Using a labeled dataset of recorded utterances (with emotions such as anger, fear, happiness, and boredom), we follow two complementary approaches:
- First, as a baseline, we extract utterance-level statistical features, namely the mean and standard deviation of MFCCs and their delta coefficients, and use them and (age,gender) to train a classical machine learning model. 
- Second, we feed the full frame-level MFCC sequences into deep learning models, which can learn temporal and spectral patterns directly from the data rather than relying on hand-crafted summary statistics.


By comparing the two approaches, the project aims to assess how much performance is gained from learning on the complete MFCC representation versus compact statistical features, and to identify which models recognize emotion most accurately.

The general workflow of this projects is as follows:

```mermaid
graph LR
    A(["Audio files"]) --> B["Feature extraction"] --> C["Training And Evaluation \n (SVC/CNN)"] 
```

<a id="s02"></a>
## <font color="orange"> 2. Data information </font>

The dataset used in this project is the Emo-DB dataset.

The Emo-DB database [[1]](#R1) is the freely available German emotional database. The database is created by authors from the Institut für Sprache und Kommunikation, Technische Universität Berlin (TU Berlin), Germany. In this project, ten professional speakers (five males and five females) participated in data recording.

- Name: Emo-DB
- Authors: Walter F. Sendlmeier, Felix Burkhardt, Miriam Kienast, Benjamin Weiss, Astrid Paeschke.
- License: [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/)
- Links:
    - [emodb](http://emodb.bilderbar.info/index-1280.html)
    - [github](https://github.com/audeering/datasets/tree/main/datasets/emodb)


<a id="s03"></a>
## <font color="orange"> 3. Feature extraction </font>

### <font color="gree"> 3.1 Metadata and data cleaning </font>

The Emo-DB dataset (v2.0.0) can be downloaded with the Python library [audb](https://github.com/audeering/audb): 

```python
db = audb.load("emodb", version="2.0.0", full_path=True, verbose=True)
```

The metadata (age and gender) of the speakers can be extracted with:

```python
db["files"].get(map={"speaker": ["speaker", "gender", "age"]})
```

The emotion labels can be obtained using: 
```python
db["emotion"].get()
```

There are two addition properties associated to the emotional labels: naturalness and confidence. The original EmoDB authors [[1]](#R1) treat utterances with confidence above 80% and naturalness above 60% as the reliable subset. Here we lower down these thresholds to keep more data: 70% for confidence, and 50% for naturalness.  

### <font color="gree"> 3.2 Mel-Frequency Cepstral Coefficients (MFCCs) extraction </font>

The MFCCs-extraction workflow is depicted as follows (see Ref.[[2]](#R2)):

```mermaid
graph TD
    A(["Audio signal"]) --> B["Pre-emphasis"] --> C["Framming"] --> D["Windowing \n (e.g., Hamming)"] --> E["FFT"] --> F["Mel filterbank"] --> G["DCT"] --> H(["MFCC"]) 
```

#### **Pre-emphasis**
This first step is to enhance high-frequency components of the signals. This is because speech naturally loses energy at higher frequencies. Emphasizing these frequencies will improve speech clarity and quality.

<center>
<img src="./images/origin_signal.png" alt="original-signal" width="400">

Original signal

<img src="./images/preemph_signal.png" alt="preemphasized-signal" width="400">

Pre-emphasized signal
</center>

#### **Framing**
The speech signal is divided into small duration blocks (frames) and the spectral analysis is carried out on these frames. We analyse small blocks instead of the whole speech because some characteristics like pitch and tone will change with time. The frame move forwards a short period each time (frame stride). Frame stride should be shorter than frame size. Her wee pick frame size to be 25 ms and frame stride to be 10 ms.

<center>
<img src="./images/frames.png" alt="frames" width="400">

Two examples of frame
</center>

#### **Windowing**
Each frame will be multiplied by a window (tapering) function to reduce the effect of discontinuity introduced by the framing:

```math
x_{w}[n] = x_{i}[n]\cdot w(n),
```
where x_{w}[n] is the resulting frame at index $n$, $x_{i}[n]$ is the input frame at index $n$, and $w(n)$ is the window function. In this analysis, we use the Hamming window (see [Wikipedia](https://en.wikipedia.org/wiki/Window_function)). 
<center>
<img src="./images/windowing.png" alt="windowing" width="400">

Before and after windowing
</center>

#### **Fast Fourier Transform (FFT)**
In the next step, the signal (each frame) will be transformed from time domain to frequency domain, using the Fourier Transform. FFT is a fast algorithm for doing such the transform. The brute-force approach for Discrete Fourier Transform (DFT) is slower.

#### **Mel filter bank**
Humans hear loudness differently depending on the frequency. In addition, as higher frequencies, perceived frequency resolution declines. A Mel-filterbank will divide the FFT output into frequency bands, capturing the energy level of each band. It will then highlight frequencies that are perceptually important to human hearing.

In reality, sound loudness is measured in decibel (dB), which is a log transform of power. Here, we also apply such a log transform to the output of the Mel filterbank to create a representation that more closely matches how humans perceive sound intensity:

```math
(dB) = 10 \log_{10} (P_{Mel}).
```

<center>
<img src="./images/mel_power.png" alt="mel" width="400">

Mel Energy Heatmap
</center>


#### **Discrete Cosine Transform (DCT)**
The final steps is to apply the DCT to the log Mel. This is to decorrelate the log-filterbank energies, producing the cepstral coefficients. Here I extract 16 mfcc.

<center>
<img src="./images/mfcc.png" alt="mel" width="400">

MFCC
</center>


> **Note:** The Python library librosa also offers mfcc extraction, using Hanning windowing instead of Hamming. Here I prefer doing it by myself step-by-step.

The full MFCCs are stored as input features for Deep Learning workflows. 
The means and stdevs of MFCCs (over frames), and of their first derivative (delta MFCCs), are also calculated as features for the baseline classical ML algorithm. 

## <font color="orange"> 4. Baseline: SVC </font>


I used two pipelines with and without PCA (no tuning), and examine the model performance with different values of C and gamma. Two pipelines give almost the same results (so PCA does not really help). The performance of the pipeline without PCA is given below.

<center>
<img src="./data/output/svc_without_pca_heatmaps.png" alt="mel" width="720">

Without PCA
</center>

With acoustic features only, the best test balanced accuracy is about 0.63 
(standard deviation across speakers about 0.07), and the best macro F1 is 
about 0.60. Scores near this level form a broad plateau at intermediate to 
large C and gamma between about 6.6e-4 and 1.5e-2, depending on C. 

For large gamma the model overfits: test balanced accuracy falls to about 
0.43 at gamma = 5.3e-2 and 0.17 at gamma = 0.1, where the train-test gap 
reaches about 0.83. For small C combined with small or very large gamma, 
train and test scores are both near chance (gap close to 0, test balanced 
accuracy about 0.15), so the model underfits.

A substantial gap remains in the best region (about 0.2 to 0.4), so the SVC 
fits the training speakers much better than unseen speakers. Adding gender 
and age does not improve the best score (about 0.62). Because C and gamma 
are chosen from these test scores, the best value may be slightly optimistic.


## <font color="orange"> 5. Convolutional Neural Network (CNN) </font>

###  <font color="green"> **5.1 Preparation** </font>
- Pick 2 participants (1 male + 1 female) for test set
- Pick 2 participants (1 male + 1 female) for validation set
- Perform standard normalization of mfcc data (per group)
- Time-length fixing: force all MFCC data having the same number of time frames (T). T is set to be the number of time frames where 95% of training mfcc data is shorter than or equal to.
- Compute class weights for training (the EmoDB dataset is mildly imbalanced)

### <font color="green"> **5.2 Model construction** </font>

I use both one-dim and two-dim CNN constructions for the modelling. The workflows are shown below.
<p align="center">
<img src="./images/mfcc_cnn_1d_workflow_general.png" alt="Parameterized 1D CNN workflow" width="420">
<img src="./images/mfcc_cnn_2d_workflow_general.png" alt="Parameterized 2D CNN workflow" width="420">
CNN workflows
</p> 

The diagrams use symbolic dimensions and layer parameters rather than fixed architecture values:
- B: batch size
- T: number of time frames
- F: number of MFCC coefficients
- N: number of convolutional blocks
- C₀: input channels; Cᵢ: output channels in block i
- k, s, p: convolution kernel size, stride, and padding
- q, r: pooling kernel size and stride (with axis-specific forms for 2D)
- H: hidden-layer width
- K: number of output classes

The 1D model slides filters along time only and mixes all MFCC coefficients at every step. The 2D CNN model treats the (T, F) matrix as an image and slides filters over both time and coefficient dimensions. The latter model assumes that a pattern means the same thing when shifted along the coefficient direction. In fact, MFCCs have their own meaning: $c_{i+1}$ is not simply a shifted version of $c_i$. As a rule of thumb, a 1D CNN may be better suited because it keeps separate weights for each coefficient, sees the spectral shape at every time step, and pools only over time. This is an expectation rather than a guarantee, so both architectures are evaluated. The diagrams use a configurable stack of convolutional blocks followed by a dense classifier; the block count and layer widths are parameters rather than fixed values. In the 2D classifier, the hidden linear layer is followed by dropout without an intervening ReLU; ReLU remains in the convolutional blocks.


The convolutional blocks are sketched below. The diagrams show each block as a parameterized sequence of convolution, batch normalization, ReLU, and max pooling. For a convolution that preserves the input size, the relation between an odd kernel size and padding is $\rm padding = (KS-1)/2$ (applied independently to each axis in 2D).

<p align="center">
<img src="./images/conv_block_internals_1d_vs_2d.png" alt="Parameterized 1D and 2D convolution blocks" width="600">
Convolutional block
</p>

The training uses AdamW optimizer to updates model's weights. The learning rate (`lr`) is updated with cosine scheduler (with a warmup). I run the training over about 40 epochs.

Before training, a time and frequency masking together with a gausian noise are implemented to avoid the model from memorizing (hence, reduce overfitting). Other regularizers are `weight_decay` and `lr` specified in the AdamW optimizer.

### <font color="green"> **5.3 Results and limitation** </font>

The below results are for following set of parameters
- 1D: `lr=6e-4`, `weight-decay=8e-3`, `epochs=40`
- 2D: `lr=2e-4`, `weight-decay=8e-3`, `epochs=50`

Early stopping is implemented. Other params are as default in the scripts/notebooks. 

#### **CNN 1D**

The confusion matrix and learning curves for `seed=42` are shows below

<p align="center">
<img src="./data/output/cnn_1d_confusion_matrix_lr_0.0006_w_0.008_epochs_40.png" alt="1d" width="320">
<img src="./data/output/cnn_1d_learning_curves_lr_0.0006_w_0.008_epochs_40.png" alt="1d" width="320">  
</p>

The summarized test metrics for 5 seeds (1-5) are show in the following table

| metric            | mean  | stdev |  
|-------------------|-------|-------| 
| accuracy          | 0.787 | 0.034 |
| UAR               | 0.779 | 0.038 |
| precision (macro) | 0.806 | 0.027 |
| f1 (macro)        | 0.776 | 0.039 |

The 1D CNN reaches a mean accuracy of $0.787 \pm 0.034$ and a mean unweighted average recall (UAR) of $0.779 \pm 0.038$. Macro-precision is $0.806 \pm 0.027$ and macro-F1 is $0.776 \pm 0.039$. The learning curves show that training UAR rises quickly over the first 10 epochs and levels off at about 0.95 after epoch 30. Validation UAR plateaus at about 0.77–0.81 after epoch 19, with some fluctuation between epochs. The gap of roughly 15 percentage points between training and validation UAR indicates moderate overfitting, although validation performance stays stable and does not degrade in later epochs. In the confusion matrix, sadness (16/16), disgust (14/15) and anger (23/29) are classified best. The most common errors are neutral misclassified as boredom (8 of 19), fear as happiness (6 of 15), and happiness as anger (5 of 14). The first two pairs are acoustically similar, so these confusions are plausible. Fear and happiness have the lowest recall (60% and 64%), which suggests that high-arousal emotions are harder for this model to separate.

#### **CNN 2D**

The confusion matrix and learning curves for `seed=42` are shows below

<p align="center">
<img src="./data/output/cnn_2d_confusion_matrix_lr_0.0002_w_0.008_epochs_50.png" alt="2d" width="320">
<img src="./data/output/cnn_2d_learning_curves_lr_0.0002_w_0.008_epochs_50.png" alt="2d" width="320">  
</p>

The summarized test metrics for 5 seeds (1-5) are shown in the following table

| metric            | mean  | stdev |  
|-------------------|-------|-------| 
| accuracy          | 0.740 | 0.023 |
| UAR               | 0.746 | 0.021 |
| precision (macro) | 0.770 | 0.038 |
| f1 (macro)        | 0.738 | 0.020 |

The CNN 2D model reaches a mean accuracy of $0.740 \pm 0.023$ and a mean unweighted average recall (UAR) of $0.746 \pm 0.021$. Macro-precision is $0.770 \pm 0.038$ and macro-F1 is $0.738 \pm 0.020$. The learning curves are noticeably less stable than for the 1D CNN. Both training and validation UAR fluctuate strongly until about epoch 30, with validation dropping sharply at several points (for example epochs 16 and 21). After epoch 35 the curves start settling, with training UAR at about 0.90 and validation UAR at about 0.70–0.76. The gap of roughly 0.16 between the two indicates moderate overfitting. In the confusion matrix for seed 42, sadness (15/16), neutral (17/19), disgust (12/15), happiness (11/14), and anger (21/29) are recognized best. The weakest classes are boredom (9/15) and fear (8/15). The most common errors are boredom misclassified as neutral (6 of 15) and fear as happiness (5 of 15). Overall, the 2D CNN performs a bit worse than the 1D CNN (accuracy 0.787, UAR 0.779) and has higher variance across runs. It does handle neutral speech better, with far fewer neutral-to-boredom errors.

#### **Limitations**
- **Small evaluation sets.** The test set contains only 123 samples, with 14 to 29 per class, so a few misclassified utterances noticeably change per-class results. The validation set is also small, which likely contributes to the noisy validation curves, especially for the 2D CNN.
- **Limited measure of variability.** The standard deviations reflect only random weight initialization and batch order across five seeds on a single data split. They do not capture how results would change with different speakers or a different split, so they likely underestimate the true uncertainty.
- **Single-seed diagnostics.** The learning curves and confusion matrices come from seed 42, which is not one of the five evaluation seeds. The error patterns may differ between runs.
- **Overfitting.** Training UAR reaches about $0.95$ (1D CNN) and $0.90$ (2D CNN), while validation UAR stays at about $0.77$ to $0.81$ and $0.72$ to $0.76$, a gap of roughly $0.15$. This suggests that both CNNs learn features specific to the training data. Data augmentation, stronger regularization, or different preprocessing could be tested.
- **Unequal SVC evaluation.** The SVC results come from a single grid search without repeated seeds, and the best configuration was selected using test scores. The reported value is therefore likely optimistic and has no standard deviation, which makes the comparison with the CNNs less rigorous.

In short, there is considerable room for improvement. The difference between the 1D CNN ($0.779 \pm 0.038$ UAR) and the 2D CNN ($0.746 \pm 0.021$ UAR) is within the combined variability, so there is not enough evidence at this stage to conclude that either performs better on this data. The first results do suggest, however, that both CNNs have an advantage over an SVC trained on summary statistics (mean and standard deviation) of the MFCCs and their differences, whose best balanced accuracy was $0.63$. Adding gender and age did not improve the SVC. One possible reason for the gap is that these statistics discard most of the temporal structure of the utterance, which the CNNs can exploit. The SVC also shows a larger train-test accuracy gap (about $0.21-0.38$) than the CNNs.

<a id="s-ref"></a>
## <font color="orange"> References </font>
<a id="R1">[1]</a> 
F. Burkhardt, A. Paeschke, M. Rolfes, W. Sendlmeier, and B. Weiss, 
"A database of German emotional speech," 
in Proc. Interspeech, 2005, pp. 1517–1520.

<a id="R2">[2]</a> 
L. Xia, G. Chen, X. Xu, J. Cui, Y. Gao, 
"Audiovisual speech recognition: A review and forecast," 
in Int. J. Adv. Robot. Syst., 2020, vol.17, p.1729881420976082.
