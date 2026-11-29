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
5. [Convolutional neural network (NCC)](#5-convolutional-neural-network-cnn)  
    5.1 [Preparation](#51-preparation)  
    5.2 [Model construction](#52-model-construction)  
    5.3 [Results and limitation](#53-results-and-limitation)  

    [References](#references)
      
***
<a id="s01"></a>
## <font color="orange"> 1. Objective </font>

The objective of this project is to build and compare machine learning and deep learning systems that automatically recognize human emotions from speech audio. Using a labeled dataset of recorded utterances (with emotions such as anger, fear, happiness, and boredom), we follow two complementary approaches:
- First, as a baseline, we extract utterance-level statistical features, namely the mean and standard deviation of MFCCs and their delta coefficients, and use them to train a classical machine learning model. 
- Second, we feed the full frame-level MFCC sequences into deep learning models, which can learn temporal and spectral patterns directly from the data rather than relying on hand-crafted summary statistics.

In both approaches, we also incorporate speaker metadata, namely age and gender, alongside the acoustic features. 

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
<img src="./images/mel_power.png" alt="mel" width="400">

Mel Energy Heatmap
</center>


> **Note:** The Python library librosa also offers mfcc extraction, using Hanning windowing instead of Hamming. Here I prefer doing it by myself step-by-step.

The full MFCCs are stored as input features for Deep Learning workflows. 
The means and stdevs of MFCCs (over frames), and of their first derivative (delta MFCCs), are also calculated as features for the baseline classical ML algorithm. 

## <font color="orange"> 4. Baseline: SVC </font>


I used two pipelines with and without PCA (no tuning), and examine the model performance with different values of C and gamma. Two pipelines give almost the same results (so PCA does not really help). The performance of the pipeline without PCA is given below.

<center>
<img src="./images/svc_wo_pca.png" alt="mel" width="720">

Without PCA
</center>

The heatmaps show a best test balanced accuracy of about 0.65 (macro F1 about 0.63), reached on a broad plateau at intermediate gamma (about 2e-3 to 1e-2) and C ≥ 2. For large gamma and large C the model overfits severely: the train-test gap reaches 0.65-0.85, and test balanced accuracy drops to 0.33 at gamma ≈ 5e-2 and to chance (about 0.15) at gamma = 0.1. For small C combined with either very small or very large gamma, the model underfits and predicts near-constant classes (gap ≈ 0, test balanced accuracy ≈ 0.15). Even in the best region the gap remains about 0.35, indicating that the SVC fits the training set far better than it generalizes. Adding gender and age does not noticeably change results. Overall, performance is moderate.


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
<img src="./images/mfcc_cnn_1d_workflow_general.png" alt="1d" width="350">
<img src="./images/mfcc_cnn_2d_workflow_general.png" alt="2d" width="350">   
CNN workflows
</p> 

The number in the above diagrams:
- B: batch size (=32 in current implementation, see `make_loader` helper)
- T: number of time frames (95% length)
- F: number of MFCC coefficients (`n_mfcc`)
- C1, C2, C3: channels on three conv blocks
- H: hidden width of the first linear layer
- K: number of classes (`n_classes`)

The 1D model slides filters along time only and mixes all MFCC coefficients at every step. The 2D CNN model treats (T, F) matrix as an image and slides filters over both time and coefficients dimensions. The latter model basically assumes that a pattern means the same thing when shifting along coefficient direction. In fact, MFCCs have their own meaning, $c_{i+1}$ is not the shifted version of $c_i$. So, as a rule of thumb, 1D CNN is expected to be better than 2D CNN, as it keeps separate weights for each coefficient, sees the whole spectral shape at every step, and pools only over time. However, this is just an expectation. Therefore I run both models. Because  mfcc data is not large, the CNN I used is simple: only 3 convolutional blocks and 1 hidden FC, with relatively small-to-moderate input andd output channel counts (128/64). The layers are paired with Dropout and Batch Normalization.


The convolutional blocks are sketched in the below diagram. Note that the relation between kernel size and padding in convolution layer is $\rm padding = (KS-1)/2$. So KS should be an odd number.

<p align="center">
<img src="./images/conv_block_internals_1d_vs_2d.png" alt="1d" width="450">      
Convolutional block
</p>

The training uses AdamW optimizer to updates model's weights. The learning rate (`lr`) is updated with cosine scheduler (with a warmup). I run the training over about 40 epochs.

Before training, a time and frequency masking together with a gausian noise are implemented to avoid the model from memorizing (hence, reduce overfitting). Other regularizers are `weight_decay` and `lr` specified in the AdamW optimizer.

### <font color="green"> **5.3 Results and limitation** </font>

The below results are for following set of parameters
- 1D: `lr=8e-4`, `weight-decay=2e-3`, `epochs=40`
- 2D: `lr=2e-4`, `weight-decay=1e-3`, `epochs=50`

Other params are as default in the code. 

#### **CNN 1D**

The confusion matrix and learning curves for `seed=42` are shows below

<p align="center">
<img src="./data/output/cnn_1d_confusion_matrix_lr_0.0008_w_0.002_epochs_40.png" alt="1d" width="320">
<img src="./data/output/cnn_1d_learning_curves_lr_0.0008_w_0.002_epochs_40.png" alt="1d" width="320">  
</p>

The summarized test metrics for 5 seeds (1-5) are show in the following table

| metric            | mean  | stdev |  
|-------------------|-------|-------| 
| accuracy          | 0.784 | 0.028 |
| UAR               | 0.769 | 0.030 |
| precision (macro) | 0.800 | 0.016 |
| f1 (macro)        | 0.771 | 0.029 |

**Comment:** Over five seeds, the 1D CNN reached a test accuracy of $0.784 \pm 0.028$ and a UAR of $0.769 \pm 0.030$, with macro precision of $0.800 \pm 0.016$ and macro F1 of $0.771 \pm 0.029$. The small standard deviations show that the result is stable with respect to weight initialization and batch order. The seed-42 run shows the typical pattern: validation UAR settles around 0.78, while training UAR rises to about 0.98, which indicates a train/validation gap of about 0.2. The validation curve is noisy from epoch to epoch, consistent with a small validation set. The confusion matrix of seed 42 shows strong recognition of anger (24/29), disgust (14/15), sadness (15/16) and boredom (13/15). The main errors are neutral misclassified as boredom (8 of 19), happiness misclassified as anger (5 of 14), and a few fear, anger and boredom errors.

#### **CNN 2D**

<p align="center">
<img src="./data/output/cnn_2d_confusion_matrix_lr_0.0002_w_0.001_epochs_50.png" alt="2d" width="320">
<img src="./data/output/cnn_2d_learning_curves_lr_0.0002_w_0.001_epochs_50.png" alt="2d" width="320">  
</p>

The summarized test metrics for 5 seeds (1-5) are shown in the following table

| metric            | mean  | stdev |  
|-------------------|-------|-------| 
| accuracy          | 0.756 | 0.036 |
| UAR               | 0.729 | 0.036 |
| precision (macro) | 0.749 | 0.033 |
| f1 (macro)        | 0.728 | 0.035 |

**Comment:** Over five seeds, the 2D CNN reached a test accuracy of $0.756 \pm 0.036$ and a UAR of $0.729 \pm 0.036$, with macro precision of $0.749 \pm 0.033$ and macro F1 of $0.728 \pm 0.035$. The seed-42 plot indicates a train/validation gap is around 0.16. The validation curve is noisy from epoch to epoch, consistent with a small validation set. It is noisier than 1D case. The confusion matrix of seed 42 shows strong recognition of disgust (14/15), sadness (16/16), boredom (12/15), and anger (20/29). The main errors are neutral misclassified as boredom (12/19), anger misclassified as happiness (5/29) and disgust (4/29), fear misclassified as happiness (5/15), and happiness misclassified as anger (3/14).  

#### **Limitations**
- **Small evaluation sets.** The test set has 123 samples, with only 14 to 29 per class. The small validation set also likely contributes to the noisy validation curves.
- **Limited measure of variability.** The standard deviations reflect weight initialization and batch order on one data split. They do not show how results would change with different speakers or a different split. So the stdev estimate here is a bit oversimplified/
- **Single-seed diagnostics.** The learning curves and confusion matrices come from seed 42, which is not one of the five evaluation seeds. The error patterns may differ between runs.
- **Overfitting.** The train/validation gap suggests that the models learn features specific to the training data. Data processing, data augmentation, stronger regularization could be tested.

In short, there is considerable room for improvement. At this stage, there is not enough evidence to conclude that either the 1D or the 2D CNN performs better on this data. Nevertheless, these first results suggest that the CNNs have an advantage over an SVC trained on summary statistics (mean and standard deviation) of the MFCCs and their differences. The SVC reached a UAR of about 0.66, compared with 0.769 1D CNN and 0.729 for the 2D CNN. One possible reason is that these statistics discard most of the temporal structure of the utterance, which the CNNs can exploit.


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
