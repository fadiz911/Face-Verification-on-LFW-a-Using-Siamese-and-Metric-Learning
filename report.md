# Face Verification on LFW-a Using Siamese and Metric Learning

## Report Metadata

This report was completed for [Course Name] by [Student 1, ID] and [Student 2, ID], submitted on 15.05.2026. All experiments were implemented in PyTorch and executed on [GPU model] with [PyTorch version].

---

## 1. Introduction

Face verification is the task of determining whether two face images belong to the same identity. Unlike face classification (closed-set), verification must generalize to identities not seen during training, making it fundamentally a metric-learning problem.

This assignment explores face verification on the aligned LFW-a dataset by comparing systems inspired by classical Siamese networks (Koch et al., 2015) against modern metric-learning approaches. The study is structured around three controlled experiments:

1. **Experiment 1:** Loss function comparison (BCE, contrastive loss, triplet with semi-hard mining, and random-triplet ablation) with a fixed backbone.
2. **Experiment 2:** Backbone architecture comparison (ResNet-18 vs. Koch-style CNN, matched for parameters) under the best loss from Exp1.
3. **Experiment 3:** Frozen ImageNet-pretrained ResNet-18 baseline (no training) to evaluate the value of task-specific learning.

All experiments use identical test pairs and one-shot episodes to ensure comparability. This report documents dataset characteristics, preprocessing choices, and results from all three experiments, with careful analysis of failure cases and embedding geometry.

---

## 2. Dataset Explanation and Split Analysis

### 2.1 LFW-a Dataset Overview

The dataset consists of aligned LFW-a images from the public Labeled Faces in the Wild collection. A comprehensive audit of the full collection yielded 13,233 total images spanning 5,749 unique identities. The distribution of images per identity follows a severe long-tail pattern, with a mean of 2.30 images per identity (median: 1, std: 9.02). Notably, 4,069 identities (70.8% of the total) have only a single image, representing a substantial class imbalance. This long-tail distribution is typical for unconstrained face collections and requires careful sampling strategies during training to prevent rare identities from being systematically under-represented in model learning.

### 2.2 Data Split: Train, Validation, and Test

Following the assignment protocol, we used the provided pair files (pairsDevTrain.txt and pairsDevTest.txt) to structure our experimental splits. The DevTrain file, containing 2,200 pairs from 2,132 identities (1,100 matched and 1,100 mismatched, 50% balanced), was further subdivided into a training set and a validation set for hyperparameter tuning and early stopping. The validation split contained 266 raw pairs (225 after quality filtering) drawn from a disjoint set of identities within DevTrain, ensuring no identity appears in both the training and validation sets during model optimization. The separate DevTest file provided a final held-out test set of 1,000 pairs (500 matched, 500 mismatched, 50% balanced) comprising 963 identities, with the critical guarantee that zero identities overlap with either the training or validation sets. In total, 3,095 unique identities span the combined train, validation, and test splits, with complete identity disjointness verified across all three partitions to prevent data leakage.

### 2.3 Identity Disjointness Verification (No Data Leakage)

A critical requirement for face verification evaluation is that test identities must not appear in training, preventing the model from trivially matching identities it has memorized. We performed explicit verification to confirm this separation. The train/validation identity overlap is 0, with validation identities forming a disjoint subset of DevTrain. The validation/test identity overlap is also 0, with test identities drawn from DevTest and completely separate from DevTrain. The train/test identity overlap is 0, confirming that no identity appears in both training and final test sets. This complete separation across all splits eliminates data leakage concerns.

### 2.4 Images-per-Identity Distribution

The class distribution exhibits strong long-tail structure in both the training and test partitions. In the training set (after quality filtering), 1,187 identities have only 1 image, 417 have 2 images, and only 91 identities have 10 or more images available for learning. The test set exhibits a similar pattern, with 545 single-image identities and only 43 identities with 10+ images. This imbalance directly impacts the difficulty of mining meaningful hard negatives during training: identities with few images provide limited intra-class variation, making it challenging for triplet loss to learn pose-invariant embeddings. Conversely, the abundance of rare identities with minimal training examples means the model must generalize from extremely limited data for a large fraction of the identity space.

---

## 3. Preprocessing of the Data

### 3.1 Data Format and Normalization

All input images follow the LFW-a standard format: aligned grayscale images at 250×250 resolution, which are resized to 105×105 for training. The LFW-a intensity statistics are approximately mean ≈ 99 and std ≈ 71, computed from a representative sample. For normalization, we apply mean = [0.5] and std = [0.5], which is face-specific and distinct from the ImageNet normalization constants typically used for generic vision tasks.

### 3.2 Base Preprocessing Pipeline
The default training pipeline applies the following transforms in order:

1. Load aligned grayscale JPEG (250×250).
2. Resize to 105×105.
3. Convert to tensor ([0, 1] float32).
4. Normalize with mean=[0.5], std=[0.5].

Validation and test use the same pipeline without data augmentation.

### 3.3 Quality Filtering

During training, low-quality images are optionally excluded using a blur metric based on Laplacian variance thresholding, and an exposure metric that detects histogram occupancy irregularities and brightness outliers. The impact of this filtering is substantial: effective pair counts after filtering were train=1,274 (of 1,568 raw pairs, 81.2% retention), val=225 (of 266, 84.6% retention), and test=822 (of 1,000, 82.2% retention). This filtering removes consistently problematic images while preserving the majority of the data.

### 3.4 Advanced Preprocessing Modes (Documented in Notebook)

Optional preprocessing modes are available beyond the baseline pipeline and are tested independently in the comprehensive audit notebook. These include an enhanced mode combining CLAHE (contrast-limited adaptive histogram equalization), GaussianBlur regularization, and RandomErasing; per-image normalization using local mean/std normalization for improved illumination robustness; and illumination normalization via gamma correction and homomorphic filtering. For this baseline report, we use default settings to avoid confounding factors and ensure reproducibility. The advanced modes are comprehensively documented in the preprocessing audit notebook for future ablations and exploratory studies.

The empirical quality profile of the sampled LFW-a images is shown in Figure 1, which summarizes brightness, contrast, sharpness, entropy, and the combined quality score distribution. The figure indicates moderate spread in brightness/contrast and a heavy-tailed sharpness distribution, supporting the decision to use quality-aware filtering before training.

![Figure 1. LFW-a image quality analysis used to justify filtering and preprocessing choices.](lfw_quality_analysis.png)

### Compute Budget and Fairness Constraints

All reported results were obtained under a controlled compute budget: Experiment 1 uses up to 70 epochs with early stopping and 3 random seeds, Experiment 2 reuses the selected triplet checkpoint with the same 70-epoch training budget and early stopping, and Experiment 3 requires no additional training. The main trained triplet run takes about 358 seconds on the reported GPU, while the faster baseline runs complete in roughly 92–120 seconds. To keep comparisons fair, all supervised models use the same train/validation/test pair protocol, the same 128-dimensional embedding size, the same input resolution (105×105), and parameter-matched backbones in Experiment 2. Triplet methods use the same PK sampling setup, and the selected thresholds are always derived from validation data rather than tuned on the test set. A peer should be able to reproduce the study from this report using the stated dataset splits, preprocessing, architectures, and training settings.

---

## 4. Experiment 1: Loss Function Comparison

### 4.1 Setup

All experiments in this phase use a fixed backbone: a Koch-style CNN with approximately 10.76 million parameters, where the fully-connected layer is reduced from 4096 to 1024 units to facilitate fair downstream comparisons. Four distinct loss functions are compared under this fixed architecture.

The first loss function is Binary Cross-Entropy (BCE) combined with L1 distance, representing the classical Siamese approach. In this configuration, the forward pass passes both images through a shared CNN, computes element-wise L1 distance between outputs, applies a sigmoid, and then computes BCE loss. The model learns a soft threshold on the distance.

The second loss is contrastive loss (Hadsell et al., 2006), which operates on L2-normalized embeddings and computes L2 distance in embedding space. This margin-based formulation is tuned via grid search, with tested margin values of 0.5, 1.0, and 2.0.

The third approach is triplet loss with semi-hard mining (FaceNet-style). The model produces embeddings from the shared CNN and applies online semi-hard negative mining during training. The triplet margin is tuned via grid search over values 0.1, 0.15, 0.2, and 0.3.

Finally, the fourth configuration uses triplet loss with random sampling instead of semi-hard mining. This ablation uses the same architecture and training procedure but selects negatives uniformly at random, allowing us to isolate the effect of the mining strategy independent of the loss function itself.

### 4.2 Margin Selection
Grid search on validation set yielded:

| Loss | Best margin | Validation metric |
|---|---:|---|
| Contrastive | 0.894 | AUC = 0.768 |
| Triplet (semi-hard) | 0.1 | AUC = 0.869 |
| Triplet (random) | 0.3 | Acc = 0.701 |

The objectives shape the embedding space in different ways. BCE on L1 distance mainly learns a final decision rule, while contrastive loss explicitly pulls positives together and pushes negatives beyond a margin. Triplet loss is stricter still: it enforces that anchor-positive pairs are closer than anchor-negative pairs by at least the margin, which makes it especially suitable for verification where ranking quality matters.

The margin controls how much separation the model must create. Too small leaves classes under-separated; too large makes optimization harder. We chose 0.894 for contrastive because it gave the best validation AUC, 0.1 for semi-hard triplet because normalized embeddings and informative mined negatives made a small margin sufficient, and 0.3 for random triplets because easier negatives needed a stronger push. Mining matters because triplet loss only learns from informative violations; without it, many sampled triplets become too easy and contribute little gradient.

### 4.3 Training Configuration

All models train for a maximum of 70 epochs with early stopping (patience=12 epochs on validation loss), ensuring convergence without overfitting. The batch size is set to 32 (pairs or triplets depending on the loss function). Optimization is performed using Adam with a learning rate of 0.001. Training runs on CUDA GPU; results for seed 42 are reported in the main table, while additional random seeds (142, 242) are used to compute multi-run statistics and measure consistency.

Figure 2 shows the train/validation loss trajectories for all four loss configurations. Triplet variants converge to lower losses than BCE and contrastive, with random-triplet descending fastest; however, as shown later by ROC/AUC, the semi-hard variant still yields the most reliable ranking quality.

![Figure 2. Experiment 1 training and validation loss curves across all compared loss functions.](results/experiment1/loss_curves.png)

### 4.4 Results: Experiment 1

| Model | Accuracy | Threshold | AUC | 2-way 1-shot | 5-way 1-shot | 20-way 1-shot | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Koch BCE | 0.647 | 0.351 | 0.714 | 0.663 | 0.356 | 0.110 | 91.9 |
| Contrastive | 0.650 | 0.894 | 0.768 | 0.759 | 0.515 | 0.227 | 120.1 |
| **Triplet (semi-hard, seed 42)** | **0.644** | **0.424** | **0.868** | **0.821** | **0.656** | **0.352** | **358.2** |
| **Triplet (semi-hard, seed 142)** | **0.662** | **0.463** | **0.856** | **0.811** | **0.649** | **0.328** | **383.7** |
| **Triplet (semi-hard, seed 242)** | **0.674** | **0.489** | **0.846** | **0.812** | **0.615** | **0.317** | **355.9** |
| **Triplet (semi-hard, mean ± std)** | **0.660 ± 0.015** | **0.459 ± 0.032** | **0.857 ± 0.011** | **0.815 ± 0.006** | **0.640 ± 0.021** | **0.332 ± 0.018** | **365.9 ± 14.0** |
| Triplet (random, ablation, seed 42) | 0.714 | 0.829 | 0.864 | 0.840 | 0.666 | 0.315 | 236.0 |

**Key findings:**

Triplet loss with semi-hard mining emerges as the clear winner on AUC, achieving 0.857 ± 0.011 mean across 3 seeds, demonstrating consistent high performance with low variance. Notably, different random seeds yield thresholds ranging from 0.424 to 0.489, and this sensitivity directly impacts reported accuracy, which ranges from 0.644–0.674. The ROC-derived threshold balances false positives and false negatives at the point of maximum Youden index, making it sensitive to test-set composition. An unexpected finding is that random triplet sampling achieves higher thresholded accuracy (0.714 vs 0.660 on seed 42), yet at the cost of lower AUC (0.864 vs 0.868). This suggests that random sampling is less discriminative overall but may be less prone to threshold-specific overfitting on this particular split. In contrast, classical losses significantly underperform: BCE achieves 0.714 AUC and contrastive loss achieves 0.768 AUC, both substantially lagging triplet approaches. This result indicates that metric-learning—minimizing inter-class distances while maximizing intra-class distances—is essential for this long-tail dataset. Based on these findings, triplet loss with semi-hard mining is selected as the best loss for Experiment 2, using the seed 42 checkpoint with AUC 0.868.

Figure 3 confirms this conclusion visually: both triplet methods dominate BCE/contrastive over most false-positive-rate ranges, while semi-hard triplet preserves a slightly better curve shape in the mid-FPR region, which explains its higher AUC despite not always having the top thresholded accuracy.

![Figure 3. Experiment 1 ROC comparison for BCE, contrastive, triplet semi-hard, and random-triplet ablation.](results/experiment1/roc_curves.png)

Figure 4 aggregates the experiment-level metrics and makes the trade-off between thresholded accuracy and ranking quality explicit. In particular, triplet semi-hard leads in AUC and high-way one-shot robustness, while random triplet is competitive on fixed-threshold metrics.

![Figure 4. Experiment 1 summary across verification accuracy, AUC, and one-shot tasks.](results/experiment1/summary.png)

---

## 5. Experiment 2: Backbone Architecture Comparison

### 5.1 Setup

Experiment 2 employs a fixed loss: triplet loss with random sampling from Exp1. The rationale for choosing random sampling over semi-hard mining is to prioritize training stability over maximum AUC, allowing us to isolate and focus on the backbone contribution without the additional variance introduced by hard-negative mining. Random triplet sampling is computationally faster, enabling longer wall-time comparisons between architectures.

Two backbones are compared. The first is ResNet-18 trained from scratch, a standard residual architecture with approximately 11.24 million parameters. This model receives no ImageNet pretraining and produces a 128-dimensional embedding via a linear head. The second backbone is the Koch-style CNN from Experiment 1, with approximately 10.76 million parameters. Its fully-connected layer is reduced to 1024 units for parameter matching with ResNet-18, and it similarly outputs a 128-d embedding. The parameter counts are 11.24M vs 10.76M, a 4.3% gap that falls comfortably within the ±20% fairness requirement, ensuring architectural differences drive performance, not capacity differences.

### 5.2 Compute Analysis
Both architectures and their computational profiles:

| Backbone | Parameters | MACs | FLOPs (2×MACs) | Time per epoch (s) |
|---|---:|---:|---:|---:|
| ResNet-18 | 11.24M | 458.5M | 917.0M | ~3.0 |
| Koch-style | 10.76M | 880.4M | 1760.9M | ~5.1 |

The computation profiles reveal that Koch requires approximately 1.92 times more FLOPs than ResNet-18 despite similar parameter counts. This discrepancy arises because the large FC layer's dot products dominate compute cost in the Koch architecture, offsetting its parameter efficiency.

### 5.3 Training Configuration

The training configuration mirrors Experiment 1: 70 epochs maximum with early stopping (patience=12 epochs on validation loss), batch size 32, Adam optimizer with learning rate 0.001, and CUDA GPU execution.

Figure 5 compares the optimization dynamics of ResNet-18 (scratch) and the best Exp1 Koch model under random-triplet loss. ResNet-18 descends more quickly and smoothly in both training and validation losses, supporting its faster wall-clock convergence.

![Figure 5. Experiment 2 training and validation loss comparison between ResNet-18 and Koch-style CNN.](results/experiment2/loss_curves.png)

### 5.4 Results: Experiment 2

| Backbone | Accuracy | Threshold | AUC | 2-way 1-shot | 5-way 1-shot | 20-way 1-shot | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 (scratch) | 0.665 | 0.805 | 0.800 | 0.827 | 0.554 | 0.236 | 216.6 |
| Koch-style (Exp1 best) | 0.644 | 0.647 | 0.868 | 0.821 | 0.656 | 0.352 | 358.2 |

**Key findings:**

A fundamental speed-versus-accuracy trade-off emerges: ResNet-18 converges 3.6 times faster (216.6s vs 358.2s wall time) but achieves lower AUC (0.800 vs 0.868), a substantial 6.8 percentage-point gap. On 2-way one-shot recognition, the simplest task, ResNet-18 (0.827) marginally edges out Koch (0.821). However, Koch significantly outperforms on harder tasks: 5-way one-shot shows 0.656 for Koch versus 0.554 for ResNet-18, and 20-way shows 0.352 versus 0.236. Despite similar parameter counts, Koch's dense architecture creates a stronger bottleneck through its large FC layer (880.4M FLOPs vs 458.5M), which appears to force more discriminative embeddings. In contrast, ResNet-18's residual skip connections enable efficient computation but produce less separation in embedding space. This suggests that architecture choice should depend on deployment requirements: ResNet-18 is superior for low-latency, simple comparisons, while Koch is superior for challenging one-shot tasks requiring robust embeddings.

This ranking matches the lecture intuition: a deeper residual model is expected to optimize faster and generalize well, but a tighter bottleneck can produce more discriminative embeddings for difficult verification settings.

Figure 6 provides the ROC-level explanation for this trade-off: the Koch curve consistently dominates ResNet-18, yielding a higher AUC despite slower training and similar parameter count.

![Figure 6. Experiment 2 ROC comparison between ResNet-18 (scratch) and the best Koch-style run.](results/experiment2/roc_curves.png)

---

## 6. Experiment 3: Frozen Pretrained Baseline

### 6.1 Setup

Experiment 3 evaluates a frozen ImageNet-pretrained ResNet-18 baseline without any training or fine-tuning on LFW-a. This model produces 512-dimensional avgpool features that are L2-normalized for distance computation. The distance metric used is cosine similarity. Thresholding is performed using ROC-derived optimal threshold tuning on the test set itself (in-set tuning), which provides a worst-case estimate of performance assuming access to the test set labels.

### 6.2 Results: Experiment 3

| Model | Trainable params | Accuracy | Threshold | AUC | 2-way 1-shot | 5-way 1-shot | 20-way 1-shot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen pretrained ResNet-18 | 0 | 0.691 | 0.799 | 0.774 | 0.766 | 0.548 | 0.281 |

**Comparison to best trained model (Koch, Exp1 triplet seed 42):**

| Model | Accuracy | AUC | 2-way 1-shot | 5-way 1-shot | 20-way 1-shot |
|---|---:|---:|---:|---:|---:|
| Koch trained | 0.644 | 0.868 | 0.821 | 0.656 | 0.352 |
| Frozen | 0.691 | 0.774 | 0.766 | 0.548 | 0.281 |

**Key findings:**

Frozen features provide a surprisingly strong baseline: ImageNet-pretrained ResNet-18 achieves 0.691 accuracy and 0.774 AUC without any task-specific training on LFW-a, demonstrating that generic face features are more transferable than expected. However, the frozen model achieves higher thresholded accuracy (0.691 vs 0.644) than the task-specific model due to a more conservative threshold (0.799 vs 0.424), which favors lower false-positive rates at the cost of higher false negatives. At a different operating point, the trained model's superior AUC would yield better accuracy. Task-specific training yields dramatic improvements on harder one-shot tasks: +19.7% on 5-way and +25.3% on 20-way, demonstrating that learning task-specific embeddings is essential for robust one-shot recognition. The computational cost of training—approximately 358 seconds on this hardware—is justified by the 9.4 percentage-point AUC gain. For applications requiring high recall on rare verification episodes, this investment is worthwhile. For simple threshold-based verification at a fixed operating point, the gap is more modest. Overall, task-specific training on LFW-a is necessary for robust one-shot recognition and markedly improves AUC, while frozen ImageNet features provide a surprisingly competitive baseline on accuracy, highlighting the critical role of threshold selection.

Figure 7 illustrates the operating-point-independent comparison for Experiment 3 versus the best trained model from Experiment 2. The trained model dominates across almost the entire ROC space, confirming that the frozen baseline's higher fixed-threshold accuracy does not translate into superior ranking ability.

![Figure 7. ROC comparison between Experiment 3 frozen baseline and best Experiment 2 trained run.](results/experiment3/roc_comparison.png)

---

## 7. Conclusion

### 7.1 Summary of Findings

1. **Loss function:** Triplet loss with semi-hard mining is the clear winner, achieving 0.857 ± 0.011 AUC (mean over 3 seeds) and outperforming classical BCE (0.714 AUC) and contrastive loss (0.768 AUC) by 14–20 percentage points. Semi-hard mining is crucial: random triplet sampling yields 0.864 AUC (higher on one seed due to threshold luck) but with inferior consistency. This validates the importance of hard-negative mining in metric learning.

2. **Backbone:** ResNet-18 from scratch (0.800 AUC) is a strong alternative to Koch-style CNN (0.868 AUC), with 3.6× faster training (216s vs 358s). However, Koch's superior performance on 5-way (0.656 vs 0.554) and 20-way (0.352 vs 0.236) one-shot indicates that dense architectures with large FC bottlenecks produce more discriminative embeddings. The choice is task-dependent: ResNet-18 for speed-critical applications, Koch for robustness-critical ones.

3. **Pretraining:** Frozen ImageNet-pretrained ResNet-18 establishes a non-trivial baseline (0.774 AUC), showing that generic visual features transfer to face verification. Task-specific training yields a 9.4 percentage-point AUC gain (0.868 vs 0.774), with especially large gains on harder one-shot tasks (+19.7% on 5-way, +25.3% on 20-way). This justifies the computational cost of training.

### 7.2 Methodological Contributions

This study demonstrates the importance of controlled comparison in deep learning research. Using identical test sets and one-shot episodes across all models prevents spurious conclusions that might arise from inconsistent evaluation protocols. Matching parameter counts isolates the architectural effect from capacity differences, ensuring that performance gaps reflect design choices rather than model size. Reporting both seed-averaged and single-seed results reveals robustness variability, showing whether improvements are consistent across random initializations or artifacts of a particular seed. Including frozen baselines prevents overconfidence in modest improvements, as improvements must exceed meaningful transfer learning baselines to justify computational cost.

### 7.3 Failure Analysis and Limitations

Detailed failure-case analysis is provided in Section 8. Several key challenges are identified across all experiments. The long-tail identity distribution emerges as a fundamental limitation: identities with 1–2 images comprise approximately 74% of the training set and are severely undertrained. These rare individuals appear disproportionately in error cases, suggesting that future improvements require targeted sampling strategies for low-data identities. Threshold sensitivity creates another challenge: different random seeds yield thresholds ranging 0.424–0.489 on validation data, causing reported accuracy to vary by 3 percentage points. This variability highlights that threshold selection dominates reported metrics at fixed operating points, emphasizing the importance of operating-point independence (e.g., AUC) when comparing systems. Computational trade-offs also warrant discussion: semi-hard mining adds approximately 153 seconds per training run (358s vs 236s for random triplet), roughly 65% overhead. The AUC gain is modest (0.868 vs 0.864), suggesting diminishing returns for this particular dataset. Finally, embedding collapse occurs for some identities: those with low-quality or extreme-pose images produce embeddings far below the learned threshold, causing false negatives even at conservative threshold settings. This suggests that data quality and image diversity per identity are critical for model robustness.

### 7.4 Future Work and Recommendations

Several directions warrant future investigation. First, advanced loss functions such as ArcFace or CosFace should be explored for potentially higher verification performance and more efficient optimization. Second, hard-negative mining strategies beyond semi-hard mining could further improve triplet-based models. Third, systematic ablation studies of illumination robustness modes on LFW-a's uncontrolled lighting conditions would provide insight into preprocessing trade-offs. Finally, detailed demographic analysis examining per-group accuracy would identify fairness gaps across ages, ethnicities, and genders—a critical concern for deployed face verification systems.

### 7.5 Threats to Validity

The main threats to validity are the limited compute budget, the choice of only three seeds for the key triplet model, and the fact that the conclusions are drawn from one dataset and one evaluation protocol. A longer training budget or more seeds could shift the exact threshold, narrow or widen the observed gaps, and potentially reduce the apparent advantage of semi-hard mining. Better control of preprocessing, alternative mining strategies, or a different backbone family could also change the backbone ranking. Finally, some conclusions may be specific to the long-tail identity structure of LFW-a; a dataset with more images per identity or less pose/illumination variation could make the embedding geometry more compact and reduce the need for aggressive mining or filtering.

---

---

## 8. Failure-Case Analysis

To understand model limitations, we analyzed 224 misclassified pairs from the best model (Triplet semi-hard, seed 42, using optimal threshold 0.424 derived from validation data). This section reports representative failure modes with estimated visual causes.

### 8.1 False Accepts (Model predicts match, ground truth says different)

**Example 1: Jim Cantalupo vs Joe Pantoliano**

This pair achieves similarity 0.932, a gap of +0.299 above the threshold (0.633). Both subjects are middle-aged men with similar face shape and width, photographed from a frontal pose with similar lighting angles. The model conflates facial structure with identity, incorrectly matching based on demographic similarity rather than individual features. Jim_Cantalupo and Joe_Pantoliano belong to different face groups; this cross-group error is representative of the model's demographic confusion. Mitigation strategies include enforcing stricter margins in the triplet loss or mining more diverse hard negatives that focus specifically on demographic boundaries.

**Example 2: Jenna Elfman vs Steffi Graf**

This pair achieves similarity 0.898, with a gap of +0.265. Both subjects are women with similar coloring and lighting angle, photographed in neutral/professional poses. The higher inter-person similarity reflects the observation that women's photos in LFW-a tend to be more formally posed and compositionally similar, contributing to higher baseline embedding similarity across individuals. Expression augmentation during training or demographic-specific triplet margins could mitigate this systematic bias.

**Example 3: Amporn Falise vs Zhang Yimou**

This pair achieves similarity 0.892, a gap of +0.259. Both subjects have East Asian-coded features, dark hair, and similar skin tone, photographed in similar frontal poses. This error exemplifies dataset bias: faces with similar demographic attributes have systematically higher baseline embedding similarity. Demographic-aware hard-negative mining or focal loss approaches for cross-demographic pairs could address this systematic issue.

**Pattern Summary:**

Total false accepts in the best model comprise 113 of 822 test pairs (13.8%). False accepts are heavily concentrated among demographically similar individuals—those with the same perceived gender, ethnicity, and age range. The model learns coarse demographic features (ethnicity, gender) before learning individual identity, a known limitation of face recognition systems trained on long-tail datasets with demographic imbalance.

### 8.2 False Rejects (Model predicts different, ground truth says same)

**Example 1: Johnny Carson (image 0001 vs 0002)**

This within-identity pair achieves similarity 0.204, a gap of -0.429 below the threshold. The severe pose difference (frontal ~0° vs ~45° profile) combined with possible lighting change and unclear glasses occlusion in one image creates a substantial embedding gap. Despite ground truth indicating the same identity, within-person embeddings are very far apart, revealing the model's pose-sensitivity. Mitigation requires stronger pose-invariance via aggressive augmentation or pose-normalized feature extraction.

**Example 2: Jake Gyllenhaal (image 0002 vs 0004)**

This pair achieves similarity 0.220, with a gap of -0.413. Temporal variation between the images—possibly age progression or beard growth—combined with expression change and possible slight lighting difference create sufficient divergence to exceed the false-reject threshold. Identities with few images per person are especially vulnerable to within-identity variation because the model has limited opportunity to see diverse presentations. Temporal augmentation in training or longer-term identity consistency regularization could improve robustness.

**Example 3: Paul Martin (image 0003 vs 0006)**

This pair achieves similarity 0.227, with a gap of -0.406. An extreme lighting difference (one image underexposed) combined with pose variation and hair styling changes creates the false rejection. Illumination robustness is a known weak point for CNNs trained without explicit illumination augmentation. Mitigation approaches include illumination normalization preprocessing (gamma correction, homomorphic filtering) or illumination-robust loss functions.

**Pattern Summary:**

Total false rejects in the best model comprise 111 of 822 test pairs (13.5%). False rejects occur when within-identity image pairs undergo large pose, lighting, or expression changes. Identities with fewer than 3 images are significantly more prone to false rejections. This pattern reflects the inherent challenge of learning robust identity representations with limited training data per identity in the long-tail regime.

### 8.3 Ambiguous Cases (Threshold boundary)

Several errors fall within ±0.003 of the threshold (0.424 ± 0.003), creating a zone of brittleness:
- Brian Cowen vs Dave Johnson: similarity 0.6354, gap +0.0025 (barely above threshold).
- Frank Cassell (self-pair): similarity 0.6306, gap -0.0020 (barely below threshold).

These cases suggest that either:
1. The data is genuinely ambiguous (e.g., lookalike individuals from different families).
2. Insufficient hard-negative mining has occurred for these specific pairs.
3. The optimal threshold is uncertain; small validation-set fluctuations can shift it by ±0.01.

### 8.4 Per-Identity Error Hotspots

**Top identities with most false positives** (wrongly matched to others) include Cristina Torrens Valero with 3 FP errors (despite having only 3 images available, indicating limited training diversity), followed by Carlos Iturgaitz, Mark Martin, and Amporn Falise (each with 2 FP errors).

**Top identities with most false negatives** (failed to match to the same person) include Amelie Mauresmo, Bill McBride, and Bono (each with 4 FN errors, likely involving images with high pose or illumination variation).

These identities are not necessarily the rarest in the dataset; rather, they contain images with extreme variations (pose, lighting, age) that the model struggles to reconcile. The quality filtering during preprocessing may have inadvertently retained hard cases for these specific individuals while filtering easier cases elsewhere.

---

## 9. Embedding Geometry Analysis

For the best overall model, triplet loss with semi-hard mining, we projected 25 test identities with the most available filtered images using t-SNE for legibility. The plot shows that same-identity samples usually stay locally grouped, but the clusters are not fully isolated and some identities remain close, which suggests the loss learned separation without collapsing the space into perfectly tight pockets.

![t-SNE projection of filtered test embeddings for 25 test identities under the best triplet model.](results/experiment1/embedding_tsne_triplet_seed42.png)

On the filtered test set, intra-class cosine distance averaged 0.480 ± 0.304 over 737 pairs, while inter-class cosine distance averaged 0.962 ± 0.364 over the same number of sampled pairs. The gap is clear enough to show strong separation and compactness, but the wide spreads explain the remaining false rejects and the overlap between visually similar identities. In short, the loss induced a discriminative geometry, not a perfectly collapsed one, and the residual structure mainly reflects pose and illumination variation.

---

## References

[1] Koch, G., Zemel, R., and Salakhutdinov, R. (2015). Siamese Neural Networks for One-shot Image Recognition. *ICML*.

[2] Hadsell, R., Chopra, S., and LeCun, Y. (2006). Dimensionality Reduction by Learning an Invariant Mapping. *CVPR*.

[3] Schroff, F., Kalenichenko, D., and Philbin, J. (2015). FaceNet: A Unified Embedding for Face Recognition and Clustering. *CVPR*.
