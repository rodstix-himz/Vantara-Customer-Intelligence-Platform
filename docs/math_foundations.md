# Mathematical foundations (PRD section 16)

Each item points to the code that implements it.

**Statistics & probability** - RFM and the engagement score use descriptive statistics and percentile ranks
(`src/features/build.py: engagement_score`). The churn models estimate P(churn | recency, frequency, monetary, ...) directly as their
predicted probability. Decision thresholds are picked on validation data to reach a recall target (`src/models/metrics.py: pick_threshold`).

**Linear algebra & PCA** - The feature matrix is X in R^(n x d). PCA finds the eigenvectors of the covariance matrix
Sigma = (1/n) X^T X (X centred) with the largest eigenvalues, i.e. the directions of maximum variance. It is used only to draw the 2-D
segment plot (`src/segmentation/cluster.py`).

**Logistic regression & cross-entropy** - P(y=1|x) = 1 / (1 + exp(-(w^T x + b))), trained by minimising
L = -(1/n) sum_i [ y_i log(p_i) + (1 - y_i) log(1 - p_i) ] (+ L2 penalty). The ANN and LSTM use the same loss (`binary_crossentropy`).

**Gradient descent & backpropagation** - w <- w - eta * grad L(w); the gradient is obtained with the chain rule through every layer (Adam is an
adaptive-step variant). Train vs validation loss curves are saved to `docs/figures/deep_loss_curves.png` to confirm convergence and spot over-fitting.

**Regularisation** - L2 (Ridge) penalty lambda * ||w||^2 in logistic regression and in the ANN dense layers; dropout randomly zeroes units during
training (ANN, LSTM); early stopping halts training when validation loss stops improving.

**Metrics** - Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R); ROC-AUC = area under TPR vs FPR over all thresholds.
For regression: MAE, RMSE, R2 = 1 - SS_res/SS_tot.

**Clustering** - K-Means minimises the within-cluster sum of squares (elbow plot); silhouette s = (b - a)/max(a, b); Davies-Bouldin averages the
worst cluster-similarity ratio (lower is better). Gaussian Mixtures fit soft, elliptical clusters by EM, testing K-Means' spherical assumption.

**Autoencoder** - minimises reconstruction error ||x - g(f(x))||^2; customers whose error exceeds the 99th percentile of the training error are flagged.

**SHAP** - Shapley values phi_i attribute f(x) - E[f(x)] to features so that they sum exactly; for tree models they are computed exactly (TreeExplainer).
LIME fits a sparse linear model on perturbed samples around one customer; agreement between SHAP and LIME ranking indicates a robust explanation.
