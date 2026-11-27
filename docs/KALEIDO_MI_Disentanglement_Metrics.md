# MI-based Metrics for Disentangled Representation Learning

**面向单细胞与空间组学的互信息解耦表征评价体系（应用说明 / case study）**  
**Scope:** structured multi-block latent evaluation (e.g. spatial counterfactual models). Normative API names live in the [scDICE-metrics README](../README.md#disentanglement-metrics) — not KALEIDO-specific.  
**Reference implementation:** `scdice_metrics.metrics.disentanglement` (SMI, concatMIG, specificity gap, conditional variants).  
**Version:** v1.0 | 2026-11-27

## 1. Executive summary

互信息（Mutual Information, MI）可以用于评价表征中的生物学信息保留、因子匹配、信息冗余、跨子空间泄漏和噪声鲁棒性。这些评价目标并不等价。

- **Gowri et al. (2026)**：Auxiliary MI 衡量整个 embedding 对独立生物学变量的信息保留；Noise Scaling Law 进一步量化信息容量和测量噪声敏感性。[1]
- **DRVI**：SMI、MSAS、LMS 和 MSGS 衡量单个 latent dimension 与生物学因素的匹配、覆盖及冗余，适用于 dimension-wise disentanglement。[2]
- **CellDISECT**：concatMIG 比较指定 latent subspace 与其他所有子空间的联合信息，适用于多维、预定义语义的子空间解耦。[3]
- **TarDis**：maxMIG 关注指定子空间对目标协变量的特异性；正式论文的公式与文字描述存在差异，需要明确实现版本。[4]
- **KALEIDO proposed extensions**：Conditional MI、Conditional concatMIG、normalized specificity gap 和 disentanglement noise scaling。它们是建议的扩展，尚非经过验证的 KALEIDO 实验结论。

**推荐核心组合：Target SMI + Joint Leakage SMI + concatMIG + Conditional MI + 独立 counterfactual evaluation。** 对空间解耦而言，不应将所有统计关联都视作信息泄漏。

## 2. Notation and mathematical framework

| Symbol | Definition |
|---|---|
| $X$ | Cell expression or multi-omics observations |
| $Z$ | Full latent representation |
| $z_d$ | Scalar latent dimension |
| $Z_i$ | Multidimensional latent subspace |
| $Z_{-i}$ | Concatenation of all non-target subspaces |
| $Y_j$ | Biological or technical evaluation factor |
| $W_j$ | Conditioning variables for factor $Y_j$ |
| $D$ | Number of scalar latent dimensions |
| $K$ | Number of evaluation factors / aligned subspaces, as appropriate |
| $H(Y)$ | Shannon entropy for a discrete target |
| $\eta$ | Measurement SNR, approximated by mean UMI/cell within a fixed transcriptomic assay |

Use base-2 logarithms for MI in bits throughout. For discrete $Y$:

$$
I(Z;Y)=D_{KL}(p(Z,Y)\|p(Z)p(Y))=H(Y)-H(Y\mid Z).
$$

Define target-normalized MI:

$$
S(Z,Y)=\frac{I(Z;Y)}{H(Y)}.
$$

For a nonconstant discrete target, $0\le S\le 1$. Constant targets ($H(Y)=0$) should be marked NA rather than assigned an arbitrary value. Continuous targets should generally be reported in raw MI bits, or discretized according to a prespecified protocol; differential entropy does not provide the same bounded normalization.

The MI matrix is

$$
M_{ij}=S(Z_i,Y_j),
$$

where rows may represent individual dimensions (DRVI) or multidimensional subspaces (CellDISECT/KALEIDO). The choice must be stated explicitly. The same matrix cannot, by itself, capture joint information in concatenated subspaces.

## 3. Metric catalogue

| Metric | Source | Evaluation unit | What it measures | Range / direction |
|---|---|---|---|---|
| Auxiliary MI | Gowri et al. | Full embedding × target | Information retention | bits, higher |
| SMI | DRVI | Dimension × discrete target | Fraction of target entropy explained | [0, 1], higher |
| MSAS-SMI | DRVI | Dimension–factor matrix | Best dimension per factor | [0, 1], higher |
| LMS-SMI | DRVI | Dimension–factor matrix | Optimal one-to-one alignment | [0, 1], higher |
| MSGS-SMI / MIG | DRVI / β-TCVAE | Dimension–factor matrix | Top-1 vs top-2 gap | [0, 1], higher |
| concatMIG | CellDISECT | Assigned subspace × covariate | Target retention minus joint leakage | [-1, 1], higher |
| maxMIG | TarDis | Assigned subspace × covariates | Covariate specificity | Higher; range depends on definition |
| Normalized specificity gap | Proposed | Assigned subspace × covariates | Worst competing normalized MI | [-1, 1], higher |
| Conditional MI / C-SMI | Standard MI / proposed usage | Subspace × target given controls | Additional information beyond controls | bits / [0, 1], task dependent |
| Conditional concatMIG | Proposed | Assigned subspace × conditional target | Conditional retention minus joint leakage | [-1, 1], higher |
| Total Correlation (TC) | β-TCVAE / FactorVAE | Set of dimensions or subspaces | Joint statistical dependence | ≥ 0, lower only when independence is intended |
| Information capacity $\mathcal I_{\max}$ | Gowri et al. | Model × task | Fitted asymptotic MI at fixed training conditions | bits, higher |
| Noise sensitivity $\bar\eta$ | Gowri et al. | Model × task | SNR scale near information saturation | SNR units, lower |
| UMI90 | Gowri et al. | Model × task | Depth to achieve 90% of fitted capacity | UMI/cell, lower at comparable capacity |

## 4. Auxiliary MI and SMI

### 4.1 Auxiliary Mutual Information (Gowri et al., 2026)

$$
\operatorname{AuxMI}(Z,Y)=I(Z;Y).
$$

The auxiliary signal is withheld from representation training, then probed on held-out data. The metric measures how much of the signal can be recovered from the embedding. Gowri et al. use a neural MI estimator capable of handling high-dimensional and continuous auxiliary signals. The original paper evaluates spatial neighbor expression, clonal neighbor expression, protein abundance, and developmental time.

A high AuxMI does not imply disentanglement: the same signal may be duplicated across multiple branches. If $Y$ is already an encoder input or a supervised label, MI still measures recoverability, but it is no longer an independent auxiliary-information test.

### 4.2 SMI (Scaled Mutual Information, DRVI)

$$
\operatorname{SMI}(z_d,Y_j)=\frac{I(z_d;Y_j)}{H(Y_j)}.
$$

DRVI uses similarity functions between latent dimensions and annotated biological processes, then aggregates the scores. For categorical labels, its discrete evaluation can use one-vs-rest binary indicators. Match the official binning, target encoding, normalization and package version when reproducing published scores.

For subspace-level evaluation, extend the same target-normalized definition to $S(Z_i,Y_j)$, using a genuinely multivariate estimator. Do not compute joint MI by summing single-dimension MI:

$$
I([z_1,z_2];Y)\ne I(z_1;Y)+I(z_2;Y)
$$

in general, due to redundancy and synergy.

## 5. DRVI: dimension-wise disentanglement

### 5.1 MSAS — Most Similar Averaging Score

$$
\operatorname{MSAS}=\frac1K\sum_{j=1}^{K}\max_d M_{dj}.
$$

Measures **coverage**: each biological factor should be captured by at least one dimension. It permits the same dimension to explain multiple factors, and does not directly penalize redundant information.

### 5.2 LMS — Latent Matching Score

For $D\ge K$:

$$
\operatorname{LMS}=\frac1K\max_{\pi\ \mathrm{injective}}\sum_{j=1}^{K}M_{\pi(j),j}.
$$

Finds the optimal one-to-one assignment using Hungarian/bipartite matching. This discourages multiple unrelated factors from relying on the same dimension. It does not necessarily penalize complete redundancy across many dimensions. The official implementation averages the matched pairs; when dimensions are fewer than factors, specify whether unmatched factors are excluded (matched-pair mean) or scored as zero (coverage-penalized extension).

### 5.3 MSGS — Most Similar Gap Score / MIG

$$
\operatorname{MSGS}=\frac1K\sum_{j=1}^{K}(M_{(1),j}-M_{(2),j}).
$$

$M_{(1),j}$ and $M_{(2),j}$ denote the largest and second-largest scores for factor $j$. With SMI as the similarity function, MSGS corresponds to the classical Mutual Information Gap (MIG), subject to the same target encoding and estimator.

MIG measures **information concentration** and penalizes redundancy across the two strongest dimensions. It does not directly penalize a single dimension encoding multiple factors.

### 5.4 Example

| | C | M | P |
|---|---:|---:|---:|
| $z_1$ | 0.9 | 0.9 | 0.2 |
| $z_2$ | 0.3 | 0.2 | 0.8 |
| $z_3$ | 0.2 | 0.3 | 0.2 |

- MSAS = (0.9 + 0.9 + 0.8)/3 = 0.867
- LMS = (0.9 + 0.3 + 0.8)/3 = 0.667
- MIG = (0.6 + 0.6 + 0.6)/3 = 0.600

The different aggregation rules expose different problems in the same matrix. Values are illustrative, not empirical.

### 5.5 When to use DRVI metrics

- Compare unsupervised models such as DRVI, ICA, PCA, MOFA or scVI at dimension level.
- Evaluate interpretability of individual dimensions within a KALEIDO branch as a secondary analysis.
- Do not require one scalar dimension to encode an entire spatial niche, since the niche may consist of multiple independent or correlated gene programs.

These metrics depend on the chosen coordinate basis. Rotating an embedding within a subspace can change dimension-wise MIG/LMS while preserving the information in the whole subspace.

## 6. CellDISECT: concatMIG

CellDISECT defines **Concatenated Mutual Information Gap** for covariate-specific representations [3]:

$$
\operatorname{concatMIG}=\frac1K\sum_{i=1}^{K}\frac{I(Z_i;Y_i)-I(Z_{-i};Y_i)}{H(Y_i)}.
$$

Report both constituents:

$$
R_i=S(Z_i,Y_i),\qquad L_i=S(Z_{-i},Y_i),\qquad G_i=R_i-L_i.
$$

- $R_i$: Target information retention (higher is better).
- $L_i$: Joint non-target information leakage (lower if exclusivity is desired).
- $G_i$: Covariate-specific information gap.

Include the residual subspace in $Z_{-i}$ when evaluating leakage unless there is a documented reason to exclude it. The residual branch need not have an assigned target of its own.

For discrete targets, concatMIG lies in [-1, 1]. A negative value means that the concatenated non-target branches contain more information about the covariate than the assigned branch. A zero can mean total redundancy or complete information collapse, so retention and leakage must also be reported separately.

### 6.1 Why concatenation matters

By monotonicity of exact MI:

$$
I(Z_{-i};Y_i)\ge\max_{j\ne i} I(Z_j;Y_i).
$$

ConcatMIG can reveal leakage distributed across non-target subspaces. For example, two non-target variables may encode an XOR-like signal jointly although their individual MI with the target is zero. However, synergy requiring the *target* and non-target subspaces jointly may remain undetected. Evaluate full embedding MI as an additional diagnostic.

### 6.2 Interpretation through the chain rule

$$
I(Z_i;Y_i)-I(Z_{-i};Y_i)
=I(Z_i;Y_i\mid Z_{-i})-I(Z_{-i};Y_i\mid Z_i).
$$

This expresses the gap as a difference in incremental information. It is not a full partial information decomposition (PID).

## 7. TarDis: maxMIG and subspace specificity

TarDis reports a metric named Maximum Mutual Information Gap (maxMIG) [4]. There is a reproducibility issue: Equation 44 in the published paper places the maximum **outside** the difference:

$$
\operatorname{maxMIG}_{\mathrm{Eq44}}=\frac1K\sum_i\frac{\max_{j\ne i}[I(Z_i;Y_i)-I(Z_i;Y_j)]}{H(Y_i)}.
$$

Algebraically, this subtracts the **minimum** competing MI. The accompanying text describes subtracting the **highest** competing MI:

$$
\operatorname{maxMIG}_{\mathrm{text}}=\frac1K\sum_i\frac{I(Z_i;Y_i)-\max_{j\ne i}I(Z_i;Y_j)}{H(Y_i)}.
$$

The two are not equivalent for three or more covariates. The official implementation was not verified for this note; therefore neither expression should be presented as a confirmed implementation of the reported TarDis scores.

### 7.1 Recommended extension: normalized specificity gap

For KALEIDO, use an explicitly named, target-normalized row-wise metric:

$$
\operatorname{NSG}_i=M_{ii}-\max_{j\ne i}M_{ij},\qquad
\operatorname{NSG}=\frac1K\sum_i\operatorname{NSG}_i.
$$

**NSG is a proposed evaluation convention, not the published TarDis maxMIG.** The normalization is applied separately to each target, avoiding raw MI comparisons between covariates of different entropy. Its range is [-1, 1] for nonconstant discrete targets. TarDis's own denominator does not in general guarantee this range when target entropies differ.

| | concatMIG | NSG / text-inspired specificity gap |
|---|---|---|
| Fixed object | Target covariate (column) | Latent subspace (row) |
| Competitor | All other subspaces jointly | Strongest other covariate |
| Primary question | Is target information stored elsewhere? | Does the target branch encode other covariates? |
| Main limitation | Correlated covariates may create unavoidable leakage | Pairwise competition misses joint non-target dependence |

## 8. Why multiple metrics are needed

Assume independent balanced binary factors C, M, P. The following toy representations have exact information scores. For this example only, each whole branch is treated as a factor for the DRVI-style matrix aggregations.

| Representation | Full SMI | MSAS | LMS | MIG | concatMIG | NSG |
|---|---:|---:|---:|---:|---:|---:|
| Perfect: $Z_c=C,Z_m=M,Z_p=P$ | 1 | 1 | 1 | 1 | 1 | 1 |
| All branches encode all factors | 1 | 1 | 1 | 0 | 0 | 0 |
| $Z_c=(C,M),Z_m=\mathrm{const},Z_p=P$ | 1 | 1 | 2/3 | 1 | 1/3 | 1/3 |
| All branches constant | 0 | 0 | 0 | 0 | 0 | 0 |

The mixed case exposes a limitation of MIG: every factor is concentrated in one branch, but two factors share the same branch. All-zero representations demonstrate why leakage alone is insufficient.

**Informativeness, completeness, modularity and functional intervention validity are distinct properties.** No single metric guarantees all of them.

## 9. Conditional Mutual Information for correlated biological factors

### 9.1 Definition

$$
I(Z;Y\mid W)=H(Y\mid W)-H(Y\mid Z,W).
$$

For a discrete target with positive conditional entropy, define:

$$
\operatorname{C\text{-}SMI}(Z,Y\mid W)=\frac{I(Z;Y\mid W)}{H(Y\mid W)}.
$$

Conditional MI measures the extra target information in a representation after accounting for selected observed variables. It is not itself a causal effect or proof of disentanglement.

### 9.2 KALEIDO-SCM motivation

Consider an assumed structure:

```mermaid
graph LR
  P[Perturbation] --> M[Niche]
  P --> C[Cell state]
  M --> C
```

If disease condition P changes local microenvironment M, then $I(Z_m;P)>0$ may reflect genuine biology, not necessarily leakage. Under an appropriate evaluation definition, $I(Z_m;P\mid M)$ assesses residual P information beyond an observed M proxy.

| Metric | Example question |
|---|---|
| $I(Z_m;M\mid C,P)$ | Does niche embedding retain extra niche information beyond cell type and condition? |
| $I(Z_m;P\mid M)$ | Does niche embedding encode condition beyond the measured niche? |
| $I(Z_c;M\mid C,P)$ | Is there residual niche information beyond the defined cell-state and condition proxies? |
| $I(Z_p;P\mid C_0)$ | Does perturbation branch encode condition beyond baseline cell identity? |
| $I(Z_i;B\mid C_0,P)$ | Is technical batch recoverable beyond baseline identity and condition? |

$C_0$ denotes a baseline identity or pre-treatment covariate; it should not automatically be replaced with post-treatment state. Choose conditioning sets using the intended causal graph and estimand. Conditioning on mediators or colliders can block real effects or induce spurious association. In nested or perfectly confounded covariates, conditional entropy may be near zero; report NA and the overlap limitation.

### 9.3 Proposed Conditional concatMIG

$$
\operatorname{C\text{-}concatMIG}=\frac1K\sum_i\frac{I(Z_i;Y_i\mid W_i)-I(Z_{-i};Y_i\mid W_i)}{H(Y_i\mid W_i)}.
$$

This is a candidate extension of CellDISECT's metric. It evaluates information assignment beyond selected biological or technical covariates. Validate on synthetic data with a known causal graph, then compare against unconditional scores. Do not claim that low conditional leakage alone establishes a correct SCM or valid counterfactuals.

## 10. Total Correlation and latent independence

For scalar dimensions or defined groups:

$$
\operatorname{TC}(Z_1,\ldots,Z_K)=D_{KL}\left(p(Z_1,\ldots,Z_K)\middle\|\prod_i p(Z_i)\right).
$$

TC measures joint statistical dependence, unlike pairwise MI. With two variables TC equals MI. It can be estimated using density-ratio or other multivariate methods and is used in β-TCVAE/FactorVAE-style learning [5, 6].

Low TC is only beneficial where the modeling objective actually requires independence. In an SCM with dependent mechanisms, enforcing unconditional independence of observed or endogenous states can remove meaningful signal. Consider conditional dependence or exogenous residual independence only if justified by the model. TC is an optional diagnostic, not a primary KALEIDO score.

## 11. Noise Scaling Law and disentanglement robustness

### 11.1 Original noise scaling law

Gowri et al. [1] fit the dependence of auxiliary MI on measurement signal-to-noise ratio:

$$
\mathcal I(\eta)=\mathcal I_{\max}-\frac12\log_2\left(\frac{\eta/\bar\eta+1}{\eta/\bar\eta+2^{-2\mathcal I_{\max}}}\right).
$$

- $\mathcal I_{\max}$: Fitted maximum information capacity at fixed sample size and training conditions.
- $\bar\eta$: Noise sensitivity; at $\eta=\bar\eta$, the information deficit is at most 0.5 bits.
- UMI90: SNR expressed in UMI/cell required for 90% of fitted capacity.

The inverse function is

$$
\eta(\mathcal I)=\bar\eta\frac{2^{2\mathcal I}-1}{2^{2\mathcal I_{\max}}-2^{2\mathcal I}}.
$$

Under the molecular undersampling model, $\eta\propto\mathrm{UMI/cell}$. The paper reports 233 fitted curves across three modalities and an average $R^2=0.967\pm0.004$; the result concerns MI, not arbitrary disentanglement scores. The fitted parameters are effective quantities, and extrapolation beyond observed SNR needs uncertainty estimates.

### 11.2 Proposed Disentanglement Noise Scaling

For each target branch, use raw MI curves first:

$$
R_i^{\mathrm{bits}}(\eta)=I(Z_i(\eta);Y_i),\qquad
L_i^{\mathrm{bits}}(\eta)=I(Z_{-i}(\eta);Y_i).
$$

Fit the original noise scaling law separately to retention and leakage **only if** the observed curves are compatible with its shape. Compute the normalized gap afterward:

$$
G_i(\eta)=\frac{R_i^{\mathrm{bits}}(\eta)-L_i^{\mathrm{bits}}(\eta)}{H(Y_i)}.
$$

Do not assume that a difference of two logarithmic curves also follows the same law. Leakage may behave nonmonotonically. Report raw curves, confidence intervals and goodness of fit; only report fitted capacities when identifiable. A high robustness score is not desirable if the target capacity is very low, and low leakage at low UMI may simply be caused by information collapse.

### 11.3 Recommended spatial benchmark

- Molecular downsampling: 100%, 75%, 50%, 25%, 10%, 5% of original per-cell counts; preserve coordinates, evaluation targets and original patient splits. Use a separate seeded molecule-sampling operation for each replicate.
- Evaluate two protocols separately: retrain at each quality level (learning under noise) and apply a fixed pretrained model to noisy inputs (inference robustness).
- Compare cell-autonomous encoders, graph encoders and the full KALEIDO model; include a no-spatial-aggregation ablation.
- Use fixed high-quality external evaluation targets, not labels regenerated at each noise level. Avoid giving full-depth inputs to an auxiliary encoder unless that is explicitly part of the comparison.
- Report mean UMI/cell, panel size, full MI, target MI, joint leakage, concatMIG and conditional versions. Fit MI scaling where sufficient SNR coverage exists.
- Keep panel-size reduction, segmentation errors, and correlated batch effects as separate stress tests; total UMI across different panels or technologies is not directly comparable.

Potential scientific question: *Can spatial disentanglement reduce the measurement-noise bottleneck while preserving cell-intrinsic information?* A graph may improve effective SNR for a shared neighborhood signal, but spatial oversmoothing, neighborhood heterogeneity and correlated errors can prevent this benefit.

## 12. MI estimation: practical options

| Estimator | Suitable targets | Strength | Limitation |
|---|---|---|---|
| Histogram / discretized MI | Scalar latent + categorical label | Fast, DRVI-style dimension evaluation | Binning and finite-sample bias |
| kNN MI | Low-dimensional continuous variables, mixed data with appropriate estimator | Nonparametric | High-dimensional bias and sensitivity to k |
| Classifier-based variational MI | Multidimensional latent + discrete target | Straightforward held-out evaluation | Lower bound, probe calibration and approximation error |
| Neural density-ratio MI | Multidimensional continuous / mixed variables | Flexible nonlinear estimation | Computational cost, variance, objective-dependent bias |
| Gaussian MI | Approximately jointly Gaussian continuous variables | Efficient analytical estimate | Misses nonlinear/non-Gaussian dependence |

### 12.1 Classifier-based MI for discrete covariates

For a learned probabilistic classifier $q_\phi(Y\mid Z)$:

$$
\widehat I_q(Z;Y)=H(Y)+\mathbb E_{\mathrm{test}}[\log_2q_\phi(Y\mid Z)].
$$

In the population limit, this is a variational lower bound on MI. An imperfect probe produces a lower estimate; finite-sample estimates may be negative. Differences between two MI lower bounds are **not necessarily lower bounds on the true difference**.

For CMI, compare two nested predictive tasks:

$$
\widehat I_q(Z;Y\mid W)=\mathrm{CE}_{\mathrm{bits}}(Y\mid W)-\mathrm{CE}_{\mathrm{bits}}(Y\mid Z,W).
$$

This approximates CMI if both classifiers are sufficiently accurate and calibrated. With approximate classifiers, the difference is not a guaranteed bound on CMI. The baseline conditional cross-entropy is an approximation to $H(Y\mid W)$, not the exact entropy unless the baseline is well specified.

Use matched test distributions, training budgets, tuning protocols and classifier families. Concatenated subspaces have more input dimensions; use capacity/sampling sensitivity analyses to ensure that weak probes are not mistaken for absence of information.

### 12.2 Minimal Python: DRVI official dimension-level API

```python
from drvi.utils.metrics import DiscreteDisentanglementBenchmark

benchmark = DiscreteDisentanglementBenchmark(
    embed=adata.obsm['X_latent'],
    discrete_target=adata.obs['cell_type'],
    metrics=('SMI',),
    aggregation_methods=('LMS', 'MSAS', 'MSGS'),
)
benchmark.evaluate()
scores = benchmark.get_results()
print(scores)
```

The default API is consistent with the documented newer DRVI interface (SMI replaces earlier SMI-disc / SMI-cont naming in v0.2.6). Check installed package version; see [DRVI metrics documentation](https://drvi.readthedocs.io/latest/api/metrics.html) and [changelog](https://drvi.readthedocs.io/stable/changelog.html). This snippet is illustrative and was not executed against an installed DRVI environment here.

### 12.3 Minimal Python: aggregation on exact or estimated scores

```python
import numpy as np
from scipy.optimize import linear_sum_assignment


def summarize_mi_matrix(M):
    """Rows = dimensions (or branches); columns = factors.
    Scores must be target-normalized MI on the same test distribution.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] == 0:
        raise ValueError('Need >=2 rows and >=1 column')
    if not np.isfinite(M).all():
        raise ValueError('Handle undefined targets before aggregation')
    row, col = linear_sum_assignment(-M)
    ordered = np.sort(M, axis=0)
    return {
        'MSAS': float(M.max(axis=0).mean()),
        'LMS_matched_mean': float(M[row, col].mean()),
        'LMS_coverage_penalized': float(M[row, col].sum() / M.shape[1]),
        'MIG': float((ordered[-1] - ordered[-2]).mean()),
    }


def summarize_aligned_subspaces(target_smi, joint_leakage_smi):
    """Inputs are arrays of separately estimated multivariate SMI values.
    Joint leakage cannot be obtained from pairwise MI matrix alone.
    """
    R = np.asarray(target_smi, dtype=float)
    L = np.asarray(joint_leakage_smi, dtype=float)
    if R.shape != L.shape or R.ndim != 1 or len(R) == 0:
        raise ValueError('Expected aligned, nonempty 1D arrays')
    return {
        'retention_per_target': R,
        'leakage_per_target': L,
        'gap_per_target': R - L,
        'concatMIG': float(np.mean(R - L)),
    }


def normalized_specificity_gap(M):
    """Proposed NSG, not official TarDis maxMIG.
    Assumes row i is aligned to column i; exclude unaligned residual row.
    """
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 2:
        raise ValueError('Expected aligned square MI matrix of size >=2')
    competitors = M.copy()
    np.fill_diagonal(competitors, -np.inf)
    gap = np.diag(M) - competitors.max(axis=1)
    return {'NSG_per_subspace': gap, 'NSG': float(gap.mean())}
```

This is an independent reference implementation of the aggregation rules, not an official package implementation of MI estimation. No clipping is applied; retain the raw probe estimates and flag deviations from theoretical ranges.

## 13. KALEIDO benchmark specification

### 13.1 Evaluation inputs

| Subspace | Assigned target (examples) | Independent evaluation target (examples) |
|---|---|---|
| $Z_c$ — cell state | Cell identity / baseline state | Held-out protein markers, lineage information, independent cell annotation |
| $Z_m$ — microenvironment | Niche | Held-out histology, external pathology, independent spatial protein or neighbor features |
| $Z_p$ — perturbation | Treatment / disease condition | Held-out condition contrasts, dose response or perturbation-specific molecular programs |
| $Z_u$ — residual | No mandatory target | Residual biological variation, technical covariates as diagnostic probes |

Batch and UMI depth are diagnostic targets, not automatically information that the residual subspace should retain. Use the model's explicit assumptions to define desirable retention or removal. If condition labels or coordinates are model inputs, distinguish direct label recoverability from independent biological validation. A neighborhood expression target derived from the same graph encoder input is not an independent auxiliary target.

### 13.2 Recommended metrics and priorities

| Priority | Evaluation module | Metrics | Main output |
|---|---|---|---|
| P0 | Informativeness | Full SMI, per-branch target SMI, independent AuxMI | Information retention plot |
| P0 | Subspace assignment | concatMIG and its retention/leakage components | Per-factor scores and macro-average |
| P0 | Specificity | NSG (proposed), pairwise MI matrix | Heatmap and row-wise scores |
| P0 | Conditional assignment | Conditional MI, C-concatMIG (proposed) | Conditional heatmap, uncertainty |
| P0 | Functional validity | Held-out counterfactual delta correlation, error, distribution distance | Perturbation prediction benchmark |
| P1 | Unsupervised alignment | LMS, MSAS, MIG | Dimension-wise supplementary benchmark |
| P1 | Noise robustness | MI curves, fitted capacity and sensitivity, UMI90 | Scaling plots |
| P2 | Statistical independence | TC or conditional dependence diagnostics | Mechanism-specific diagnostic |

For methods without explicit aligned subspaces, do not present a selected partition as if it were part of the original architecture. Use dimension-level matching, or learn an alignment on a separate validation split and freeze it before test evaluation. Report the partitioning protocol and alignment budget. For aligned models, evaluate the predefined mapping without test-time optimization.

### 13.3 Data splitting and quality controls

1. Define held-out patients, samples or spatial blocks; random cell splits can leak neighboring or patient-specific information. For graph-based methods, explicitly state inductive versus transductive access to test nodes and prevent cross-split message passing where required.
2. Match dataset, cell selection, target definitions, random seeds, and count preprocessing across methods. Control latent dimensionality or report dimension-matched sensitivity analyses.
3. Fit preprocessing, binning, probe hyperparameters and any latent–factor alignment on training/validation data, not the final test set.
4. Evaluate categorical targets with fixed entropy baselines on the common evaluation distribution. Report per-target sample support, class balance and conditional overlap; define macro- versus weighted averaging.
5. Use patient-level or sample-level bootstrap (where feasible) and repeat model/probe seeds. Include permutation-based null scores to expose finite-sample bias. Do not pool cells across donors as independent replicates for confidence intervals.
6. Test estimators on synthetic data with perfect assignment, redundancy, entanglement, collapse, XOR synergy, correlated covariates and known causal structure before applying them to real tissue.
7. Report counterfactual performance separately. High MI or concatMIG does not establish a correct intervention mechanism or identify causal effects from observational data alone.

### 13.4 Suggested result schema

```text
model,dataset,split,seed,noise_fraction,mean_umi,panel_size,
latent_scope,target,conditioning,estimator,metric,value,
ci_low,ci_high,n_cells,n_samples,notes
```

Suggested figures:

- **Panel A:** Dimension/subspace MI matrix with a fixed target ordering.
- **Panel B:** Per-target retention and joint leakage; concatMIG comparison.
- **Panel C:** Conditional MI and conditional gap under a prespecified causal evaluation design.
- **Panel D:** Noise scaling of target MI, leakage, and gap; capacity/sensitivity where fits are supported.
- **Panel E:** Independent held-out intervention validity, using paired observations or appropriately defined population-level outcomes.

## 14. References and reproducibility resources

1. Gowri G, Sadalski I, Raviv D, Yin P, Rosenfeld J, Klein A. **A measurement noise scaling law for cellular representation learning.** Nature Machine Intelligence, 2026. [DOI](https://doi.org/10.1038/s42256-026-01332-7) · [Code](https://github.com/g-kl/noise-scaling) · [Zenodo](https://doi.org/10.5281/zenodo.22943757). Basis: supplied main-text PDF, Fig. 1–2, Box 1 and Methods; supplementary parameter tables were not supplied.
2. Moinfar AA, Theis FJ. **Unsupervised Deep Disentangled Representation of Single-Cell Omics (DRVI).** [Preprint](https://doi.org/10.1101/2024.11.06.622266) · [Code](https://github.com/theislab/DRVI) · [Metrics API](https://drvi.readthedocs.io/latest/api/metrics.html) · [LMS documentation](https://drvi.readthedocs.io/latest/api/generated/drvi.utils.metrics.latent_matching_score.html). The API is version-dependent.
3. Megas S et al. **Integrating multi-covariate disentanglement with counterfactual analysis on synthetic data enables cell type discovery and counterfactual predictions (CellDISECT).** [Preprint](https://doi.org/10.1101/2025.06.03.657578) · [Code](https://github.com/Lotfollahi-lab/CellDISECT) · [Reproducibility](https://github.com/stathismegas/CellDISECT_reproducibility). concatMIG: Model assessment / Metrics.
4. **TarDis: Achieving robust and structured disentanglement of multiple covariates.** Cell Systems, 2026. [DOI](https://doi.org/10.1016/j.cels.2026.101573) · [Preprint](https://openreview.net/pdf/efbf71dbf9a51ac6aa9300a593d25ec689244d2d.pdf). Equation 44 and the surrounding text disagree on the maximum operator; implementation remains to be verified.
5. Chen RTQ et al. **Isolating Sources of Disentanglement in Variational Autoencoders.** NeurIPS 2018. [arXiv](https://arxiv.org/abs/1802.04942). β-TCVAE and MIG.
6. Kim H, Mnih A. **Disentangling by Factorising.** ICML 2018. [PMLR](https://proceedings.mlr.press/v80/kim18b.html). FactorVAE and TC.
7. **MichiGAN: sampling from disentangled representations of single-cell data using generative adversarial networks.** Genome Biology, 2021. [DOI](https://doi.org/10.1186/s13059-021-02373-4). Single-cell application of MIG.
8. **Measuring Disentanglement: A Review of Metrics.** IEEE Transactions on Neural Networks and Learning Systems. [PubMed](https://pubmed.ncbi.nlm.nih.gov/36374888/). Taxonomy of information-based, predictor-based and intervention-based metrics.

---

**Scope and limitations.** This note consolidates the previously discussed metrics and adds an implementation-oriented benchmark proposal. It is not an executed benchmark, and no performance ranking for KALEIDO or other models is asserted. NSG, conditional concatMIG and disentanglement noise scaling are proposed extensions. The exact TarDis implementation and the original neural MI estimator's supplementary hyperparameters have not been verified. The primary emphasis is subspace-level evaluation, with dimension-level evaluation retained for comparisons and interpretability diagnostics.
