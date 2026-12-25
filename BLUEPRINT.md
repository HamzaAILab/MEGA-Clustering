# MEGA clustering | Reconstruction blueprint

**Reconstruction design document**
Mohamed Hamza Ibrahim and Rokia Missaoui (2021). [An exemplar-based clustering using efficient variational message passing](https://doi.org/10.1007/s10618-020-00720-w). *Data Mining and Knowledge Discovery* **35**, 248–289. All page, equation, figure and section references below refer to this article.

Source reviewed: `Paper.pdf`, 42 pages, SHA-256 `624e82f87ca676cda9a92a33b95ddfdf1a284f82391edd06ff2ad212fb61b7e2`. The article ends with references and has no appendix. The attachment contains no source files, processed data, run logs or numerical plot tables.

**Decision for review.** Use Table 1 (p. 270) and Algorithm 1 (p. 273) as the implementation specification. Preserve the distinction between threshold decoding and fixed-count decoding. Record degenerate outcomes even when they disagree with the published curves. The equations below use compact aliases for the article’s notation. “Proposed” and “derived” identify reconstruction choices and calculations respectively.

## 1. Environment and scope

| Component | Published (`4.2, p. 276) | Proposed reconstruction |
|---|---|---|
| Language and estimator | Python, custom scikit-learn extension, scikit-learn 0.19.1 for AP, k-means++, DBSCAN, average link and EM | Python 3.11, scikit-learn estimator interface with fit and fit_predict, custom iteration traces for AP and MEGA |
| Numerical stack | Other versions unspecified | NumPy, SciPy for arrays, distances and stable reductions, pandas for data tables, Matplotlib for plots, PyYAML for configuration, pytest for checks. Pin tested versions in Phase 2. |
| HDP | Modified bnpy 0.1.5 DPMixtureModel | Isolate the historical dependency. The modifications and group model are missing. Distinguish any substitute from the original HDP. |
| Machine | Windows 10, Intel Core i7-2600, 3.20 GHz, 16 GB RAM | CPU, float64 reference calculations, memory preflight before dense runs, log OS, versions, thread count and peak memory |

MEGA performs unsupervised inference. Its optimization method is variational EM with adaptive generalized arc consistency (aGAC). Learning rate, minibatches, neural layers, backpropagation, supervised loss, gradient optimizer and training epochs do not apply. One iteration means a complete marginal sweep. No GPU requirement is reported.

## 2. Data pipeline

Sources and sizes follow `4.1, pp. 274–275, footnotes 5–8. Shapes describe observations by features. Preserve source row identifiers separately, keep labels out of the feature matrix and record all filtering.

| Dataset and source | Published representation and ground truth | Proposed loading and checks |
|---|---|---|
| [Diabetes 130-US hospitals, 1999–2008](https://archive.ics.uci.edu/ml/datasets/diabetes+130-us+hospitals+for+years+1999-2008), Strack et al. (2014) | Approximately 100,000 observations, 55 original features → 143 engineered. Readmitted within 30 days, later, or never. | Prefer an author-provided 143-column matrix. Otherwise retain encounters, remove identifiers and outcome, interpret missing markers, median-impute numeric values, encode missing categories explicitly and one-hot encode categorical fields. Report resulting width and class counts. Preserve source label boundaries. Do not pad or truncate to 143. |
| [Smartphone HAR](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones), Anguita et al. (2013) | 10,299 × 561 engineered time/frequency features, 30 people, 50 Hz sensors. Walking, upstairs, downstairs, sitting, standing, laying. | Concatenate supplied train and test feature rows and aligned labels in that order to match N. Exclude subject IDs. Use supplied features without further rescaling. |
| [Wall-following robot navigation](https://archive.ics.uci.edu/ml/datasets/Wall-Following+Robot+Navigation+Data) (WFRN) | 5,456 × 24 ultrasound readings. Slight right, sharp right, forward, slight left. | Use the full 24-sensor file, separate the action label, preserve order and original units. |
| [Zachary’s karate club](http://konect.uni-koblenz.de/networks/ucidata-zachary) (ZKC), Zachary (1977) | 34 nodes, 78 links, two factions | Use unweighted symmetric 34 × 34 adjacency rows, no self-loops. Align faction labels by node ID and check degree sum 156. Record whether the source uses IDs 1–34 or 0–33. |

**Split.** No training, validation or test partition is stated. Fit each complete dataset, then compute external metrics on the same rows. Report label-guided tuning separately, especially HDP in Experiment II. This design estimates in-sample clustering agreement.

**Interfaces.** `features` $D\in\mathbb R^{N\times d}$, `truth` $y\in\{1,\ldots,L\}^N$, `distance` $d_{ij}$, `similarity` $S=(s_{ij})\in\mathbb R^{N\times N}$, `preference` $p_i=s_{ii}$. Allow direct input of $S$. Check finite entries and row alignment. $S$ can be symmetric while assignments are directional.

**Similarity choices.** Section 4.2 specifies Euclidean for HAR/WFRN and Jaccard for ZKC. Diabetes is omitted there. Use Jaccard provisionally for Diabetes based on Experiment III, and report Euclidean sensitivity. Proposed distances are $\|D_i-D_j\|_2$, $1-|A_i\cap A_j|/|A_i\cup A_j|$ on binary supports, and $1-D_i^\top D_j/(\|D_i\|_2\|D_j\|_2)$. Use open neighborhoods for ZKC. For continuous Jaccard comparisons, provisionally threshold each nonbinary feature above its median, preserving binary columns. Document this choice because nonzero support alone can make dense observations indistinguishable. Assign distance zero to two empty vectors and one to a single empty vector for Jaccard and cosine.

**Proposed score transform.** For a diagnostic run use $s_{ij}=\exp(-d_{ij}/\tau)$ off diagonal, $\tau$ the median strictly positive distance (fallback 1), and $p_i=0$. Also accept supplied scores and preferences. These choices are unverified. Raw negative distances can make Eq. (52) invalid. Positive scores can also cause degeneracy, as shown in `6 below.

## 3. Mathematical specification

### 3.1 Binary graph and AP comparator (pp. 252–255)

Use $+=1$, $-=0$. `assignment` $X_{ij}=1$ means point $i$ chooses $j$. `b` $b_{ij}=\beta^+_{X_{ij}}$, `b_neg` $\bar b_{ij}=\beta^-_{X_{ij}}=1-b_{ij}$. Store one $N\times N$ array for the two-state marginals $B_X$. The normalization axis is binary state, even though the hard assignment has one positive per row.

- **(1)** `row_valid` $I_i(X_{i:})=\mathbf1[\sum_jX_{ij}=1]$.
- **(2)** `column_valid` $E_j(X_{:j})=\mathbf1[X_{jj}=\max_{i\ne j}X_{ij}]$. The printed equality rules out singletons. The accompanying implication $X_{ij}\le X_{jj}$ allows them. Track violations of both conventions when decoding.
- **(3a,b), (4), (6)** `sigma` $\sigma_{ij}=s_{ij}+a_{ij}$, `responsibility` $r_{ij}=s_{ij}+\rho_{ij}$, `rho` $\rho_{ij}=-\max_{k\ne j}\sigma_{ik}$, `sim_msg` $\mu_{S_{ij}\to X_{ij}}=s_{ij}$.
- **(5)** Printed `availability` $a_{ij}=\min(0,r_{ij}+\sum_{k\notin\{i,j\}}\max(0,r_{kj}))$ off diagonal, $a_{ii}=\sum_{k\ne i}\max(0,r_{ik})$.
- **(7)** Printed $r_{ij}\leftarrow s_{ij}-\max_{i\ne j}\{a(i,j)+s_{ij}\}$. Substitution of (3)–(4) yields the implementable $r_{ij}=s_{ij}-\max_{k\ne j}(a_{ik}+s_{ik})$.
- **(8)** `net_similarity` $\mathcal N(X)=\sum_{i,j}s_{ij}+\sum_i I_i+\sum_j E_j$ as printed. The first sum lacks an assignment indicator. For a diagnostic score on feasible assignments use $\sum_{ij}X_{ij}s_{ij}$.
- **(9)–(10)** `ap_exemplars` $R=\{j:a_{jj}+r_{jj}>0\}$, `ap_labels` $A_i=\arg\max_{k\in R}s_{ik}$ for non-exemplars.

**Proposed AP reference.** Follow the library comparator identified in `4.2 and the conventional indexing of Frey & Dueck (2007), *Science* 315, 972–976, cited in the paper. Use $r_{jj}$ in the off-diagonal availability and sum $r_{ki}$ down column $i$ on the diagonal. Instrument zero-initialized responsibility and availability updates, in that order, with $m\leftarrow\eta m_{\rm old}+(1-\eta)m_{\rm new}$ for each. Retain the printed (5) as a sensitivity option. Cross-check ordinary damped runs against the library and document any refinement or tie-breaking differences.

### 3.2 Expanded factors and objective (pp. 256–263)

`row_state` $Y_i$ and `col_state` $Z_j$ copy row and column tuples. `activation` $O=(O^I,O^E)=\mathbf1_{2N}$ is observed. Hidden state $h=(X,Y,Z)$. Figures 1–4 are conceptual diagrams. The solver need not allocate exponentially many tuple states.

- **(11a,b)** `match_row` $m_i=\mathbf1[Y_i=X_{i:}]$, `match_col` $n_j=\mathbf1[Z_j=X_{:j}]$.
- **(12), (13), (14a,b)** Activated factors `row_factor` $\hat I_i=I_i$ on a match and zero otherwise, `col_factor` $\hat E_j=E_j$ on a match and zero otherwise.
- **(15a,b)** Printed zero cases are $\hat I_i|_{O_i^I\ne1}=0$, $\hat E_j|_{O_j^E=1}=0$. The latter conflicts with (14a) and the surrounding deactivation discussion. Only the activated matching rules are required.
- **(16)–(21)** Define `posterior` $P_h=P(h\mid O,\mathcal M)$, `joint` $J_h=P(O,h\mid\mathcal M)$, `q` $Q_h=Q(h)$. The printed sequence is

$$
\begin{aligned}
Q^*&=\arg\min_{Q\in\mathcal Q}KL[Q\Vert P] &&(16)\\
KL[Q\Vert P]&=-\ln\sum_h Q_h(P_h/Q_h) &&(17)\\
KL[Q\Vert P]&=\ln P(O\mid\mathcal M)-\mathcal L(Q) &&(18)\\
\ln P(O\mid\mathcal M)&=\ln\sum_h J_h &&(19)\\
\mathcal L(Q)&=\ln\sum_h Q_h(J_h/Q_h) &&(20)\\
Q_h&=q_X(B_X)q_Y(T_Y)q_Z(J_Z). &&(21)
\end{aligned}
$$

**Derived consistency check.** For full support the ratio in (17) cancels $Q_h$ and gives zero for every $Q$. The same cancellation in (20) gives log evidence. The intended `kl` and `elbo` consistent with (18) are $\sum_h Q_h\ln(Q_h/P_h)$ and $\sum_h Q_h\ln(J_h/Q_h)$. These quantities motivate the algorithm. Table 1 alone does not give a normalized joint for evaluating them.

Let $q=q_Xq_Yq_Z$, $\ell=\ln P_h$, $F(B,T,J)=\mathbb E_q[\ell]$ (`expected_log_posterior`), $H(f)=\sum f\ln f$ using the sign printed in (24), and $g_v=\mathbb E_{q_{\setminus v}}[\ell]$ (`expected_log_by_state`).

- **(22a,b)** `alpha` $\alpha_{Y_i}(I_i)=v_i\mathbf1[I_i(Y_i)=1]$, `gamma` $\gamma_{Z_j}(E_j)=u_j\mathbf1[E_j(Z_j)=1]$. Tuple weights $v_i,u_j$ are implicit in the aGAC reductions.
- **(23a), (24)** $\mathcal L=\sum_h q\ell-H(q)$, $H(q)=\sum_h q\ln q$. Using posterior in place of joint shifts the usual ELBO by the evidence constant.
- **(25a–c)** $q_X=\prod_{ij}q_{X_{ij}}(\beta_{X_{ij}})$, $q_Y=\prod_iq_{Y_i}(\alpha_{Y_i})$, $q_Z=\prod_jq_{Z_j}(\gamma_{Z_j})$.
- **(26a)** $\mathcal L=\sum_h(\prod q_{X_{ij}}\prod q_{Y_i}\prod q_{Z_j})\ell-[H(q_X)+H(q_Y)+H(q_Z)]$.
- **(27a,b)** With $v=X_{ij}$ and $C=\sum_{X_{kl}\ne v}H(q_{X_{kl}})$, the printed coordinate expression is $g_v+H(q_v)+C=KL[q_v\Vert q_v^*]+C$. Its signs differ from maximization of a bound of the form constant minus KL. Do not turn this into a gradient loss.
- **(28), (29), (30a,b)** $\ln q_v^*=g_v+\mathrm{const}$, $q_v^*=\exp(g_v)/\lambda_v$ for $v=X_{ij},Y_i,Z_j$ respectively. `state_normalizer` $\lambda_v=\sum_{v}\exp(g_v)$ sums over states. This conceptual update is distinct from the weight normalization in (52).
- **(31a–c)** Write the printed weighted sums compactly as $\mathcal W[f]=\sum_{Y_i\in Y}\sum_{Z_j\in Z}\sum_{X_{ij}\in X}q_{Y_i}q_{Z_j}q_{X_{ij}}f$. Then $F=\mathcal W[\ell]\propto\mathcal W[\ln(\prod_iP(Y_i\mid X,\mathcal M)\prod_jP(Z_j\mid X,\mathcal M))]\approx\mathcal W[\ln((\prod_i\prod_k\beta_{X_{ik}})(\prod_j\prod_k\beta_{X_{kj}}))]$. Products select the state of each variable in the tuple. The article switches between node indices and state sums here. Use the explicit messages below.
- **(32a,b), (33)** $T^*\propto\arg\max_T F(B^*,T,J)$, $J^*\propto\arg\max_J F(B^*,T,J)$, $B^*\propto\arg\max_B F(B,T^*,J^*)$. Here $B,T,J$ abbreviate $B_X,T_Y,J_Z$.

### 3.3 Messages and aGAC (pp. 263–267)

1. **(34a), (35a), (36a,b)** At sweep $t$, send $\mu_{X_{ij}\to\hat I_i}=\mu_{X_{ij}\to\hat E_j}=q_{X_{ij}}(\beta_{X_{ij}}^{(t)})$. Interpret the two printed argmax operations at the current iterate as $T^{t+1}=\arg\max_T F(B^t,T,J^t)$ and $J^{t+1}=\arg\max_J F(B^t,T^t,J)$. `row_msg` and `col_msg` below represent their effects.
2. **(37)–(40)** $B^{t+1}=\arg\max_B F(B,T^{t+1},J^{t+1})$. For state $v$, write $U_{ij}^v=\mu_{\hat I_i\to X_{ij}}(v)=\sum_{y:y_j=v}q_{Y_i}(y)$ and $V_{ij}^v=\mu_{\hat E_j\to X_{ij}}(v)=\sum_{z:z_i=v}q_{Z_j}(z)$. The similarity message is $s_{ij}$ for positive state and zero for negative state per (49a), (51a).
3. **(41)** For a supporting valid tuple $u$ with $u_{ij}=v$, `support` $\xi(X_{ij},\hat c)=\prod_{X_{ks}\in X_c\setminus\{X_{ij}\}}\beta_{X_{ks}}^{u_{ks}}$, $0<\xi\le1$ for positive support.
4. **(42)–(44)** `row_excl` $R_{ij}=\zeta(X_{ij},I_i)=\prod_{k\ne j}\bar b_{ik}$. Then $R_{ij}\propto U_{ij}^+$ and $1-R_{ij}\propto U_{ij}^-$. This complement is the published approximation.
5. **(45)–(47)** `col_excl` $C_j=\zeta(X_{jj},E_j)=\prod_{k\ne j}\bar b_{kj}$. Then $1-C_j\propto V_{jj}^+$ and $C_j\propto V_{jj}^-$. This column rule applies only to the diagonal.

### 3.4 Executable specification for Phase 2 (pp. 267–273)

For $i\ne j$ let `mode_excl` $M_{ij}=\prod_{k\notin\{i,j\}}\max(b_{kj},\bar b_{kj})$. Empty products equal one. `w_pos` and `w_neg` are the two state weights. The first equalities below combine incoming messages, the middle terms use the tuple sums in (38)–(39), and the last expressions are Table 1.

$$
\begin{aligned}
W^+_{ii}&=U^+_{ii}+V^+_{ii}+s_{ii}=R_{ii}+(1-C_i)+p_i &&(48a\text{–}c)\\
W^-_{ii}&=U^-_{ii}+V^-_{ii}+0=(1-R_{ii})+C_i &&(49a\text{–}c)\\
W^+_{ij}&=U^+_{ij}+V^+_{ij}+s_{ij} &&(50a,b)\\
&=R_{ij}+b_{jj}\prod_{k\notin\{i,j\}}(b_{kj}+\bar b_{kj})+s_{ij} &&(50c)\\
&=R_{ij}+b_{jj}+s_{ij} &&(50d)\\
W^-_{ij}&=U^-_{ij}+V^-_{ij}+0 &&(51a,b)\\
&=(1-R_{ij})+\bar b_{jj}+b_{jj}M_{ij}. &&(51c)
\end{aligned}
$$

In (51b) the other off-diagonal states are chosen by marginal argmax. In (51c) retain the standalone $\bar b_{jj}$ exactly as printed in Table 1. The prose about all other entries being negative could suggest an additional product, which would change the solver.

$$
\lambda_{ij}=W^+_{ij}+W^-_{ij},\qquad
\beta^\pm_{X_{ij}}=W^\pm_{ij}/\lambda_{ij}.\tag{52}
$$

`normalizer` must be finite and positive with both weights nonnegative. No extra exponentiation or row normalization follows (52). Report invalid inputs with the iteration and offending indices.

**Convergence argument.** For `bound` $L_{abc}=\mathcal L(q_X(B^a)q_Y(T^b)q_Z(J^c))$, (53) states $L_{t,t,t}\le L_{t,t+1,t+1}$ and (54) states $L_{t,t+1,t+1}\le L_{t+1,t+1,t+1}$. Equation (55) is $\mathcal L(Q)=\ln P(O\mid\mathcal M)-KL[Q\Vert P]$. These inequalities presume maximizing updates. Record marginal residuals and label changes separately. A stable score alone cannot verify monotone KL.

**Algorithm 1**

1. Lines 1–3 initialize $\beta_{X_{ij}}\leftarrow\lambda_s^{-1}e^{s_{ij}}$. Proposed binary interpretation $b_{ij}=e^{s_{ij}}/(1+e^{s_{ij}})$ uses zero negative-state score. Compare row-softmax $e^{s_{ij}}/\sum_k e^{s_{ik}}$. Proposed uniform $b=0.5$ and random $b_{ij}\sim U(0,1)$ independently, with $\bar b=1-b$ throughout.
2. Lines 4–12 apply diagonal and off-diagonal rules until a fixed point or `max_iter`. Section 3.5 allows parallel messaging and describes asynchronous updating. Proposed reference uses row-major in-place updates with fresh products. Compare a frozen-snapshot sweep separately. Proposed tolerance $\max_{ij}|b^{t+1}_{ij}-b^t_{ij}|\le10^{-8}$ after a sweep. Record the first qualifying iteration and the cap status.
3. Lines 13–17 choose `exemplars` $\mathcal R=\{j:b_{jj}\ge\delta\}$, default $\delta=0.5$ (p. 283). For prescribed $k$, take the $k$ largest diagonal values instead. Resolve ties by ascending original index and log tied cutoffs.
4. Lines 18–22 assign `labels` $A_i=\arg\max_{j\in\mathcal R}b_{ij}$. Return exemplar indices and labels of length $N$. Proposed primary behavior fixes exemplar self-labels per the prose and compares the all-row loop as printed. An empty set yields an explicit undefined partition with missing scores. Never insert an unreported fallback exemplar.

**Complexity.** The paper gives $O(N^2)$ space and $O(N^2t_{\rm aGAC}I_{\max})$ time. Direct products cost $O(N)$ per entry. Proposed optimization caches log-products and zero counts per row and column, excluding the specified indices before exponentiation and refreshing affected caches after each update. Verify against direct products, including exact zeros. Use stable complements and record underflow and diagonal ties. This targets $O(N^2)$ work per sweep without constructing a three-dimensional tensor.

## 4. Evaluation and experiments

### Metrics (`4.3, p. 277)

Build `contingency` $n_{\ell c}=|L_\ell\cap CL_c|$ with row totals $n_\ell$, column totals $n_c$ and total $N$. Score only partitions with aligned labels.

**(56) `average_f1`.** With $P_{\ell c}=n_{\ell c}/n_c$ and $R_{\ell c}=n_{\ell c}/n_\ell$,

$$
F_1(CL)=2\sum_{\ell=1}^L\frac{n_\ell}{N}\max_c\frac{P_{\ell c}R_{\ell c}}{P_{\ell c}+R_{\ell c}}
=\sum_{\ell=1}^L\frac{n_\ell}{N}\max_c\frac{2n_{\ell c}}{n_\ell+n_c}.
$$

Use zero for a zero-overlap term. Each class selects its own best cluster, allowing repeated selections. No one-to-one class matching is required.

**(57) `fmi`.** $\mathrm{FMI}=\sqrt{\frac{tp}{tp+fp}\frac{tp}{tp+fn}}$. Proposed unordered pair counts under the paper’s naming are $tp=\sum_{\ell c}\binom{n_{\ell c}}2$, $fp=\sum_\ell\binom{n_\ell}2-tp$, $fn=\sum_c\binom{n_c}2-tp$. Swapping the last two names leaves the result unchanged. Flag a zero denominator and report the chosen convention separately.

**(58) `nmi`.** Use arithmetic normalization and omit zero cells. In the article’s notation $cm_{ij}=n_{ij}$ and $cm_i,cm_j$ are the corresponding totals.

$$
\mathrm{NMI}=\frac{-2\sum_{\ell,c}n_{\ell c}\log(n_{\ell c}N/(n_\ell n_c))}
{\sum_\ell n_\ell\log(n_\ell/N)+\sum_c n_c\log(n_c/N)}.
$$

Proposed convention for two constant partitions is 1. Check all metrics for permutation invariance.

### Run matrix (``4.2–4.4, pp. 276–283)

All five experiments cover all four datasets. Iteration limits are **1,000** for WFRN and HAR, **200** for ZKC, and **1,000 inferred** for Diabetes from Fig. 5. Apply caps where the algorithm has iterative passes. No seed, run count, stopping tolerance or exact baseline tuning logs are supplied. Proposed main seed 42, with seeds 43–46 reported separately for stochastic sensitivity. Preserve all per-run outputs.

| Experiment | Controls | Required output |
|---|---|---|
| I · convergence | MEGA and AP with $\eta\in\{0,0.3,0.6,0.9\}$. Decode after each full sweep through the cap, retaining first convergence time. | Fig. 5, p. 279. Four rows in Diabetes, HAR, WFRN, ZKC order. FMI left, NMI right against iteration. Record empty sets and actual counts. |
| II · accuracy | Target $k=2,3,\ldots,10$. MEGA top-$k$, AP preference sweep, and the six other baselines below. | Fig. 6, p. 280. Same rows, average F1 left, NMI right. Plot both undamped AP and 0.9 as shown in the legend, despite the prose describing only the best damped variant. |
| III · distance | MEGA only. Repeat the $k$ sweep separately with Euclidean, Jaccard and cosine distances. Recompute scores and initialize for each distance. | Fig. 7, p. 281. Four panels of average F1 against $k$. |
| IV · initialization | Random, uniform and normalized exponential similarity. Use Euclidean for similarity initialization per p. 281, retaining the dataset-specific update scores. Also test using the same metric throughout. | Fig. 8, p. 282. Grouped FMI bars by dataset. Three settings are named and drawn despite a reference to four. |
| V · threshold | For each initialization reuse final marginals and decode at $\delta=0.1,0.2,\ldots,0.9$. Do not impose top-$k$. | Fig. 9, p. 282. Average F1 against threshold. Four dataset curves labeled by true counts 3, 6, 4, 2. Save individual initialization curves and a proposed mean over the three settings, flagging missing values. Aggregation is unspecified. |

**Reported landmarks for comparison only.** Page 278 describes stable MEGA results within 50 iterations on the three large datasets and 12 on ZKC, with damped AP near 184 on ZKC. Fig. 5 shows later changes. Compare first stable labels, final label change and numerical convergence separately. Page 283 reports a peak at 0.5 and plateau intervals 0.42–0.61 and 0.50–0.65. The displayed grid cannot resolve every endpoint. A supplementary finer sweep must be labeled separately.

### Baseline controls

Published controls appear in ``4.2 and 4.4. The last column contains proposals only. Log requested and achieved counts separately. Leave absent counts missing.

| Method | Published | Proposed operational detail |
|---|---|---|
| AP | Tune preferences to change count | Sweep 101 off-diagonal score quantiles from 0 to 1, refine intervals near count changes, log failure to reach a count. Use median preference for Experiment I unless supplied. |
| Average link | Cut dendrogram at chosen levels | Fit once on precomputed distances, cut for each requested count. |
| DBSCAN | Tune neighborhood radius and minimum points | Try minimum counts 3, 5, 10 and 20 with corresponding neighbor-distance quantiles 0.05 to 0.95 by 0.05, positive radii only. Count non-noise clusters, score noise as a separate group and report coverage. |
| K-means++ | Set $k$ | Ten initializations, lowest inertia on feature rows. |
| EM-GMM | Set component count | Full covariance, diagonal regularization $10^{-6}$, one k-means initialization, record failed fits. |
| Spectral NJW | Leading $k$ eigenvectors, scale in $(0,1]$, least distortion | Try 0.05 to 1 by 0.05. Use $W_{ij}=\exp(-d_{ij}^2/(2\sigma^2))$, zero diagonal, degree matrix $D_W$, top eigenvectors of $D_W^{-1/2}WD_W^{-1/2}$, row normalization and k-means++. Use embedding inertia. |
| HDP | Standard normal base, Gibbs sampling, DP concentration in $(1,3]$, highest F1 | Candidate concentrations 1.1 to 3.0 by 0.1. Original likelihood, hierarchy, grouping, priors, burn-in and altered sampler are unknown. Recover these or explicitly label a separately specified approximation. Report highest-F1 selection as label-guided. |

When several AP or DBSCAN configurations attain the target, provisionally select the first in a documented ascending grid and retain the whole grid. The original manual choices are unavailable. K-means and GMM use feature vectors, including adjacency rows on ZKC. Report this distinction from methods consuming Jaccard directly.

## 5. Deliverables and verification after approval

| Planned file | Responsibility |
|---|---|
| `requirements.txt`, `config.yaml` | Tested dependency pins, data paths, seeds, solver options, transforms, baseline grids, caps and output settings |
| `src/dataset.py` | Loaders, source metadata, transformed feature manifests, score construction, small synthetic datasets with matching feature widths and label counts |
| `src/model.py` | MEGA reference and cached updates, decoding, equation-number docstrings and estimator interface |
| `src/train.py` | Fit and sweep drivers, residual and timing logs, resumable state including marginals, iteration, input fingerprint, configuration and RNG state |
| `src/evaluate.py` | Eqs. (56)–(58), baseline comparisons, run-level tables and Figs. 5–9. Table 1 is a rule summary. The article contains no numeric results table. |
| `README.md`, `test_pipeline.py` | Installation, smoke test, full experiment commands, limitations and verification results |

**Acceptance tests proposed for Phase 3**

- Hand-check a frozen sweep for $N=2$, $b_{ij}=0.5$ throughout, $p_i=0$, $s_{12}=s_{21}=0.5$. Then $R=C=0.5$, $M=1$, diagonal weights $(1,1)$ and off-diagonal weights $(1.5,1.5)$ yield $b'=0.5$ throughout. The inclusive threshold selects both points.
- Compare direct and cached products on asymmetric small matrices, including 0 and 1, for each schedule separately. Check finite normalized marginals, tied scores, empty sets, fixed-count selection, cap termination and checkpoint equivalence.
- Test contingency $\left(\begin{smallmatrix}2&1\\0&1\end{smallmatrix}\right)$ for $F_1=23/30$ and $\mathrm{FMI}=1/\sqrt6$. Check NMI independently and verify perfect partitions score 1.
- Use reduced row counts with 143, 561 and 24 features and a 34-node synthetic graph with 78 links. Exercise plotting and logging. Keep synthetic outputs separate from article comparisons.

## 6. Decisions that affect reproducibility

1. **Similarity and preferences.** Derived from (48c), (49c) and (52),
   $b'_{ii}-\tfrac12=(R_{ii}-C_i+p_i/2)/(2+p_i)$.
   When both products underflow to zero, $p_i=0$ produces exactly 0.5 and any positive preference pushes the value above 0.5. The inclusive threshold may select every point. Record product ranges, ties, and exemplar counts. A log-domain comparison can preserve the ordering of tiny products when $p_i=0$. Avoid silently perturbing scores to obtain a desired cluster count.
2. **Diabetes scale and data preparation.** At $N=100{,}000$, one dense matrix has $10^{10}$ entries, occupying 80 GB in float64 or 40 GB in float32, exceeding the reported 16 GB before other arrays. Confirm any sampling, deduplication, out-of-core processing or reduced candidate set. A blockwise distance generator alone does not remove the marginal storage cost. For full-size runs budget disk-backed arrays and measure runtime first. Label any subset run explicitly.
3. **F1 consistency.** Derived from (56), for any complete partition into $k$ nonempty clusters, the best F1 for class $\ell$ is at least $2n_\ell/(kn_\ell+N)$, by taking the ratio of summed numerators and denominators. With $x_\ell=n_\ell/N$, Cauchy–Schwarz gives
   $F_1\ge\sum_\ell 2x_\ell^2/(kx_\ell+1)\ge2/(k+L)$.
   For Diabetes at $k=10$, this is $2/13\approx0.154$. The MEGA endpoint in Fig. 6 appears below 0.1. Check the original metric, count convention and handling of unassigned points. Preserve Eq. (56) as the primary score pending clarification.
4. **Remaining uncertainties.** The normalization axis, update order, convergence test, exemplar self-assignment, stochastic repeats, Fig. 9 aggregation and modified bnpy sampler remain unverified. Each choice should appear in run metadata. Report deviations from the published plots without tuning to the plotted values.
