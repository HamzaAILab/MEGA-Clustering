# MEGA clustering

[Dashboard instructions](DASHBOARD.md) · [Windows and VS Code guide](docs/MEGA_VSCode_Guide.docx) · [Mathematics](BLUEPRINT.md) · [Citation](CITATION.cff)

Reconstruction of Mohamed Hamza Ibrahim and Rokia Missaoui (2021), [An exemplar-based clustering using efficient variational message passing](https://doi.org/10.1007/s10618-020-00720-w), *Data Mining and Knowledge Discovery* 35, 248–289.

The reference implementation follows Table 1 (p. 270) and Algorithm 1 (p. 273). It implements the reduced marginal updates directly. BLUEPRINT.md records the derivation, source locations and assumptions at approval time. This README describes the delivered implementation. The original source, processed Diabetes data and modified bnpy sampler were unavailable.

## Start here

The dashboard runs locally and opens in your browser. The first run uses the bundled Karate Club graph. Stop the server with Ctrl+C. To reopen it later, rerun only the dashboard command in the same environment. For a new computer, repeat the installation steps.

Clone the repository or extract the downloaded ZIP, open a terminal beside config.yaml and use Python 3.12. The recorded environment was Python 3.12.16 on Linux. The pinned direct dependencies are the versions used for testing. Installation requires an available package index or local wheels. Once installed, all examples below run offline.

On Windows PowerShell

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe dashboard.py
~~~

On Linux or macOS

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_pipeline.py
python dashboard.py
~~~

The remaining examples use the activated environment's Python. On Windows the same commands work with the full virtual environment Python path above. Run modules from the project root. Pick a fresh output path for each distinct run to avoid replacing outputs or mixing earlier files.

## Two configurations

The dashboard starts with a tuned Karate Club preset (Jaccard, k=2, preference 0.7, frozen updates). Its scores are in-sample results selected after comparing configurations. The command-line defaults and archived examples below use preference 0 and in-place updates. See [DASHBOARD.md](DASHBOARD.md) for details.

## What was verified

Run `python test_dashboard.py` to check the dashboard preset, score calculation and cache behavior.

Eight offline test groups cover input dimensions, small raw-file fixtures, direct versus cached sweeps, invalid weights, ties and empty sets, checkpoint continuation and input rejection, the three metrics, AP partition agreement on a separated fixture and all five synthetic experiment workflows. The quick workflow uses 36 rows with 143, 561 and 24 features, plus 34 nodes and 78 edges. Python's standard unittest runner replaces the proposed pytest dependency. See reference_results/test_python.txt and reference_results/test_native.txt.

The archive contains a complete run of Experiments I–V on the **real ZKC graph** using the reconstruction settings. Inspect reference_results/zkc/scores.csv, reference_results/zkc/zkc/diagnostics.csv and reference_results/zkc/figure_5.png through figure_9.png. The other three real datasets were unavailable for verification. The plots are generated from the computed scores. They do not reproduce the article's numerical results.

| ZKC run | Exemplars | Average F1 | FMI | NMI |
|---|---:|---:|---:|---:|
| MEGA, threshold 0.5 | 17 | 0.410870 | 0.338217 | 0.369584 |
| MEGA, prescribed k = 2 | 2 | 0.609195 | 0.520714 | 0.045803 |

In the default run the maximum marginal change first fell below 1e-8 on sweep 3. Five labels still changed in that sweep. The diagonal range was about 1.03e-12 wide. Thresholds 0.6–0.9 selected no exemplars. Under identical conditions, changing the diagonal preference to −0.01 or +0.01 selected zero or 34 exemplars respectively. See reference_results/sensitivity.csv for the 13 settings with two decoders. No settings were selected to imitate the published plots.

## Fit, resume and inspect

~~~bash
python -m src.train --dataset zkc --iterations 1 --out runs/resume
python -m src.train --dataset zkc --resume --out runs/resume
python -m src.train --dataset zkc --k 2 --out runs/top2
python -m src.train --dataset har --dummy --schedule frozen --out runs/demo
python -m src.sensitivity --out runs/sensitivity.csv
~~~

The fit directory includes a JSON settings file, JSON-lines iteration log, row IDs, labels and exemplars, and an atomic checkpoint containing the current positive marginals. Checkpoints are saved every 25 sweeps and on completion. Resume validates a score fingerprint and model parameters, allowing the iteration budget to increase. Initialization is the only random operation in the MEGA solver. Its generated state is already captured in the marginals. Evaluation sweeps are separate runs without grid-level resume.

Use an existing finite square NumPy matrix with its diagonal preferences already assigned via `python -m src.train --scores my_matrix.npy --out runs/custom`. This bypasses feature loading and the kernel. The default iteration cap here is 200 unless overridden. In Python

~~~python
import numpy as np
from src.model import MEGA, decode

S = np.load("my_matrix.npy", allow_pickle=False)
model = MEGA(max_iter=200, delta=0.5, random_state=42).fit(S)
print(model.exemplars_, model.labels_, model.residual_)
indices, labels = decode(model.marginals_, k=2)
~~~

IDs are zero-based row positions. Map them through row_ids.npy after sampling. Negative one denotes no assignment. The train command supplies the complete probability matrix in checkpoint.npz under key b. The evaluation command stores just diagonals, final labels and exemplar sets for the MEGA fits to limit disk usage.

## Evaluation

~~~bash
python -m src.evaluate --dataset all --dummy --quick --out runs/smoke
python -m src.evaluate --dataset zkc --experiments 1,2,3,4,5 --out runs/zkc
python -m src.evaluate --dataset zkc --experiments 4,5 --seed 43 --out runs/init43
python -m src.evaluate --dataset wfrn --limit 250 --quick --out runs/wfrn_subset
python -m src.evaluate --dataset har --experiments 3 --limit 300 --out runs/har_subset
python -m src.evaluate --dataset diabetes --limit 250 --quick --out runs/diabetes_subset
~~~

After preparing the data and provisioning sufficient memory, the command requesting all full grids is `python -m src.evaluate --dataset all --out runs/full`. The default memory guard will reject the full Diabetes run. The quick flag reduces grids and caps sweeps at eight. It does not automatically sample rows. Each limit creates a reproducible random subset without replacement. It changes the clustering task.

| Experiment | Procedure | Output |
|---|---|---|
| I | MEGA and AP damping 0, 0.3, 0.6, 0.9 through the full iteration cap | Figure 5, FMI and NMI |
| II | Requested counts 2–10, seven baseline families and two AP settings | Figure 6, average F1 and NMI |
| III | MEGA with Euclidean, Jaccard and cosine distances | Figure 7, average F1 |
| IV | Random, uniform and similarity initializations | Figure 8, FMI |
| V | Reuse IV marginals for thresholds 0.1–0.9 | Figure 9, mean average F1 across the three initializations |

The field axis means iteration for I, requested cluster count for II and III, a placeholder 0 for IV, and threshold for V. The achieved field excludes noise. DBSCAN noise is a separate category for scoring. Empty partitions and unattained counts have blank scores. FMI is undefined for zero pair denominators. Figure 9 leaves a gap when any initialization is undefined. Scores use class-weighted best-cluster F1 (56), pair FMI (57), arithmetic NMI (58). No train/test split is imposed. All evaluation is in-sample.

Per-dataset candidates.csv contains the baseline search results. AP and DBSCAN use the first encountered solution for each achieved count. AP starts with off-diagonal preference quantiles and refines jumps. NJW minimizes embedding inertia across kernel scales. Degenerate kernels are logged. Average link uses precomputed distances. K-means++ and full-covariance Gaussian mixtures use feature rows. The HDP proxy selects the highest in-sample F1, so it uses labels during selection. These tuning policies are estimates where the article omits settings.

## Data layout and provenance

The following names are relative to data_dir in config.yaml. A prepared file named diabetes.npz, har.npz, wfrn.npz or zkc.npz takes precedence over raw input. Use keys X for a numeric two-dimensional feature array and y for numeric or Unicode labels. Object arrays are rejected. Keep source row order. The loader returns zero-based row IDs. Graph features are adjacency rows.

| Dataset | Raw input | Processing |
|---|---|---|
| [ZKC](https://networkx.org/documentation/stable/_modules/networkx/generators/social.html#karate_club_graph) | Bundled zkc.edges and zkc.labels | 34 vertices, 78 undirected links. Edge list derived from nonzero connections in the NetworkX Zachary data, ignoring weights. Label 1 is Mr. Hi, 0 is Officer. Source study W. W. Zachary (1977), *Journal of Anthropological Research* 33, 452–473. |
| [HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | UCI HAR Dataset/train/X_train.txt, y_train.txt and corresponding test files | Stack train then test, 10,299 × 561. Subject IDs excluded. |
| [WFRN](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) | sensor_readings_24.data | Headerless CSV with 24 sensor readings followed by action, 5,456 rows. |
| [Diabetes](https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999+2008) | diabetic_data.csv | Separate readmitted, remove encounter and patient IDs, retain encounters, encode categorical fields and remaining ID categories, impute numeric medians. Actual width is recorded. Use the original engineered 143 columns if recovered. |

The loaders read local files. No medical records are bundled. Use only authorized data and keep outputs with row identifiers private.

## Numerical choices and limits

- Table 1 supplies both weights. Eq. (52) normalizes over two states. Defaults use exp(−distance / median positive distance) off the diagonal, zero preference and sigmoid initialization. Change mega.init to row for row-softmax. For Jaccard, nonbinary attributes are thresholded above their column medians. Diabetes uses Jaccard provisionally. The config controls the update metric separately from the initial score metric in IV and V.
- The default schedule is row-major in-place. Frozen updates use an entire previous sweep. Both have cached log-products with explicit zero counts. src/model.py also includes the direct cubic oracle. Near ties can amplify floating-point differences. No additional noise or forced fallback cluster is injected. The largest diagonal scores determine a prescribed k. Ties go to the lowest index. Self-assignment defaults to true.
- AP uses conventional column indexing and damped responsibility then availability. Set experiments.ap_indexing to printed to test the availability indices printed in Eq. (5). Eq. (7) follows substitution of Eqs. (3)–(4). The AP traces omit library postprocessing. The scikit-learn comparator was checked on a small two-group fixture only.
- The original modified bnpy 0.1.5 model is unavailable. The optional comparison labeled HDP proxy implements a finite weak-limit hierarchy with a standard normal prior on means, identity observation covariance, standardized inputs and auxiliary table counts. The runner uses one group because the paper gives no grouping rule. Its scores cannot establish the original HDP results. Set concentrations to an empty list to omit it.
- A preflight estimates dense working memory as 24 float64 matrices. This is a conservative planning heuristic, not a measured peak. For 100,000 rows a single matrix requires 80 GB and the guard estimates 1,920 GB. No out-of-core or sparse approximation is silently applied. Full AP grids and spectral decompositions can also be very expensive. Adjust memory_gb only after checking capacity.
- The original library versions, unresolved equations, and the lower bound on Eq. (56) are documented in BLUEPRINT.md. Diagnostic fit convergence measures the change in marginal probabilities. It does not certify monotonicity of the variational objective.

## Optional CPU acceleration

The ordinary commands need no compiler. For larger row-major runs on Linux with a C++17 compiler, build the native kernel locally. Avoid fast-math because threshold decisions can change with rounding.

~~~bash
g++ -O3 -std=c++17 -fPIC -shared src/fast.cpp -o src/mega_fast.so
python test_pipeline.py
python -m src.train --dataset zkc --schedule native --out runs/native
~~~

When the compiled library is present, the test runner also compares it to direct products. The native kernel uses linear auxiliary storage beyond the dense score, old and new probability matrices. It accelerates MEGA updates only. The archive includes source and no platform-specific executable.
