# MEGA — Exemplar-Based Clustering

**Hamza AI Lab** · Mohamed Hamza Ibrahim

## Overview & Abstract

[An exemplar-based clustering using efficient variational message passing](https://doi.org/10.1007/s10618-020-00720-w), published in *Data Mining and Knowledge Discovery*, 35(1), 248–289 (2021), introduces the MEGA clustering algorithm.

**Abstract**

Clustering is a crucial step in scientific data analysis and engineering systems. Thus, an efficient cluster analysis method often remains a key challenge. In this paper, we introduce a general purpose exemplar-based clustering method called (MEGA), which performs a novel message-passing strategy based on variational expectation–maximization and generalized arc-consistency techniques. Unlike message passing clustering methods, MEGA formulates the message-passing schema as E- and M-steps of variational expectation–maximization based on a reparameterized factor graph. It also exploits an adaptive variant of generalized arc consistency technique to perform a variational mean-field approximation in E-step to minimize a Kullback–Leibler divergence on the model evidence. Dissimilar to density-based clustering methods, MEGA has no sensitivity to initial parameters. In contrast to partition-based clustering methods, MEGA does not require pre-specifying the number of clusters. We focus on the binary-variable factor graph to model the clustering problem but MEGA is applicable to other graphical models in general. Our experiments on real-world problems demonstrate the efficiency of MEGA over existing prominent clustering algorithms such as Affinity propagation, Agglomerative, DBSCAN, K-means, and EM.

## Experimental Results & Key Figures

The published study evaluates MEGA on four real-world datasets: Diabetes, Human Activity Recognition (HAR), Wall-Following Robot Navigation (WFRN), and Zachary's Karate Club (ZKC). Clustering quality is measured using average F1, the Fowlkes–Mallows index (FMI), and normalized mutual information (NMI).

The following findings are reported in Section 4.4 of the [published article](https://doi.org/10.1007/s10618-020-00720-w). Figures 5–9 are the original figures from pages 279–282 of the article. Click any figure to view its full resolution.

<table>
<thead>
<tr><th width="55%">Published figure</th><th width="45%">Experiment and main published finding</th></tr>
</thead>
<tbody>
<tr>
<td width="55%" align="center"><strong>Figure 5</strong><br><a href="docs/published-figure-5.jpg"><img src="docs/published-figure-5.jpg" alt="Published Figure 5" width="450"></a></td>
<td width="45%" valign="top"><strong>Convergence vs. Affinity Propagation (AP)</strong><br><br>MEGA reached stable, more accurate results within 50 iterations on Diabetes, HAR and WFRN. On ZKC, MEGA required 12 iterations versus approximately 184 for AP with damping 0.9 to reach a comparable result.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 6</strong><br><a href="docs/published-figure-6.jpg"><img src="docs/published-figure-6.jpg" alt="Published Figure 6" width="450"></a></td>
<td width="45%" valign="top"><strong>Clustering accuracy across benchmark baselines</strong><br><br>Across requested cluster counts from 2 to 10, MEGA achieved the strongest overall average F1 and NMI results on the four datasets, compared with AP, K-means++, DBSCAN, EM (GMM), agglomerative clustering, spectral clustering (NJW) and HDP.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 7</strong><br><a href="docs/published-figure-7.jpg"><img src="docs/published-figure-7.jpg" alt="Published Figure 7" width="450"></a></td>
<td width="45%" valign="top"><strong>Sensitivity to similarity measures</strong><br><br>No distance measure dominated every dataset. Euclidean distance performed slightly better on HAR and WFRN, while Jaccard distance gave the best results on Diabetes and ZKC. Cosine distance was also evaluated.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 8</strong><br><a href="docs/published-figure-8.jpg"><img src="docs/published-figure-8.jpg" alt="Published Figure 8" width="450"></a></td>
<td width="45%" valign="top"><strong>Robustness to marginal initialization</strong><br><br>Random, uniform and similarity-based initialization produced broadly comparable FMI results, suggesting robustness to initialization in the tested settings.</td>
</tr>
<tr>
<td width="55%" align="center"><strong>Figure 9</strong><br><a href="docs/published-figure-9.jpg"><img src="docs/published-figure-9.jpg" alt="Published Figure 9" width="450"></a></td>
<td width="45%" valign="top"><strong>Effect of the magnetization threshold δ</strong><br><br>The article reports a plateau in average F1 for threshold values around 0.42–0.61 on Diabetes, HAR and WFRN, and 0.50–0.65 on ZKC. The best reported threshold across all four datasets was δ = 0.5.</td>
</tr>
</tbody>
</table>

These findings describe the original published experiments. This repository contains a reconstructed implementation, not the recovered original source code; its computed scores and regenerated figures may differ from the paper. See [reproducibility notes](docs/REPRODUCIBILITY.md) and [methodology blueprint](BLUEPRINT.md) for data provenance, implementation choices, verification and experimental commands.

## Running the Dashboard

The interactive MEGA dashboard runs locally in a web browser. Install [Python 3.12](https://www.python.org/downloads/) and download or clone the repository:

```bash
git clone https://github.com/HamzaAILab/MEGA-Clustering.git
cd MEGA-Clustering
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dashboard.py
```

The dashboard opens in your browser with the bundled Karate Club dataset. Keep the terminal open while using it; press **Ctrl+C** to stop the server.

For additional setup, CSV imports and result exports, see [DASHBOARD.md](https://github.com/HamzaAILab/MEGA-Clustering/blob/main/DASHBOARD.md) and the [Windows and VS Code guide](docs/MEGA_VSCode_Guide.docx).

## Optional CPU acceleration

The ordinary commands need no compiler. For larger row-major runs on Linux with a C++17 compiler, build the native kernel locally. Avoid fast-math because threshold decisions can change with rounding.

~~~bash
g++ -O3 -std=c++17 -fPIC -shared src/fast.cpp -o src/mega_fast.so
python test_pipeline.py
python -m src.train --dataset zkc --schedule native --out runs/native
~~~

When the compiled library is present, the test runner also compares it to direct products. The native kernel uses linear auxiliary storage beyond the dense score, old and new probability matrices. It accelerates MEGA updates only. The archive includes source and no platform-specific executable.

## How to Cite

Ibrahim, M. H., & Missaoui, R. (2021). An exemplar-based clustering using efficient variational message passing. *Data Mining and Knowledge Discovery, 35*(1), 248–289. https://doi.org/10.1007/s10618-020-00720-w

```bibtex
@article{ibrahim2021mega,
  author  = {Ibrahim, Mohamed Hamza and Missaoui, Rokia},
  title   = {An exemplar-based clustering using efficient variational message passing},
  journal = {Data Mining and Knowledge Discovery},
  year    = {2021},
  volume  = {35},
  number  = {1},
  pages   = {248--289},
  doi     = {10.1007/s10618-020-00720-w},
  url     = {https://doi.org/10.1007/s10618-020-00720-w}
}
```
