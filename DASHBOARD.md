# MEGA dashboard

Download or clone [Hamza AI Lab’s MEGA-Clustering repository](https://github.com/HamzaAILab/MEGA-Clustering) and open the project directory in VS Code. Run the following PowerShell commands from the directory containing config.yaml. Skip environment creation if you already have the project virtual environment.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe dashboard.py

Alternatively select the .venv interpreter in VS Code, then choose **MEGA - Open dashboard** in Run and Debug and press F5. The program opens a local URL in your default browser. If needed copy the URL printed in the terminal. Leave the terminal open and stop with Ctrl+C. The dashboard binds to 127.0.0.1 only. There is no cloud service or database.

The first run uses actual Zachary data, Jaccard distance and a **prescribed** k of 2. The opening preset uses similarity initialization, preference 0.7, median scale and frozen updates. The reference test gave F1 94.10%, FMI 88.32% and NMI 73.24%. Near ties can affect these results. To compare with the baseline threshold run, set preference to 0, choose In-place and use threshold 0.5. The dashboard reuses stored assignments for matching built-in inputs and settings, and computes scores from the returned assignments. CSV uploads bypass this cache. With the reconstruction defaults the two results differ considerably. The dashboard displays recomputed scores. See the [reproducibility notes](docs/REPRODUCIBILITY.md) for reproduction limits and data sources, and the [README](README.md) for the published article and citation. The visual projection does not affect the solver.

## Your data

Choose Import CSV. Use a UTF-8 comma-delimited file with a header, 2–500 observations, at most 1,000 numeric features, no missing values and a maximum file size of 4 MB. Remove ID columns. If ground truth is included, type its exact header in Label column to exclude it from the features and use it for evaluation. For the sample file data/example.csv enter class. Pick Euclidean for this example. Blanks in the metric cards mean unavailable or undefined. Reference codes follow first appearance in an imported file. Row IDs start at zero.

The local interface is intended for exploratory subsets. Python in-place sweeps may take time. Frozen mode uses a different update order. The other three built-in feature datasets are synthetic examples. The command-line experiment suite remains available for baseline comparisons and larger datasets.

## Results

Export CSV saves assignments, exemplar flags, diagonal probabilities and reference codes. Save run downloads a JSON record of the current parameters, map, assignments, metrics and history of sweeps. Each history entry contains sweep number, residual, changed labels and exemplar count in that order. Original feature rows are not included. Run history in the interface lasts only until the page reloads. Save important runs individually. Treat exports as sensitive if working with private data.
