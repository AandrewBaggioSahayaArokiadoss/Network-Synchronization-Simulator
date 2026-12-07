# Network Synchronization Laboratory

A Python notebook to simulate identical dynamical systems coupled over a weighted directed graph and visualize whether their trajectories approach one another.

## Get started

1. Open [`network_synchronization.ipynb`](network_synchronization.ipynb) in Jupyter or upload it to [Google Colab](https://colab.research.google.com/). For local Jupyter, install the packages with `pip install -r requirements.txt` (and install JupyterLab if needed).
2. Run the code cells in sections 1–8 in order. The default model is Rössler; edit **Edit intrinsic dynamics** to use your own system. Edit the custom coupling cell only if needed.
3. In **Enter your weighted digraph**, choose a preset or supply edges, an adjacency matrix or a CSV file. Run **Graph check and experiment settings** and choose the coupling, initial conditions and stopping criteria.
4. Run **Run simulation**, review the parameters, and type `y` to start. At checkpoints, choose whether to continue. If widgets do not appear, set `USE_FORMS = False` in the graph input cell and run the simulation cell for text prompts.
5. Inspect the plots and final states. Optionally export figures/data or make a colored network animation using the later cells.

## Input conventions

An edge `1,2,0.5` means vertex 1 sends to vertex 2 with weight 0.5. Separate edges or matrix rows with semicolons. The adjacency matrix has receivers as rows and senders as columns. Weights are positive; matrix zeros mean no edge. A network without a unique root SCC requires an explicit override.

Choose diffusive coupling (Laplacian) or linear coupling (adjacency-based), independently of the output function. For adjacency-based coupling, unequal weighted indegrees may prevent equal states from remaining equal. Neither rootedness nor a small finite-time numerical error proves asymptotic synchronization.

## Results

The notebook plots selected state distances, maximum pairwise distance and RMS disagreement. The `result` object stores the full trajectories and errors; `final_states` stores the last state of every vertex. Optional exports include PNG/SVG/EPS plots, CSV/NPZ data, JSON settings, and GIF animation.

[`PROMPT.md`](PROMPT.md) contains the specification for regenerating the notebook in another programming language.

For a terminal-only alternative, run `python network_synchronization.py`. A graphical Matplotlib backend is needed for live plots.

## Validation

Section 16 contains deterministic solver and graph checks. The form configuration, confirmation/checkpoint logic, exports and terminal fallback were tested programmatically; live widget rendering in Jupyter/Colab was not verified.
