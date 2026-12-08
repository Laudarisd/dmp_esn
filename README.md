<h1 align="center">DMP-ESN</h1>

<h3 align="center">Rethinking Reservoir Pruning: A Dynamical Perspective for Echo State Networks</h3>

<p align="center"><strong>Sudip Laudari · Puspa Raj Adhikari</strong></p>

<p align="center"><a href="https://laudarisd.github.io/dmp_esn/">Live experiments</a> · <a href="experiment_page/paper.pdf">Paper</a></p>

<p align="center">
  <kbd>Echo State Networks</kbd>
  <kbd>Reservoir Computing</kbd>
  <kbd>Structured Pruning</kbd>
  <kbd>Dynamical Modes</kbd>
  <kbd>Time-series Forecasting</kbd>
  <kbd>Efficient Inference</kbd>
</p>

<p align="center"><img src="experiment_page/esn-architecture.png" alt="ESN architecture with input, recurrent reservoir, and output layers" width="760"></p>

<p align="center"><em>Echo State Network architecture with input weights, recurrent reservoir weights, readout weights, and optional output feedback.</em></p>

## Introduction

Echo State Networks use a fixed recurrent reservoir and train only a linear readout. Their efficiency depends strongly on reservoir size, yet common pruning rules often use weight magnitude or graph structure without measuring the dynamics produced by the input.

Dynamical Mode Pruning (DMP) uses the trajectory-averaged Jacobian Gramian to identify the neurons that contribute most to dominant input-driven transition modes. The resulting compact reservoir preserves the selected coordinates of the original system and supports efficient readout retraining.

## Method

For a leaky ESN,

$$
\mathbf{x}(t+1)=(1-a)\mathbf{x}(t)+a\,f\!\left(W\mathbf{x}(t)+W^{\mathrm{in}}\mathbf{u}(t+1)\right).
$$

The local transition Jacobian and trajectory-averaged Gramian are

$$
J(t)=(1-a)I+aD(t)W,
\qquad
\mathcal{G}=\frac{1}{T}\sum_{t=1}^{T}J(t)^\top J(t).
$$

After retaining the leading modes whose cumulative normalized energy reaches $\tau$, DMP scores neuron $i$ as

$$
\eta_i=\sum_{k=1}^{r}\widetilde{\lambda}_k V_{ik}^{2}.
$$

The highest-scoring neurons are retained, the corresponding principal submatrix of $W$ is extracted, and only the readout is refitted.

<p align="center"><img src="experiment_page/framework.png" alt="DMP method workflow" width="900"></p>

## Live experiment page

Open `index.html` through a local HTTP server or visit the GitHub Pages deployment. The default Mackey–Glass experiment runs automatically; changing a valid setting recomputes the plots.

```bash
python -m http.server 8000
```

Then open `http://localhost:8000`.

## Run the experiments

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/Laudarisd/dmp_esn.git
cd dmp_esn
python -m venv .venv
pip install -r requirements.txt
```

Run the broad benchmark:

```bash
python main_train.py
```

Run a quick controlled experiment:

```bash
python run_supplementary.py --config configs/supplementary_experiments.yml --quick
```

Run the complete controlled suite:

```bash
python run_supplementary.py --config configs/supplementary_experiments.yml
```

The experiment settings are defined in `configs/main_experiments.yml` and `configs/supplementary_experiments.yml`.

## Data and reproducibility

The repository includes Mackey–Glass, electricity, temperature, wind, and solar time series. Controlled experiments use chronological splits, leakage-safe normalization, fixed random seeds, matched reservoirs, and targets that do not cross the test boundary.

## Citation

```bibtex
@inproceedings{dmp_esn_2026,
  title     = {Rethinking Reservoir Pruning: A Dynamical Perspective for Echo State Networks},
  author    = {Sudip Laudari and Puspa Raj Adhikari},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
