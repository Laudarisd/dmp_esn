# DMP research companion

Upload the contents of this folder to the root of your GitHub Pages publishing directory (or `docs/` if configured). Enable Pages for the corresponding branch and folder. `index.html` is the entry point; keep the JS, figures and PDF alongside it. For local use run `python -m http.server 8000` in this directory, then open http://localhost:8000. The separate standalone HTML uses an embedded worker and figures.

Live experiments use browser-scale reservoirs (12–160), direct observed-input h-step forecasts, Wfb=0, and paired initialization seeds. Reported paper results are separate. Lorenz and multivariate cases are exploratory. No external dependencies. Spectral radius is an estimate. Export JSON records configuration, paired metrics, first-seed spectra, masks and forecasts, and the last sweep.

The numerical engine was smoke-tested in Node across Mackey–Glass and Lorenz generators; browser end-to-end validation was blocked by the execution environment. The paper's real-world raw data are not included in this companion.
