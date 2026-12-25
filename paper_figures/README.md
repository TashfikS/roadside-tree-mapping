# Figures and checks of the current manuscript

All figures are drawn from the result files in [`results/`](../results/) and [`amsterdam_test/results/`](../amsterdam_test/results/).
Run the commands from the main folder of the repository.

| File | Makes | Run |
|---|---|---|
| `make_fig1.py` | Figure 1: the whole method on one street in Amsterdam | `python paper_figures/make_fig1.py amsterdam_test/src FIRST_OUTPUT canopy_88.csv.gz amsterdam_canopy_strips.npz PHOTO_FOLDER amsterdam_test/results Figure_1.pdf` |
| `make_figs23.py` | Figures 2 and 3 | `python paper_figures/make_figs23.py results amsterdam_test/results .` |
| `make_fig4.py` | Figure 4: the highway | `python paper_figures/make_fig4.py results .` |
| `make_fig_s3.py` | Figure S3: trunk points | `python paper_figures/make_fig_s3.py .` |
| `make_figs56.py` | Figures S5 and S6: positions and distances; the Amsterdam samples | `python paper_figures/make_figs56.py amsterdam_test/src results amsterdam_test/results FIRST_OUTPUT NEW_OUTPUT .` |
| `eq2_simulation.py` | checks Eq. (2) by simulation | `python paper_figures/eq2_simulation.py` |
| `check_camera_height.py` | checks that a camera height of 3.0 m fits the Pasadena panoramas | `python paper_figures/check_camera_height.py results` |

`FIRST_OUTPUT` and `NEW_OUTPUT` are the output folders of the two Kaggle runs described in [`amsterdam_test/`](../amsterdam_test/).
`PHOTO_FOLDER` holds the two street photos of Figure 1. They are not stored here; `photo_source.txt` gives their addresses at the City of
Amsterdam (CC BY 4.0). The scripts for Figures S1, S2 and S4 are in [`figures/`](../figures/).
