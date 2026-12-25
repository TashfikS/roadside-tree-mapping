# Figures and checks of the current manuscript

All figures are drawn from the result files in [`results/`](../results/) and [`amsterdam_test/results/`](../amsterdam_test/results/).
Run the commands from the main folder of the repository.

| File | Makes | Run |
|---|---|---|
| `make_fig1.py` | Figure 1: data, method and output for Bangladesh, Pasadena and Amsterdam | `python paper_figures/make_fig1.py amsterdam_test/src FIRST_OUTPUT NEW_OUTPUT PASADENA_FOLDER PHOTO_FOLDER results amsterdam_test/results data/basemap_bangladesh_naturalearth.geojson Figure_1.pdf` |
| `make_fig2.py` | Figure 2: distances and positions in all three places; Figure S5 | `python paper_figures/make_fig2.py amsterdam_test/src results amsterdam_test/results FIRST_OUTPUT NEW_OUTPUT .` |
| `make_figs34.py` | Figure 3: Pasadena street map, missed trees and false gaps; Figure 4: the three labels | `python paper_figures/make_figs34.py amsterdam_test/src PASADENA_FOLDER results amsterdam_test/results .` |
| `make_fig5.py` | Figure 5: the highway in Bangladesh | `python paper_figures/make_fig5.py results amsterdam_test/results .` |
| `make_fig_s3.py` | Figure S3: trunk points | `python paper_figures/make_fig_s3.py .` |
| `make_fig_s6.py` | Figure S6: the Amsterdam samples | `python paper_figures/make_fig_s6.py amsterdam_test/src amsterdam_test/results FIRST_OUTPUT NEW_OUTPUT .` |
| `eq2_simulation.py` | checks Eq. (2) by simulation | `python paper_figures/eq2_simulation.py` |
| `check_camera_height.py` | checks that a camera height of 3.0 m fits the Pasadena panoramas | `python paper_figures/check_camera_height.py results` |

`FIRST_OUTPUT` and `NEW_OUTPUT` are the output folders of the two Kaggle runs described in [`amsterdam_test/`](../amsterdam_test/).
`PASADENA_FOLDER` is the output of [`amsterdam_test/job_pasadena/pasadena_boxes.py`](../amsterdam_test/job_pasadena/).
`PHOTO_FOLDER` holds the three photos of Figure 1. They are not stored here; `photo_source.txt` says where they come from and under
which licence. The scripts for Figures S1, S2 and S4 are in [`figures/`](../figures/).
