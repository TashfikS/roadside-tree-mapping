# Second-city test: Amsterdam

Tests the Pasadena results of this project in a second city, with openly licensed photos that anyone can download again.
The rules in [`RULES.md`](RULES.md) and the code were fixed and published on 25 December 2026, before any result existed.
Results will be added here whatever they show.

| Path | Content |
|---|---|
| `RULES.md` | sample, settings, outcomes and pass marks; checksums of the code |
| `job/train.py`, `job/kernel-metadata.json` | the complete Kaggle job (one GPU, no data set needed) |
| `job_retrain/retrain.py`, `job_retrain/kernel-metadata.json` | second step: the detector retrained on Amsterdam photos; needs the output of the first job |
| `run.sh` | starts the first job with the Kaggle CLI, waits and downloads the results; for another account change the user name in `run.sh` and `job/kernel-metadata.json` |
| `src/` | mapping (`ams_lib.py`), state of each register tree on the photo days (`ams_state.py`), scoring (`ams_score.py`) |
| `job/amsterdam_transfer.py`, `job/amsterdam_retrain.py`, `job/build_job.py` | templates of the two jobs and the script that writes `train.py` and `retrain.py` from them |
| `job/neighbourhoods.json`, `job/sample_frame.csv` | the drawn neighbourhoods and the list they were drawn from |
| `test/` | tests on made-up data |

```bash
sha256sum job/train.py job_retrain/retrain.py src/*.py job/neighbourhoods.json   # compare with section 12 and the amendments in RULES.md
python test/test_state.py                                   # rules for trees felled or planted around the photo days
python test/test_same_as_pasadena.py ..                     # same answers as the Pasadena code on the same input
python test/run_fake_job.py                                 # both jobs against imitated web services (needs torch, ultralytics,
                                                            # rasterio, and the released detector in weights/)
```

Comments in the code use two working names: `protocols/ams_prereg.md` is `RULES.md`, and `kaggle_jobs/templates/` is `job/`.
The code was left as it is so that the checksums hold.

Photos and tree data: Gemeente Amsterdam (panoramas CC BY 4.0, tree register CC0). Streets: Rijkswaterstaat, Nationaal
Wegenbestand (CC0). Canopy height: Meta and World Resources Institute (CC BY 4.0). No photo is stored in this repository.
