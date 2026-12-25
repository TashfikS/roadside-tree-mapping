# Second-city test: Amsterdam

Tests the Pasadena results of this project in a second city, with openly licensed photos that anyone can download again.
The rules in [`RULES.md`](RULES.md) and the code were fixed and published on 25 December 2026, before any result existed.
Results will be added here whatever they show.

| Path | Content |
|---|---|
| `RULES.md` | sample, settings, outcomes and pass marks; checksums of the code |
| `job/train.py`, `job/kernel-metadata.json` | the complete Kaggle job (one GPU, no data set needed) |
| `run.sh` | starts the job with the Kaggle CLI, waits and downloads the results; for another account change the user name in `run.sh` and `job/kernel-metadata.json` |
| `src/` | mapping (`ams_lib.py`), state of each register tree on the photo days (`ams_state.py`), scoring (`ams_score.py`) |
| `job/amsterdam_transfer.py`, `job/build_job.py` | template of the job and the script that writes `train.py` from it: `python job/build_job.py job` |
| `job/neighbourhoods.json`, `job/sample_frame.csv` | the drawn neighbourhoods and the list they were drawn from |
| `test/` | tests on made-up data |

```bash
sha256sum job/train.py src/*.py job/neighbourhoods.json     # compare with section 12 and the amendments in RULES.md
python test/test_state.py                                   # rules for trees felled or planted around the photo days
python test/test_same_as_pasadena.py ..                     # same answers as the Pasadena code on the same input
python test/run_fake_job.py                                 # whole job against imitated web services (needs torch, ultralytics,
                                                            # rasterio, and the released detector in weights/)
```

Comments in the code use two working names: `protocols/ams_prereg.md` is `RULES.md`, and `kaggle_jobs/templates/` is `job/`.
The code was left as it is so that the checksums hold.

Photos and tree data: Gemeente Amsterdam (panoramas CC BY 4.0, tree register CC0). Streets: Rijkswaterstaat, Nationaal
Wegenbestand (CC0). Canopy height: Meta and World Resources Institute (CC BY 4.0). No photo is stored in this repository.
