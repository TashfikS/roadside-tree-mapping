# Second-city test: Amsterdam

Tests the Pasadena results of this project in a second city, with openly licensed photos that anyone can download again.
The rules in [`RULES.md`](RULES.md) and the code of each test were fixed and published on 25 December 2026, before that test was run.

Two tests: **(1)** the Pasadena map, unchanged, in 40 neighbourhoods (sections 1 to 9 of the rules);
**(2)** a second witness for empty kerb, designed on the data of the first test and checked once in 40 new neighbourhoods
(amendment 4; results in amendment 5).

## Results

| | Test 1: 40 neighbourhoods | Test 2: 40 new neighbourhoods |
|---|---|---|
| Kerb examined | 161 km | 184 km |
| Photo map: truly empty share of what it calls empty | 55 % (49 to 61) | 63 % (55 to 70) |
| Photo map: share of all empty kerb it finds | 92 % | 95 % |
| **Labelled empty** (photos and satellite both silent): truly empty | designed here: 86 % | **82 % (76 to 88)** |
| Labelled empty: share of all empty kerb | 55 % | 58 % |
| Labelled empty, on street sides chosen without any record (looked at afterwards): truly empty | 90 % | 92 % (88 to 94) |
| Labelled unsure: truly empty | 36 % | 46 % |
| Trees found | 67 % of 10,890 | 66 % of 11,499 |
| Computed / surveyed distance, no surveyed tree used | 1.02 | 1.01 |

Pass marks: in test 1, two of three were met; the lift of the photo map was missed (1.46 instead of 1.5 at the lower limit). In test 2,
three of four were met; the share of *unsure* kerb that is truly empty was 10.3 points off instead of at most 10. Brackets: 95 % intervals.

| Path | Content |
|---|---|
| `RULES.md` | sample, settings, outcomes and pass marks; checksums of the code |
| `job/train.py`, `job/kernel-metadata.json` | the complete Kaggle job (one GPU, no data set needed) |
| `job/run_second_test.py`, `job/neighbourhoods_2.json` | runs the same job on the 40 new neighbourhoods of the second test |
| `job_pasadena/pasadena_boxes.py` | Kaggle job: boxes of the released detector on the Pasadena panoramas, and canopy heights beside the streets of both cities |
| `job_retrain/retrain.py`, `job_retrain/kernel-metadata.json` | the detector retrained on Amsterdam photos: **dropped, never run** (amendment 4) |
| `run.sh` | starts the first job with the Kaggle CLI, waits and downloads the results; for another account change the user name in `run.sh` and `job/kernel-metadata.json` |
| `src/` | mapping (`ams_lib.py`), state of each register tree on the photo days (`ams_state.py`), scoring of the first test (`ams_score.py`) |
| `src/second_witness.py`, `src/witness_test.py` | the second witness (three labels) and its test in the new neighbourhoods |
| `src/pasadena_tables.py`, `src/pasadena_witness.py`, `src/canopy_table.py` | the same labels in Pasadena; canopy table for all 88 neighbourhoods of the first run |
| `job/amsterdam_transfer.py`, `job/amsterdam_retrain.py`, `job/build_job.py` | templates of the two jobs and the script that writes `train.py` and `retrain.py` from them |
| `job/neighbourhoods.json`, `job/sample_frame.csv` | the drawn neighbourhoods and the list they were drawn from |
| `results/` | results of both tests; [`results/README.md`](results/README.md) explains the files |
| `src/summary_tables.py` | tables behind the figures, written after the second test |
| `src/frame_without_records.py` | the labels on street sides chosen by the photo map instead of the register, written after the second test |
| `test/` | tests on made-up data |

```bash
sha256sum job/train.py job_retrain/retrain.py src/*.py job/neighbourhoods.json   # compare with section 12 and the amendments in RULES.md
python test/test_state.py                                   # rules for trees felled or planted around the photo days
python test/test_same_as_pasadena.py ..                     # same answers as the Pasadena code on the same input
python test/test_second_witness.py                          # the three labels against a slow version written from the rules
python test/run_fake_job.py                                 # both jobs against imitated web services (needs torch, ultralytics,
                                                            # rasterio, and the released detector in weights/)
```

To repeat the second test: run `job/run_second_test.py` and, for the neighbourhoods seen before, `run.sh` and `job_pasadena/pasadena_boxes.py`
on Kaggle, then

```bash
python src/canopy_table.py amsterdam_canopy_strips.npz canopy_88.csv.gz
python src/witness_test.py NEW_OUTPUT FIRST_OUTPUT canopy_88.csv.gz     # the second test
python src/second_witness.py FIRST_OUTPUT test canopy_88.csv.gz         # the neighbourhoods the labels were designed on
python src/pasadena_witness.py PASADENA_OUTPUT                          # Pasadena
python src/summary_tables.py NEW_OUTPUT FIRST_OUTPUT canopy_88.csv.gz PASADENA_OUTPUT results   # parts.csv, per_unit.csv, extra.json
python src/frame_without_records.py NEW_OUTPUT FIRST_OUTPUT canopy_88.csv.gz PASADENA_OUTPUT results/frame_without_records.json
```

Comments in the code use two working names: `protocols/ams_prereg.md` is `RULES.md`, and `kaggle_jobs/templates/` is `job/`.
The code was left as it is so that the checksums hold.

Photos and tree data: Gemeente Amsterdam (panoramas CC BY 4.0, tree register CC0). Streets: Rijkswaterstaat, Nationaal
Wegenbestand (CC0). Canopy height: Meta and World Resources Institute (CC BY 4.0). No photo is stored in this repository.
