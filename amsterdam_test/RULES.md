# Second city: Amsterdam (rules fixed 25 December 2026, before the test was run)

**Question.** Does what the Pasadena test showed hold in a city with other streets, trees, photos and cameras? The paper
names this as its main limit. Every result below is reported whatever it shows.

## 1. What had been seen when these rules were written
- The documentation of the services, and reference data only: number and length of streets, register trees, photos and
  planting dates per neighbourhood, and the share of kerb that is empty according to the register (about 31 % at 12 m in
  the test neighbourhoods).
- By eye: 12 photos, 11 of them in and around Gerrit van der Veenstraat (Zuid) and one in Spaarndammerbuurt-Noordwest
  (EB04). They showed that the centre of each image looks north and that two different vehicles were used. Every
  neighbourhood within 300 m of the photos in Zuid is left out of the samples (KD06, KD07, KD10, KJ01-KJ06); EB04 is in
  no sample. The nearest sampled neighbourhood is 390 m from any of these photos.
- The detector was run on 7 of these photos of the left-out street, as a technical check: 10 to 13 of 15 register trees
  were found within 4 m, and the overlap of the photos gave a camera height of about 2.2 m. Two choices were made after
  it: boxes with a score from 0.10 (not 0.25) are used for the camera height, because the seven photos gave no pair at
  0.25; and the images are turned to the driving direction, because the seam at the image edge cut trees in two (on these
  photos this found no more trees).
- No photo from a test, setup or training neighbourhood had been opened, and no detector had been run there.

## 2. Data
| Data | Source | Licence |
|---|---|---|
| 360-degree photos of 2025 (June to October), one every 5 m | City of Amsterdam, panorama API | CC BY 4.0 |
| Tree register (324,268 records on 25 December 2026) | City of Amsterdam, `bomen/stamgegevens` | CC0 |
| Felling and replanting, with dates (35,074 records) | City of Amsterdam, `bomen/kapenherplant` | public |
| Street network | National road register NWB (Rijkswaterstaat, PDOK) | CC0 |
| Canopy height, 1 m, from satellite images | Meta and WRI, version 2 | CC BY 4.0 |

## 3. Sample
- Eligible: neighbourhoods (*buurten*) with at least 2 km of municipal street and 100 register trees within 12 m of it,
  without those left out in section 1: 331 of 518, in eight districts.
- Within each district, neighbourhoods are ranked by the SHA-256 of `amsterdam-2025|` + code. Ranks 1 to 5 are **test**
  (40 neighbourhoods, 183 km of street, 12,000 street trees), rank 6 is **setup** (8), ranks 7 to 11 are **training** (40).
  The list is in `neighbourhoods.json`, the frame in `sample_frame.csv`.
- A street belongs to the neighbourhood that holds its midpoint.

## 4. Map A: the released Pasadena detector, unchanged (main analysis)
No Amsterdam tree is used to make this map. All settings are those chosen on the Pasadena validation area:

| Step | Setting |
|---|---|
| Photos | 2025, levelled; within 8 m of a street of the sample; thinned to at least 8 m apart (about 10 m along a drive) |
| Image | 1,664 x 832 px, turned so that the driving direction is in the centre, as in the photos the detector was trained on |
| Detector | `pasadena_retrained_student.pt`, 1,280 px, confidence 0.05, IoU 0.5 |
| Distance | camera height / tan(angle below the horizon) of the bottom centre of the box; up to 15 m |
| Merging | 5 m, by score; tree positions from 1 view, gaps from 2 views |
| Street side | nearest street within 12 m |
| Empty kerb | no tree within S = 12 m on that side; 10 m left out at street ends; sides with at least one register tree |

**Camera height.** The city does not publish it. It is measured from the photos alone: two bearings to one trunk from two
photos of a drive give its distance, and the height is the one that puts the bottom of the box at that distance. Per drive
the most common height is used: the peak of all pairs of boxes with a score of at least 0.10, 4 to 45 degrees below the
horizon, in photos 4 to 20 m apart, whose bearings cross at 25 degrees or more at 2 to 15 m from both photos, and whose
two heights agree within 15 %. A drive with fewer than 40 pairs in the peak takes the
height of its vehicle type. In simulated drives this found the true height to within 2.5 %.

## 5. Streets
Named municipal streets for cars (types RB, HR, PAR, VWG, ERF of the register). Sections of one street are joined where
exactly two meet and split at every junction, as in Pasadena. A point counts as photographed if a used photo lies within
10 m; other points are left out.

## 6. Trees on the photo days
The register is 14 to 18 months younger than the photos. With the felling and planting dates, each record is **present**,
**later** (planted after the photos), **vacant** (felled before the photos, not yet replaced) or **unknown** (date missing
or inside the photo period; a tree without a planting year counts as present if it is over 6 m tall). Photo days are those
of the photos within 20 m. Kerb within S of an unknown tree is left out, and unknown trees are neither right nor wrong.
The rules are coded in `ams_state.py` and tested case by case.

## 7. Main outcomes (map A, 40 test neighbourhoods)
Intervals are 95 %, from 2,000 resamples of whole neighbourhoods.

1. **Empty kerb at 12 m.** Share of the empty kerb that is found, share of the flagged kerb that is truly empty, and lift
   (truly empty / expected by chance). *The Pasadena result carries over if the lower limit of the lift is above 1.5.*
   Pasadena: 78 %, 49 %, 2.9.
2. **The rule of the paper.** Share of present street trees (within 12 m of a test street and 15 m of a used photo) with a
   mapped tree within 4 m. *At least 70 %: individual gaps may be shown; 40 to 70 %: trees per km; below 40 %: no map.*
   The rule is then compared with outcome 1: was it right, too strict or too lax?
3. **Eq. (2) as a forecast.** For each neighbourhood with at least 1 km of planted kerb, Eq. (2) predicts the share of
   planted kerb shown as empty from the detection rate of outcome 2 and the median tree spacing on its street sides of at
   least 100 m; where that spacing is 24 m or more, the forecast is one minus the detection rate. *Useful if its median
   error is smaller than that of assuming the Pasadena value (16.4 %) everywhere.*
4. **Scale without surveyed trees.** Boxes with a score of at least 0.25 that can only be one register tree, judged by
   direction alone (one present tree within 2.5 degrees and 25 m, no other within 6 degrees), give pairs of computed and
   surveyed distance. *The height from
   the photos is right if the median ratio lies between 0.90 and 1.10.*

## 8. Further outcomes (reported, no pass mark)
- Tree positions as in Pasadena: share within 10 m of a present tree, median distance, AP@4 m; trees found by height class.
- Spacings of 8, 10 and 15 m.
- **Places planted after the photos**, in all 88 neighbourhoods and at spacings of 8 and 12 m: share that lies in kerb
  flagged as empty, against the share of kerb flagged in the same neighbourhood; likewise places where a tree had been
  felled and not replaced.
- **Satellite canopy map** on the same kerb. Its three settings (height 2, 3 or 5 m; half-window 2 to 12 m; canopy share 0
  to 20 %) are chosen on the setup neighbourhoods against the register, which favours it. Compared: found, truly empty, F1;
  also kerb flagged by both.
- **Depth network** (Depth Anything V2, metric, outdoor, large) at up to 4,000 of the trees of outcome 4 that stand 3 to
  20 m away: ratio to the surveyed distance as published, with the factor fitted in Pasadena (0.44), and with a factor
  fitted in the other Amsterdam neighbourhoods.
- Sensitivity: camera height -10 %, +10 % and 3.0 m; one view instead of two; unknown trees counted as present or absent.

## 9. Checks that stop the run
Before any test photo is opened, box directions in the setup neighbourhoods must agree with the register at least 1.5
times as often as after a turn by 90, 180 or 270 degrees. The run also stops if more than 10 % of the photos cannot be
downloaded or the detector file differs from the released one.

## 10. Map B: the detector retrained on Amsterdam (second step, run whatever map A shows)
- Labels without drawing a box: a box of map A in the training neighbourhoods becomes a label if its score is at least
  0.10 and it lies within 4 m of a present register tree and 20 m of the camera, or if its score is at least 0.60. A photo
  is used only if every present register tree within 15 m of it is matched and no unknown tree is that near (12 m, then
  10 m, if fewer than 1,500 photos qualify).
- Training starts from the released detector: 1,280 px, up to 40 epochs, early stopping after 10, batch 8, seed 0, at most
  8 hours. Model selection uses photos of the setup neighbourhoods labelled by the same rule.
- The map is built with the settings of section 4 and scored once on the 40 test neighbourhoods (outcomes 1 to 3).

## 11. Reporting
Map A is the main result and map B is reported beside it. Changes made after this date are added below as dated amendments
that say what had been seen by then.

## 12. Code frozen with these rules (SHA-256)
| File | Checksum |
|---|---|
| `train.py (the whole Kaggle job)` | `f8f7da4413de25b1f12482935027e24eb54031407f0bd235c394369847f60c40` |
| `ams_lib.py` | `621241f17823f80644a6171cc4ce4bcf991961d49098a082922043d210b72ceb` |
| `ams_state.py` | `2496662d9db3666440e57df682c5e6ce5bbe9fe99e20560758a36b0d7fe141bf` |
| `ams_score.py` | `baa8c799675d3e06edb0995e855922dbaf5488bbc542ed243feb29ea5cc58e09` |
| `neighbourhoods.json` | `9f20ef2a72937a4646982f2c6ddf5297301fb47cdafeb5eb75a67f5c686a0e58` |

Before the run the scoring code saw made-up data only. On the same input it gives the same merged trees, empty kerb and
street sides as the Pasadena code and the same score for the published Pasadena map (AP@4 m 0.640, recall 0.851). It passes
23 cases of the tree-state rules, and when the whole job is run against imitated web services it returns the known answers
of a made-up city.

## Amendments
**1. 25 December 2026, 12:27 (Dhaka time).** The first run of the job stopped after three minutes: while the tree register was
being downloaded, the city's server sent one reply that was not data. Seen by then: the counts in the log (183.4 km of test
street; 85,547 photos on the sampled streets, 38,226 of them left after thinning, 16,655 of these in the test
neighbourhoods). No photo had been downloaded and no detector had been run. The job now asks again after such a reply.
No rule, setting, sample or scoring code was changed. New checksum of `train.py`:
`afd56e4087a25f89c5b59fcf4cc63c7254f7ec88dca187334c2c7a4f0125f180`.

**2. 25 December 2026, 12:41.** The second run stopped at the same step: one neighbourhood (TJ01) has exactly 1,000 register
trees, and the job asked for a second page that does not exist. Seen by then: the same counts as before; no photo had been
downloaded. The job now follows the server's own page links, and it asks again for a photo that arrives empty. No rule,
setting, sample or scoring code was changed. New checksum of `train.py`:
`76e134ff3da9c954606d0ab7f42e2143a870333dfce5b40ae83f4ffd8b375327`.

Before the next full run the job is rehearsed from start to end on the neighbourhoods that section 1 left out of the samples
(test: KD06, KJ02, KJ03, KJ04, KJ05; setup: KD07, KJ06; training: KD10; only this list differs). What it finds there is no
part of the test and changes no rule.

**3. 25 December 2026, 13:12.** The code of the second step (section 10) is added: `job_retrain/retrain.py`, checksum
`d3a77a2baaa727568436c321a3cb4b83948ec4c5a52ca5c5e4201fd529327be9`.
It was written while the full run was going on, before any of its results had been looked at. Seen by then: of the full run,
only the number of photos and that it passed the check of section 9; and the results of the rehearsal of amendment 2, which
ran to the end without a change to the code (five left-out neighbourhoods, 19 km of kerb, 1,560 trees): 84 % of the trees
found; empty kerb at 12 m: 89 % found, 34 % of the flagged kerb truly empty, lift 2.6 (2.2 to 3.1); median error of Eq. (2)
0.135 against 0.051 for the Pasadena value, so not useful there; computed/surveyed distance 1.03. Points that section 10
left open: the distance of 15, 12 or 10 m is settled on the training photos and used for the setup photos too; other
training settings are those of the Pasadena retraining; the camera height is measured again from the boxes of the new
detector; only the test neighbourhoods are mapped.

**4. 25 December 2026, 16:07. A second witness for empty kerb, and a test of it in 40 new neighbourhoods.**

*Seen by then.* Everything the first test produced (map A, 40 test neighbourhoods, 161 km of kerb):

| Outcome of section 7 | Result (95 % interval) | Pass mark |
|---|---|---|
| 1. Empty kerb: found / truly empty / lift | 92 % (89 to 95) / 55 % (49 to 61) / 1.63 (1.46 to 1.85) | **missed** (1.46 is below 1.5) |
| 2. Trees found | 67 % (62 to 72) of 10,890: trees per km only | rule applied |
| 3. Median error of Eq. (2) | 0.098, against 0.217 for the Pasadena value | met |
| 4. Computed / surveyed distance | 1.02 | met |

So the photo map finds nearly all empty kerb, but almost half of what it calls empty holds a tree it missed. The registers of
all 88 neighbourhoods and of both Pasadena areas, with the detector's boxes there, were then used to design what follows.
They are no test of it.

*Dropped.* Section 10 (retraining on Amsterdam) was not run and will not be: the authors decided so after seeing the results
above, because the question is now what one fixed method can do in a city without local training. No map B exists.

*The rule.* The photo map stays as it is. Each metre of kerb gets one of three labels, with S = 12 m as before:

| Label | Condition |
|---|---|
| **tree** | a tree seen in two or more photos stands within S along that side (map A) |
| **empty** | map A calls it empty, and both witnesses agree: no photo within 20 m shows even one doubtful box (score 0.05 or more) that falls within S on that side; and canopy of 3 m or more covers at most 10 % of the ground (S either way along the street, 1 to 12 m beside its line; one crown 6 m wide covers 11 %) |
| **unsure** | the rest of what map A calls empty |

Nothing is trained, no photo is looked at again, and code and settings are the same in Pasadena and Amsterdam. The register only
checks the labels. The canopy is version 2 of the Meta/WRI map named in section 2. If photos miss a share F of the occupied
kerb, canopy misses G, and both miss K x F x G, the odds that kerb on which both see nothing is truly empty are
(1 - occ) / occ x E / (K x F x G), where occ is the occupied share and E the share of empty kerb on which both see nothing
[Eq. (3)]. K = 1 if the two fail independently.

*What it gives where it was designed* (no test):

| | Pasadena validation | Pasadena test | Amsterdam, 40 test | Amsterdam, 40 training | Amsterdam, 8 setup |
|---|---|---|---|---|---|
| map A empty: truly empty | 45 % | 49 % | 55 % | 54 % | 61 % |
| **empty**: truly empty (95 %) | 64 % (41 to 74) | 68 % (62 to 73) | 86 % (81 to 89) | 82 % (79 to 86) | 87 % (83 to 90) |
| **empty**: share of kerb / of all empty kerb | 4 / 20 % | 10 / 39 % | 22 / 55 % | 19 / 59 % | 23 / 62 % |
| **unsure**: truly empty | 40 % | 39 % | 36 % | 34 % | 39 % |
| K | 4.1 | 2.9 | 1.05 | 1.30 | 1.54 |

In Pasadena many trees are saplings that neither witness can see (15 % of the kerb labelled empty holds only trunks of 3 inches
or less), and the errors of the two go together.

*Also tried on the same data, and set aside:* percentages for every metre from a model without labels (it ordered the kerb nearly
as well as a model trained on the register, AUC 0.88 against 0.92 in Amsterdam and 0.84 against 0.90 in Pasadena, but its
percentages were too high, in Pasadena by almost 30 points); estimating both error rates from the agreement of the two
witnesses alone; error rates learned in Pasadena and used in Amsterdam; a model trained on the register of one city and used
in the other; canopy limits of 3 to 20 %, heights of 2, 3 and 5 m, windows of 8 and 12 m, and boxes up to 15, 20 and 25 m. The
limits above are round numbers. When one of them is changed at a time (S of 8, 10 or 15 m, canopy limit of 5 or 20 %, height of
2 or 5 m, boxes to 15 m only), the truly empty share of the kerb labelled empty stays between 81 and 88 % in the three Amsterdam
samples and between 63 and 73 % in the Pasadena test area.

*New sample.* Ranks 12 to 16 of the order fixed in section 3: 40 neighbourhoods, 213 km of street, 13,122 street trees
(`job/neighbourhoods_2.json`). Of these neighbourhoods only the counts in `sample_frame.csv` have been seen: no photo, no
detector result, no canopy and no position of a tree.

*Run.* The job of amendment 2 without a change to its code (`train.py`, same checksum); `job/run_second_test.py` replaces only the
line that lists the neighbourhoods. The setup neighbourhoods are the same eight; KD10, left out in section 1, stands in for the
training neighbourhoods so that the job runs as it is. The labels are scored once, with `src/witness_test.py`.

*Pass marks* (S = 12 m; 95 % intervals from 2,000 resamples of whole neighbourhoods):
- **A.** Kerb labelled empty: lower limit of the truly empty share above 70 %.
- **B.** Gain over what map A calls empty: lower limit above 10 points.
- **C.** Kerb labelled empty holds at least 40 % of all truly empty kerb.
- **D.** The percentages stated beforehand hold within 10 points: empty 84 %, unsure 36 %, tree 4 % truly empty (measured in the
  88 neighbourhoods already seen).

*Reported without a pass mark:*
- K (we expect less than 2).
- Truly empty share of the same length of kerb when it is chosen by a model trained on the register of the 88 seen
  neighbourhoods (gradient boosting on 12 measures from the same photos and canopy; we expect a difference of less than 5 points),
  by distance from any box, and by canopy alone.
- Empty kerb per neighbourhood from the three stated percentages, against map A: mean error, correlation, and how many of the 10
  emptiest neighbourhoods are among the 10 emptiest of the register.
- Stretches of empty kerb by length; places planted after the photos and vacant places by label. In the seen neighbourhoods
  most of these places are single trees missing between others and fall under unsure, not under empty.
- Spacings of 8, 10 and 15 m; canopy limits of 5 and 20 %, heights of 2 and 5 m, boxes to 15 m only.
- The four outcomes of section 7 for map A in the new neighbourhoods.

*Repair.* One felling date in the register has the year 0024; newer versions of pandas stop at it. `ams_state.py` now treats
dates outside 1900 to 2100 as missing, as the Kaggle run already did. All 537 numbers of the first test come out the same.

New code and lists (SHA-256):

| File | Checksum |
|---|---|
| `src/second_witness.py` | `d5eeddd04e90efdbc9c4b31dc638695fa6e81a3a1bb01effae9e1977332ef675` |
| `src/witness_test.py` | `825e6dd5aa4b49ec5bdb55e75342f51f6e413c0695a6d97b7bb68a843d5b6b23` |
| `src/ams_state.py` | `3d8095aefdab50871bfbbb4268cd33cd6db5fffd7b1c2266b7153d7d2c31a6cb` |
| `src/canopy_table.py` | `74536aadb937a733dbad1598ff8d21619b704fe50c6184b04105802986de2667` |
| `src/pasadena_tables.py` | `7a98970bb5ccc4b49cc5f9f29625c8cb585187ce1fad7b13fe3db73a2e848c91` |
| `src/pasadena_witness.py` | `a1526855947d9f15a1333233204acce1d24f1ee056b26bc69e71e9a31fb87ef1` |
| `job/run_second_test.py` | `9653b73e18fabb8c5f76c074e3d66abefbccd49b9d4976d057d20b47d297f805` |
| `job/neighbourhoods_2.json` | `a6b3fd8985552b23655d55be7a8a26798f28de80e03be19fdd1dc597155a0e3b` |
| `job_pasadena/pasadena_boxes.py` | `4b014c16c1f0e3303e4e69c52178e5dc2c0ba92ab43f73032b02a62dc38c13d6` |

**5. 25 December 2026, 17:35. Result of the second test.** The run of amendment 4 ended at 16:51 (40 minutes; no photo missing; box
directions agreed with the register in 0.60 of cases, against at most 0.05 after a turn). The labels were scored once, with
`src/witness_test.py` as published. No rule, setting or code of the test was changed.

| Mark | Required | Found (95 % interval) | |
|---|---|---|---|
| A | truly empty share of kerb labelled empty: lower limit above 70 % | 82.3 % (76.4 to 87.7) | met |
| B | gain over map A: lower limit above 10 points | 19.3 points (15.1 to 24.7) | met |
| C | at least 40 % of all truly empty kerb | 58.1 % (52.9 to 64.1) | met |
| D | stated percentages within 10 points | empty -1.9, **unsure +10.3**, tree +1.1 | **missed** |

Map A in the same 40 neighbourhoods (184 km of kerb): 63 % of what it calls empty is truly empty; lift 1.59 (1.42 to 1.79), so the
first mark of section 7 is missed again; 66 % of 11,499 trees found; median error of Eq. (2) 0.082, against 0.202 for the
Pasadena value; computed / surveyed distance 1.01.

As expected beforehand, K is below 2 (1.27; 1.09 to 1.46), and the same length of kerb chosen by a model trained on the register of the 88
seen neighbourhoods is hardly better (83.3 %; difference 1.0 point, 0.0 to 2.0).

*Added after the result was known, and no part of the test:* why D was missed (the new neighbourhoods have 40 % of empty kerb instead of
30 %; by Bayes' rule this alone turns the stated 36 % of unsure into 46 %, which is what was found); what each part of the rule
contributes; the number of neighbourhoods in which the label beats map A (all 30 with at least 300 m labelled empty); the sizes of the
trees behind false labels; and the dates of the satellite images (July 2018, April 2019 and September 2019 in the sampled
neighbourhoods). These come from `src/summary_tables.py`, which writes `results/parts.csv`, `results/per_unit.csv` and
`results/extra.json`.

*Added at 19:15, after the result was known, and no part of the test:* the same labels on street sides that are chosen without any
record, that is, sides with at least one tree on the photo map instead of in the register. Of the kerb labelled *empty* there, 92 %
(88 to 94) is truly empty in the 40 new neighbourhoods and 80 % (76 to 85) in the Pasadena test area; 90 % and 74 % if sides
without any recorded tree are left out (`src/frame_without_records.py`, `results/frame_without_records.json`).
