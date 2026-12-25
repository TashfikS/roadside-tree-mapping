# Results of the Amsterdam tests

| File | Content |
|---|---|
| `first_test_photo_map.json`, `second_test_photo_map.json` | the photo map (map A) in the 40 neighbourhoods of each test: empty kerb at four spacings, trees found, Eq. (2), distances, depth network, positions, satellite map alone, sensitivity |
| `first_test_photo_map_neighbourhoods.csv`, `second_test_photo_map_neighbourhoods.csv` | the same per neighbourhood |
| `second_test.json` | **the second test**: the three labels in 40 new neighbourhoods, the pass marks, the same length chosen in other ways, totals, sites, stretches, sensitivity |
| `seen_test.json`, `seen_train.json`, `seen_setup.json` | the three labels in the 88 neighbourhoods on which they were designed (no test) |
| `pasadena.json` | the three labels in the validation and test areas of Pasadena (also used for the design) |
| `parts.csv`, `per_unit.csv`, `extra.json` | what each part of the rule contributes in every sample; metres per label and neighbourhood; numbers added after the second test |
| `frame_without_records.json` | the three labels on street sides chosen in other ways: with a mapped tree, with a mapped and a recorded tree, with recorded trees that were all missed, and every photographed side (added after the second test) |

`S12` is the main spacing of 12 m; `S8`, `S10`, `S15`, `canopy_*` and `photos_to_15m` change one setting at a time. In these files `old_*` is the
photo map, `empty_*`, `unsure_*` and `tree_*` are the three labels, `*_kerb` is the share of the kerb examined, `*_truly_empty` the share that is
truly empty by the register, and `*_found` the share of all truly empty kerb that it holds. `ci95` holds 95 % intervals from 2,000 resamples of
whole neighbourhoods (200 for the changed settings).
