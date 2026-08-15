# Negative Example Generation Pipeline

Self-contained copy of the complete negative-example pipeline for the BioRED
dataset: raw input, generation code, preprocessing code, and all saved results.

BioRED annotates only positive relations. To train or evaluate a relation
extraction model you also need explicit negatives — entity pairs that co-occur
in the text but stand in no annotated relation. This pipeline generates them,
samples them at controlled negative:positive ratios (1:1, 2:1, 3:1), writes them
back as valid BioC JSON, and flattens the result to CSV.

Copied from the project root on 2026-08-12. The original relative directory
layout is preserved, so the notebooks and scripts run unchanged with this
folder as the working directory.

## Requirements

Python 3 (tested on 3.11.7).

```bash
pip install -r requirements.txt
```

The scripts (`preprocess.py`, `preprocess_negative_examples.py`) need only
`pandas`. The rest — `numpy`, `matplotlib`, `seaborn`, `jupyterlab`,
`ipykernel` — is for the analysis and plotting in the notebooks, so a
scripts-only run can `pip install pandas` and skip the file.

## Layout

```
Data/biored_data/            raw BioRED (Train/Dev/Test in BioC JSON, BioC XML, PubTator)
Data/*_preprocessed.csv      positives-only baselines
negative_examples_generation.ipynb      Stage 1 - generation
negative_examples/           Stage 2 - Enhanced BioC JSONs + CSVs
preprocess.py                Stage 3 - BioC JSON -> flat CSV (single file)
preprocess_negative_examples.py         Stage 3 - batch wrapper over the 6 Enhanced JSONs
preprocessed/                Stage 4 - flat CSVs
create_relation_specific_data.ipynb     Stage 5 - split by relation type
relation_specific/           Stage 5 - per-relation CSVs + analysis plots
```

## Pipeline

```
Data/biored_data/{Train,Test}.BioC.JSON          Stage 0  raw BioRED
            |
            v  negative_examples_generation.ipynb  Stage 1  generate + sample
            |
            v
negative_examples/{train,test}_negative_examples/  Stage 2  Enhanced JSON + CSVs
            |
            v  preprocess_negative_examples.py -> preprocess.py   Stage 3
            |
            v
preprocessed/{train,test}/*_preprocessed_{1,2,3}to1.csv  Stage 4  flat CSVs
            |
            v  create_relation_specific_data.ipynb    Stage 5  (downstream)
            |
            v
relation_specific/relation_specific_{train,test}/<Relation>.csv
```

## Stage 0 - Raw input

Only the BioC JSON files are read by the pipeline:

| File | Size |
|---|---|
| `Data/biored_data/Train.BioC.JSON` | 5.1M |
| `Data/biored_data/Test.BioC.JSON` | 1.4M |

The directory also holds the BioC XML and PubTator renderings of the same data,
and the full `Dev.*` split. None of them are used by any stage here; they are
kept so the copy is a complete BioRED distribution.

## Stage 1 - Generation

`negative_examples_generation.ipynb` (56 cells). Cells 1-25 are dataset
analysis and plots. The generation itself:

| Cell | Role |
|---|---|
| 3 | `load_dataset()` - reads `./Data/biored_data/{Train,Test}.BioC.JSON` |
| 27 | **Core generator.** `create_relation_key()`, `generate_negative_examples_per_passage()`, `generate_all_negative_examples(..., max_sentence_distance=3)` |
| 28 | Candidates to `train_negative_df` / `test_negative_df` |
| 33 | `filter_negatives_by_valid_pairs()` - drop entity-type pairs unseen in positives |
| 41 | `stratified_sampling()` - per pair type, ratios 1:1 / 2:1 / 3:1, `random_state=42` |
| 45 | `create_combined_dataset()` - positives (`label=1`) + negatives (`label=0`) |
| 48 | Creates the two output directories |
| 49 | `create_enhanced_biored_json()` - writes the Enhanced BioC JSONs |
| 52-53 | `build_doc_entity_text_mapping()`, `replace_text_with_list()` - writes the `*_list_*.csv` files |
| 55 | Manual sample review |

Cells 13, 22 and 51 are commented out; cell 51 in particular is an earlier CSV
export superseded by cells 52-53.

### Generation rules

1. Only entity pairs **within the same passage**.
2. Only pairs at a **sentence distance of 3 or less**. Entities further apart
   are unlikely to be related, so including them would add easy negatives.
3. Pairs already present as a positive relation are excluded. Matching
   normalises comma-separated identifiers, so `"3172,3651,6927"` vs `"3630"`
   is checked as the full ID and every individual part.
4. Remaining pairs must have an entity-type combination that occurs in at
   least one positive relation. This keeps negatives type-plausible rather
   than trivially rejectable.
5. Comma-separated identifiers are expanded into one row per individual ID pair.
6. Stratified sampling per entity-pair type at the requested negative:positive
   ratio, seeded at 42.

## Stage 2 - Generation outputs

`negative_examples/train_negative_examples/`, `.../test_negative_examples/`

| File | Train rows | Test rows |
|---|---|---|
| `negative_examples_list_1to1.csv` | 4,178 | 1,163 |
| `negative_examples_list_2to1.csv` | 8,356 | 2,326 |
| `negative_examples_list_3to1.csv` | 12,104 | 3,424 |
| `combined_dataset_list_1to1.csv` | 8,356 | 2,326 |
| `combined_dataset_list_2to1.csv` | 12,534 | 3,489 |
| `combined_dataset_list_3to1.csv` | 16,282 | 4,587 |
| `{Train,Test}.BioC.Enhanced_1to1.JSON` | 11M | 2.8M |
| `{Train,Test}.BioC.Enhanced_2to1.JSON` | 12M | 3.1M |
| `{Train,Test}.BioC.Enhanced_3to1.JSON` | 13M | 3.5M |

At 3:1 the negative counts fall short of the exact target (12,104 rather than
12,534 for train) because some entity-pair types run out of candidates.
`stratified_sampling()` takes whatever is available for those types instead of
oversampling.

Schemas:

- negatives only: `doc_id, entity1_id, entity2_id, entity1_type, entity2_type,
  entity1_text, entity2_text, same_passage, passage_idx, distance,
  sentence_distance, entity_pair_type`
- combined: `doc_id, entity1_id, entity2_id, entity1_text, entity2_text,
  entity1_type, entity2_type, relation_type, label, novel, same_passage,
  passage_idx, sentence_distance, char_distance, entity_pair_type`

In the `*_list_*.csv` files `entity1_text` / `entity2_text` hold the list of all
distinct surface forms that identifier takes in that document, not a single
mention.

In the Enhanced JSONs each synthetic negative is a normal BioC relation with
`type: "No_Relation"` and `novel: "Generated"`, appended after the original
relations with ids continuing the `R<n>` sequence.

## Stage 3 - Preprocessing

- `preprocess.py` - the worker, and the canonical preprocessor for any BioC
  JSON, raw or enhanced. `extract_relations()` reads a BioC JSON and resolves
  passages, offsets, and lengths per relation; `preprocess_single()` writes the
  CSV. `relation_type` is `No_Relation` and `is_novel` is `"Generated"` for
  synthetic negatives.

  ```bash
  python preprocess.py --input Data/biored_data/Train.BioC.JSON \
                       --output Data/train_preprocessed.csv
  ```

- `preprocess_negative_examples.py` - batch wrapper looping the 6 Enhanced
  JSONs. Runs with no arguments:

  ```bash
  python preprocess_negative_examples.py
  python preprocess_negative_examples.py --ratios 1to1 2to1
  python preprocess_negative_examples.py --base-dir /path/to/project --quiet
  ```

Both write their output directories as needed.

## Stage 4 - Preprocessed outputs

| File | Rows | Size |
|---|---|---|
| `preprocessed/train/train_preprocessed_1to1.csv` | 8,356 | 27M |
| `preprocessed/train/train_preprocessed_2to1.csv` | 12,534 | 41M |
| `preprocessed/train/train_preprocessed_3to1.csv` | 16,282 | 54M |
| `preprocessed/test/test_preprocessed_1to1.csv` | 2,326 | 7.8M |
| `preprocessed/test/test_preprocessed_2to1.csv` | 3,489 | 12M |
| `preprocessed/test/test_preprocessed_3to1.csv` | 4,587 | 16M |

Schema: `doc_id, passage_text, document_text, entity1_id, entity1_text,
entity1_type, entity1_ann_id, entity1_offset, entity1_length, entity2_id,
entity2_text, entity2_type, entity2_ann_id, entity2_offset, entity2_length,
relation_type, is_novel`. The files are large because every row carries the
full `passage_text` and `document_text`.

`entity{1,2}_offset` are document-absolute: they index into `document_text`, not
into `passage_text`. `passage_text` falls back to the full `document_text` when
the two entities are not in a shared passage or their location cannot be
resolved. See the module docstring in [preprocess.py](preprocess.py) for the
exact rules.

`Data/{train,test}_preprocessed.csv` are the positives-only baselines produced
by the same script from the unenhanced JSONs, kept here for comparison — 4,178
rows over 395 train documents and 1,163 rows over 100 test documents. The 1:1
enhanced files double those counts and cover 398 train documents (three
documents have no valid negative candidate).

## Stage 5 - Downstream (included for completeness)

`create_relation_specific_data.ipynb` (14 cells) reads the `1to1` preprocessed
CSVs and splits them by relation type, one CSV per relation per split, plus a
`*_summary.csv` with counts and percentages.

| Relation | Train rows | Test rows |
|---|---|---|
| `No_Relation` | 4,178 | 1,163 |
| `Association` | 2,192 | 635 |
| `Positive_Correlation` | 1,089 | 325 |
| `Negative_Correlation` | 763 | 171 |
| `Bind` | 61 | 9 |
| `Cotreatment` | 31 | 14 |
| `Comparison` | 28 | 6 |
| `Drug_Interaction` | 11 | 2 |
| `Conversion` | 3 | 1 |

The tail relations are very small — `Conversion` has 3 train and 1 test example
— which is what the plots in `relation_specific/relation_analysis_plots/`
(9 PNGs on relation distribution, entity-pair types, and train/test balance)
are there to show.

## Reproducing from scratch

```bash
# Stage 1: run all cells of negative_examples_generation.ipynb
#          -> rewrites negative_examples/

# Stage 3/4:
python preprocess_negative_examples.py
#          -> rewrites preprocessed/

# Optional Stage 5: run create_relation_specific_data.ipynb
#          -> rewrites relation_specific/
```

Sampling is seeded (`random_state=42`, plus `random.seed(42)` / `np.random.seed(42)`
in cell 1), so a rerun reproduces the same files.
