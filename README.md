# Certified allocation of teacher support under limited capacity

Code and result files for the paper

> M. Khoual, Z. Elkaimbillah and A. Ettalbi, "Certified Allocation of Teacher Support Under Limited Capacity: Combining On-Demand and Proactive Help in Adaptive Learning", submitted to the *International Journal of Advanced Computer Science and Applications* (IJACSA), 2026.

A teacher can support at most a fixed number of failure episodes per class session. The rule in this repository decides live, episode by episode, which failures go to the teacher. It never exceeds the session budget, and it comes with a finite-sample, distribution-free certificate on group-level under-assistance: the share of a learner's unrecovered failures that receive no support, for each prior-accuracy group. The class is the exchangeable unit. A betting confidence bound (Waudby-Smith and Ramdas, 2024) that holds over the whole rule family allows the same calibration classes to select and certify the rule.

## Data

The datasets are public and are not redistributed here.

| Dataset | Source | File |
|---|---|---|
| ASSISTments 2012-2013 (with dates, classes, hints) | https://sites.google.com/site/assistmentsdata/ (page "2012-13 School Data with Affect") | `2012-2013-data-with-predictions-4-final.zip` |
| ASSISTments 2009-2010 skill builder (corrected, collapsed) | https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010 | `skill_builder_data_corrected_collapsed.csv` |

Put the files in `raw/`. Run `code/reduce_a12.py` (standard library only) to reduce the 2012-2013 zip to `raw/a12_small.csv.gz`.

## Running

```
pip install -r requirements.txt
sh run_all.sh
```

`run_all.sh` lists every step in order. Main scripts:

| Script | Role |
|---|---|
| `prepare_data.py` | raw files to pickles |
| `build_a12_v2.py`, `build_a09.py` | cohorts, recovery@k labels, decision-time features, out-of-fold scores (gradient-boosted trees and logistic regression) |
| `certified_v3.py` | label-free evaluation of every online rule (97 per budget) for relative and fixed budgets |
| `bounds.py` | betting upper bound; Hoeffding / empirical Bernstein bound |
| `eval_v3.py` | 20 class or teacher splits: min-max selection, certificate, sample splitting, baselines |
| `add_gurung.py` | proactive-reactive baseline (proactive for the low group, reactive for the others) |
| `dump_v3.py`, `ablation.py` | per-rule bounds and the ablation of rule components |
| `make_figs.py` | figures of the paper |

## Result files (`results/`)

| File | Content |
|---|---|
| `res_v3_class.csv`, `res_v3_teacher.csv` | ASSISTments 2012-2013, class and teacher splits |
| `res_v3_a09_class.csv`, `res_v3_a09_teacher.csv` | ASSISTments 2009-2010, class and teacher splits |
| `res_v3_a09_lr.csv` | 2009-2010 with the logistic score |
| `res_v3_a09_k2.csv`, `res_v3_a09_k5.csv` | 2009-2010 with recovery within 2 and 5 opportunities |
| `dump_*_class.csv`, `res_ablation.csv` | per-rule bounds and test values; ablation and proactive-reactive baseline |

Each row of the `res_v3_*` files gives, for one split, budget and rule: test under-assistance overall and per group, the worst group, the certified level, whether the certificate held, and precision.

## Software

Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, matplotlib. Seeds are fixed in the scripts (class splits 900-919).

## Licence

MIT. If you use this code, please cite the paper (see `CITATION.cff`).
