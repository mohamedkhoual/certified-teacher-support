#!/bin/sh
# Full pipeline (about 2-3 hours on a laptop). Run from the repository root.
set -e
python code/prepare_data.py raw/a12_small.csv.gz raw/skill_builder_data_corrected_collapsed.csv
python code/build_a12_v2.py 3                 # 2012-13 cohort, recovery@3 labels, out-of-fold scores (AUC 0.800)
python code/build_a09.py                      # 2009-10 cohort and scores (AUC 0.836)
python code/certified_v3.py data/a12_fail_v2_k3.pkl data/pol_v3_k3.pkl      # label-free evaluation of all rules
python code/certified_v3.py data/a09_fail.pkl data/pol_v3_a09.pkl
python code/eval_v3.py data/pol_v3_k3.pkl results/res_v3_class.csv class     # 20 class splits
python code/eval_v3.py data/pol_v3_k3.pkl results/res_v3_teacher.csv teacher # 20 teacher splits
python code/eval_v3.py data/pol_v3_a09.pkl results/res_v3_a09_class.csv class
python code/eval_v3.py data/pol_v3_a09.pkl results/res_v3_a09_teacher.csv teacher
python code/add_gurung.py data/a12_fail_v2_k3.pkl data/pol_v3_k3.pkl         # proactive-reactive baseline
python code/add_gurung.py data/a09_fail.pkl data/pol_v3_a09.pkl
python code/dump_v3.py data/pol_v3_k3.pkl results/dump_a12_class.csv class   # per-rule bounds for the ablation
python code/dump_v3.py data/pol_v3_a09.pkl results/dump_a09_class.csv class
python code/ablation.py
python code/make_figs.py
