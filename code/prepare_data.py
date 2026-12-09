"""Convert the raw ASSISTments files into the pickles used by the pipeline.
2012-2013: run reduce_a12.py first (it reads the official zip and keeps the needed columns -> a12_small.csv.gz).
2009-2010: skill_builder_data_corrected_collapsed.csv from the ASSISTments 2009-2010 skill-builder page."""
import pandas as pd, os, sys
os.makedirs('data',exist_ok=True)
a12=sys.argv[1] if len(sys.argv)>1 else 'raw/a12_small.csv.gz'
a09=sys.argv[2] if len(sys.argv)>2 else 'raw/skill_builder_data_corrected_collapsed.csv'
pd.read_csv(a12,low_memory=False).to_pickle('data/a12_raw.pkl')
pd.read_csv(a09,encoding='latin1',low_memory=False).to_pickle('data/a09full.pkl')
print('ok')
