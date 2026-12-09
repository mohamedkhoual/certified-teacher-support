# Reduce the official ASSISTments 2012-2013 zip (576 MB) to the columns used here. Edit the two paths below.
# Standard library only, so it runs on any Python 3 installation.
import zipfile, csv, gzip, io
p = r'C:\Users\hp\Downloads\2012-2013-data-with-predictions-4-final.zip'
z = zipfile.ZipFile(p)
n = [f for f in z.namelist() if f.endswith('.csv')][0]
r = csv.reader(io.TextIOWrapper(z.open(n), encoding='utf-8', errors='replace'))
h = next(r)
keep = 'user_id student_class_id teacher_id school_id assignment_id problem_id skill_id start_time end_time correct original hint_count bottom_hint attempt_count problem_type first_action'.split()
ix = [h.index(c) for c in keep if c in h]
k = 0
with gzip.open(r'C:\Users\hp\Downloads\a12_small.csv.gz', 'wt', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow([h[i] for i in ix])
    for row in r:
        w.writerow([row[i] if i < len(row) else '' for i in ix])
        k += 1
        if k % 500000 == 0:
            print(k, 'lignes...')
open(r'C:\Users\hp\Downloads\a12_done.txt', 'w').write('FINI %d\nheader: %s\n' % (k, ','.join(h)))
print('FINI', k)
input('Appuyez sur Entree pour fermer')
