"""Audit the Russian mirror against the project catalog and CODATA 2022."""
import csv
from fractions import Fraction as Q
from pathlib import Path

here = Path(__file__).resolve().parent
with (here.parent/'relations.tsv').open(encoding='utf8') as f:
    data = list(csv.DictReader(f, delimiter='\t'))
page = (here/'MIRROR.md').read_text(encoding='utf8')
table = page.split('## 26 соответствий')[1].split('## Контроль')[0]
rows = [line.split('|') for line in table.splitlines() if line.startswith('| ')][1:]
if len(rows)!=26 or len(data)!=26:
    raise ValueError('catalog coverage')
for i,(row,item) in enumerate(zip(rows,data),1):
    if int(row[1])!=i or row[3].strip()!=item['formula'] or len(row)!=6:
        raise ValueError(i)
# https://physics.nist.gov/cuu/pdf/wall_2022.pdf
for i,ref,unc in [(1,'137.035999177','0.000000021'),(3,'1.00137841946','0.00000000040')]:
    delta = Q(data[i-1]['exact'])-Q(ref)
    scaled = delta/Q(unc)
    print(i, 'delta',delta,'delta/u',scaled, format(float(scaled),'.2f'))
    if format(float(scaled),'.2f').replace('.',',') not in page:
        raise ValueError('stale comparison')
