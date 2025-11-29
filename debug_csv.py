import csv, tempfile, os
path = r'C:\Users\Angel\Desktop\deeplearngi2\bank-marketing-ml-mvc\data\bank-full.csv'
with open(path,'r',encoding='utf-8',newline='') as fh:
    reader = csv.reader(fh, delimiter=';', quotechar='"')
    rows = [r for r in reader]
print('rows', len(rows), 'cols in first row', len(rows[0]))
max_cols = max(len(r) for r in rows)
normalized=[]
for r in rows:
    if len(r)<max_cols:
        r = r + ['']*(max_cols-len(r))
    elif len(r)>max_cols:
        r = r[:max_cols]
    normalized.append(r)
header = [str(h).strip().strip('"').strip("'") for h in normalized[0]]
data_rows = [[str(c).strip().strip('"').strip("'") for c in row] for row in normalized[1:]]
print('header:', header)
print('first row sample:', data_rows[0][:10])
# write tmp
tmp = tempfile.NamedTemporaryFile(mode='w', delete=False, newline='', encoding='utf-8', suffix='.csv')
import csv as _csv
writer = _csv.writer(tmp, delimiter=',', quotechar='"', quoting=_csv.QUOTE_MINIMAL)
writer.writerow(header)
for r in data_rows:
    writer.writerow(r)
tmp.close()
print('wrote tmp', tmp.name)
# show first 300 bytes
b = open(tmp.name,'rb').read(300)
print(repr(b))
import pandas as pd
print('pandas version', pd.__version__)
try:
    df = pd.read_csv(tmp.name)
    print('read ok, shape', df.shape)
except Exception as e:
    import traceback
    traceback.print_exc()
    print('failed reading tmp with pandas')
# cleanup
os.unlink(tmp.name)
