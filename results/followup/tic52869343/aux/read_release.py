"""Read the selected external CSVs and validate the tagged GitHub release snapshot as data."""
import io,zipfile,json,hashlib
from pathlib import Path
import pandas as pd
base=Path(__file__).parent/'raw'
z=zipfile.ZipFile(base/'skydex-v1.0.0.zip')
p=z.namelist()[0]
def read(name):return z.read(p+name)
def tab(name):return pd.read_csv(io.BytesIO(read(name)))
def verify():
    q=json.loads((base/'skydex-tree.json').read_text())
    assert q['sha']=='1402d560b49720a8b76537ce8fbe921a2aceee47' and not q['truncated']
    items={t['path']:t for t in q['tree'] if t['type']=='blob'}
    for key,meta in items.items():
        data=read(key)
        assert len(data)==meta['size']
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==meta['sha']
    return len(items)
