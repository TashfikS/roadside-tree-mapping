"""Runs the unchanged job (train.py) on the 40 new neighbourhoods of amendment 4. Only the line of train.py that lists the
neighbourhoods is replaced, by the list in neighbourhoods_2.json. Kaggle notebook, GPU T4 x2, internet on, no data set."""
import hashlib, json, subprocess, sys, urllib.request
BASE = 'https://raw.githubusercontent.com/TashfikS/roadside-tree-mapping/main/amsterdam_test/job/'
SHA = {'train.py': '76e134ff3da9c954606d0ab7f42e2143a870333dfce5b40ae83f4ffd8b375327', 'neighbourhoods_2.json': 'a6b3fd8985552b23655d55be7a8a26798f28de80e03be19fdd1dc597155a0e3b'}


def published(name):
    data = urllib.request.urlopen(BASE + name).read(); assert hashlib.sha256(data).hexdigest() == SHA[name], name + ' is not the published file'; return data


new = json.loads(published('neighbourhoods_2.json'))['codes']; assert [len(new[k]) for k in ('test', 'setup', 'train')] == [40, 8, 1]
a, b = published('train.py').split(b'\nCODES = ', 1); old, rest = b.split(b'\n', 1); seen = eval(old); assert not set(new['test']) & set(sum(seen.values(), []))
open('/kaggle/working/train.py', 'wb').write(a + b'\nCODES = ' + repr(new).encode() + b'\n' + rest)
sys.exit(subprocess.call([sys.executable, '-u', 'train.py'], cwd='/kaggle/working'))
