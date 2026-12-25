"""Writes the self-contained Kaggle script from the template, the shared code and the list of neighbourhoods."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def build(out, codes, user='tashfiksalehin'):
    os.makedirs(out, exist_ok=True); src = {n: open(os.path.join(H, '..', 'src', n)).read() for n in ('ams_lib.py', 'ams_state.py', 'ams_score.py')}
    t = open(os.path.join(H, 'amsterdam_transfer.py')).read(); assert t.count('__SRC__') == 1 and t.count('__CODES__') == 1
    open(os.path.join(out, 'train.py'), 'w').write(t.replace('__SRC__', repr(src)).replace('__CODES__', repr(codes)))
    json.dump(dict(id=f'{user}/rt-amsterdam-transfer', title='rt-amsterdam-transfer', code_file='train.py', language='python', kernel_type='script', is_private=True, enable_gpu=True, machine_shape='NvidiaTeslaT4', enable_internet=True,
                   dataset_sources=[], competition_sources=[], kernel_sources=[]), open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
if __name__ == '__main__': build(sys.argv[1], json.load(open(os.path.join(H, 'neighbourhoods.json')))['codes'])
