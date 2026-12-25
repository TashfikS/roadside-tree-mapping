"""Writes the self-contained Kaggle scripts from the templates and the shared code.
python job/build_job.py job            -> job/train.py: map A, the released detector unchanged
python job/build_job.py job_retrain b  -> job_retrain/retrain.py: map B, the detector retrained on Amsterdam (needs the output of the first job)"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def sources(): return {n: open(os.path.join(H, '..', 'src', n)).read() for n in ('ams_lib.py', 'ams_state.py', 'ams_score.py')}
def build(out, codes, user='tashfiksalehin'):
    os.makedirs(out, exist_ok=True); src = sources()
    t = open(os.path.join(H, 'amsterdam_transfer.py')).read(); assert t.count('__SRC__') == 1 and t.count('__CODES__') == 1
    open(os.path.join(out, 'train.py'), 'w').write(t.replace('__SRC__', repr(src)).replace('__CODES__', repr(codes)))
    json.dump(dict(id=f'{user}/rt-amsterdam-transfer', title='rt-amsterdam-transfer', code_file='train.py', language='python', kernel_type='script', is_private=True, enable_gpu=True, machine_shape='NvidiaTeslaT4', enable_internet=True,
                   dataset_sources=[], competition_sources=[], kernel_sources=[]), open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
def build_b(out, user='tashfiksalehin'):
    os.makedirs(out, exist_ok=True); t = open(os.path.join(H, 'amsterdam_retrain.py')).read(); assert t.count('__SRC__') == 1
    open(os.path.join(out, 'retrain.py'), 'w').write(t.replace('__SRC__', repr(sources())))
    json.dump(dict(id=f'{user}/rt-amsterdam-retrain', title='rt-amsterdam-retrain', code_file='retrain.py', language='python', kernel_type='script', is_private=True, enable_gpu=True, machine_shape='NvidiaTeslaT4', enable_internet=True,
                   dataset_sources=[], competition_sources=[], kernel_sources=[f'{user}/rt-amsterdam-transfer']), open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
if __name__ == '__main__' and sys.argv[2:] == ['b']: build_b(sys.argv[1])
elif __name__ == '__main__': build(sys.argv[1], json.load(open(os.path.join(H, 'neighbourhoods.json')))['codes'])
