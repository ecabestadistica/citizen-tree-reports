"""Project paths. By default the data are in data/, the intermediate files in work/ and the results in results/,
all inside the repository. They can be changed with the environment variables TREES_DATA, TREES_WORK and TREES_RESULTS.
TREES_WORK_NY sets the New York intermediate folder when it is not TREES_WORK/ny."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('TREES_DATA', os.path.join(ROOT, 'data'))
WORK = os.environ.get('TREES_WORK', os.path.join(ROOT, 'work'))
RESULTS = os.environ.get('TREES_RESULTS', os.path.join(ROOT, 'results')) + '/'
DATA_MAD = os.path.join(DATA, 'madrid') + '/'
DATA_NY = os.path.join(DATA, 'new_york') + '/'
DATA_UTD = os.path.join(DATA, 'utd') + '/'
WORK_MAD = os.path.join(WORK, 'mad') + '/'
WORK_NY = os.environ.get('TREES_WORK_NY', os.path.join(WORK, 'ny')) + '/'
for _d in (WORK_MAD, WORK_NY, RESULTS):
    os.makedirs(_d, exist_ok=True)
