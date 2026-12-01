# gnn – graph dataset (and later training) for the fractured-cube GNN

Runs in its own conda env `gnn`, separate from the endorse/Flow123d venv:
```bash
conda create -y -n gnn python=3.12
/home/sarka/miniconda3/envs/gnn/bin/python -m pip install torch==2.7.1 torch_geometric==2.6.1 h5py numpy scipy pyyaml
```

## Dataset
`dataset.py` builds one PyG graph per view `<data>/samples/<key>/views/<view>/view.h5`
(produced by `apps/datagen`). Graph structure and features are computed here, not stored,
so they can change without recomputing data. See the module docstring for the fields.

```bash
PY=/home/sarka/miniconda3/envs/gnn/bin/python
$PY dataset.py pilot                 # build all graphs of a campaign, print statistics
```
```python
from dataset import view_paths, split, ViewDataset
train, val, test = split(view_paths("/home/sarka/doktorat/data", "pilot"))
ds = ViewDataset(train)              # list of torch_geometric.data.Data
```
