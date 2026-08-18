

# AAAI-20-Co-GCN
A simple implement of [Co-GCN for Multi-View Semi-Supervised Learning](https://aaai.org/ojs/index.php/AAAI/article/view/5901).


## Dataset
label = 1 if node 0 is connected directly or indirectly to node 2, label = 0 otherwise.
Each sample is loaded from `name.var`, `name.label`, `name_0.rel`, and `name_1.rel` files.
