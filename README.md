## Installation
**Create uv venv**
```
uv venv
source .venv/bin/activate
```
**Install dependencies**
```
uv pip install -r requirements.txt
```
**Install knn and pointnet2**
```
cd knn
uv pip install . --no-build-isolation
cd ../pointnet2
uv pip install . --no-build-isolation
```

## Training
**Train Non-CVAE model**
```
source .venv/bin/activate
python -m affordance_prediction.training.affordance_net configs/affordance_net_laso.yaml
```
**Train ContactCVAE model**
```
source .venv/bin/activate
python -m affordance_prediction.training.contact_cvae configs/contact_cvae.yaml
```
**Watch metrics changes**
```
source .venv/bin/activate
tensorboard --logdir runs
```