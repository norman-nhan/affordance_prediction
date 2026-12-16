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

