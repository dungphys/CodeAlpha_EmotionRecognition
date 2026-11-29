# Emotion Recognition: How to run?

## Prerequisites
1. **Python3** (3.10 or newer preferred)
2. **Git** (optional, only needed to clone the repo)

If Python is not installed: 

- **Windows:** Download the installer from https://www.python.org/downloads/ and tick **"Add Python to PATH"** during installation.
- **macOS:** Install with Homebrew (`brew install python`)
- **Linux (Debian/Ubuntu):** 
`sudo apt update && sudo apt install python3 python3-venv python3-pip`
- **Linux (Fedora):** `sudo dnf install python3 python3-pip`

## 1. Clone project

```bash
git clone https://github.com/dungphys/CodeAlpha_EmotionRecognition.git
cd CodeAlpha_EmotionRecognition
```
Or download the ZIP and extract it.

## 2. Create a virtual env

A virtual environment keeps the project's dependencies isolated from the rest of your system

### Windows (PowerShell)
 
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
 
If PowerShell blocks the activation script, run this once and try again:
 
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Windows (Command Prompt)
 
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```
 
### macOS and Linux
 
```bash
python3 -m venv .venv
source .venv/bin/activate
```
 
When the environment is active, your prompt shows `(.venv)` at the start.

## 3. Install dependencies
 
With the environment active:
 
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
(Replace `python` by `python3` in macOS and Linux.)

## 4. Register the environment as a Jupyter kernel
 
This makes the environment selectable inside Jupyter and VS Code.
 
```bash
python -m pip install ipykernel
python -m ipykernel install --user --name project-env --display-name "Python (project-env)"
```
 
If `jupyter` or `notebook` is not listed in `requirements.txt`, install it too:
 
```bash
python -m pip install notebook
```
 
(Replace `python` by `python3` in macOS and Linux.)    
(Use `jupyterlab` instead if you prefer JupyterLab.)

## 5. Launch the notebooks
 
### Option A: Jupyter Notebook
 
```bash
jupyter notebook
```
 
### Option B: JupyterLab
 
```bash
jupyter lab
```
 
A browser tab opens. Open the `.ipynb` file you want and select the **Python (project-env)** kernel via **Kernel > Change kernel** if it is not already chosen.
 
### Option C: VS Code
 
1. Install the **Python** and **Jupyter** extensions.
2. Open the project folder in VS Code.
3. Open a `.ipynb` file.
4. Click **Select Kernel** (top right) and choose the `.venv` environment.

### Order
1. The notebooks can be found in **`/notebooks`**
2. Run `extract_features.ipynb` first. This produces the processed datasets for training from the Emo-DB dataset.
3. Others notebooks can be run after that in any order. It is recommended to run `svc.ipynb` first to have a baseline, then the CNN in `cnn.ipynb`.   


Feature extraction can also be run without Jupyter:

```bash
python src/features_extract.py
```

It writes `data/extraction/meta_mean_std_mfcc.csv` and frame-level matrices to `data/extraction/mfcc_mat/`.

The SVC baseline can also be run without Jupyter:

```bash
python src/svc.py
```

The script performs leave-one-speaker-out cross-validation with and without PCA and writes CSV results and heatmaps to `data/extraction/`.

The 1D and 2D CNN models can also be run without Jupyter:

```bash
python src/cnn.py --model both
```

Use `--model 1d` or `--model 2d` to run only one architecture. The script writes seed metrics, summaries, confusion matrices, and learning curves to `data/extraction/`.

When running above scripts, one can specify different parameters (see the scripts for more details).

The results reported in the README are produced using:

```bash
python src/features_extract.py
python src/svc.py
python3 src/cnn.py --model 1d --lr 6e-4 --weight-decay 8e-3 --epochs 40 --no-cuda
python3 src/cnn.py --model 2d --lr 1e-4 --weight-decay 5e-3 --epochs 50 --no-cuda
```

## 6. Deactivate and clean up
 
When done, deactivate the virtual env using:
 
```bash
deactivate
```
 
To remove the environment entirely, delete the `.venv` folder.