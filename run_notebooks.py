import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / 'tutorial' / 'data_cardiovascular_risk.csv'
if not DATA.exists():
    urllib.request.urlretrieve('https://raw.githubusercontent.com/Navjotkhatri/CARDIOVASCULAR-RISK-PREDICTION/main/data_cardiovascular_risk.csv', DATA)
TMP = Path(r'D:\AI\tmp_cardiovascular_notebook_runs')
TMP.mkdir(parents=True, exist_ok=True)

for source in sorted(ROOT.glob('*.ipynb')) + [ROOT / 'tutorial' / 'tabfm_cardiovascular_risk_prediction.ipynb']:
    notebook = json.loads(source.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        if 'drive.mount' in text or '!pip install' in text or 'google.colab' in text:
            cell['source'] = [line if not ('drive.mount' in line or '!pip install' in line or 'google.colab' in line) else f'# {line}' for line in cell['source']]
        text = ''.join(cell['source']).replace('/content/drive/MyDrive/Colab Notebooks/Alma Better/Capstone Project 3/data_cardiovascular_risk.csv', str(DATA).replace('\\', '/')).replace('/content/drive/MyDrive/Colab Notebooks/AlmaBetter/Capstone Projects/CP3_Cardiovascular Risk Prediction/data_cardiovascular_risk.csv', str(DATA).replace('\\', '/'))
        if text != ''.join(cell['source']):
            cell['source'] = text.splitlines(keepends=True)
        if source.name == 'tabfm_cardiovascular_risk_prediction.ipynb' and 'X = df.drop(columns' in text:
            text = text.replace('preprocessor = ColumnTransformer([', "X_train = X_train.astype(object).where(X_train.notna(), np.nan)\nX_test = X_test.astype(object).where(X_test.notna(), np.nan)\npreprocessor = ColumnTransformer([")
            cell['source'] = text.splitlines(keepends=True)
    target = TMP / source.name
    target.write_text(json.dumps(notebook), encoding='utf-8')
    workdir = target.parent
    result = subprocess.run([str(ROOT / '.venv' / 'Scripts' / 'jupyter.exe'), 'nbconvert', '--to', 'notebook', '--execute', '--allow-errors', '--inplace', target.name, '--ExecutePreprocessor.timeout=1800'], cwd=workdir, capture_output=True, text=True)
    print(source.name, 'exit=', result.returncode)
    print(result.stdout[-1000:])
    print(result.stderr[-1000:])
