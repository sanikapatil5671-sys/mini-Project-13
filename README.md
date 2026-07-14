# Human Detection using HOG - Fixed V2

This version fixes your browser error:

`HOGDescriptor.detectMultiScale() got an unexpected keyword argument finalThreshold`

The code now uses OpenCV-compatible `detectMultiScale()` parameters only. Matplotlib is optional, so broken Matplotlib cannot crash the app.

## VS Code Run

```powershell
cd human_hog_project_fixed_v2
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## GUI Run

```powershell
python app.py --gui
```

## Important

Use this new folder only. Do not run old `human_hog_project_fixed` folder because that old code contains `finalThreshold`.
