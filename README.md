# Plant Leaf Disease Detection (YOLO, many crops)

YOLO classifiers on the PlantVillage dataset (many plants and diseases) with a Gradio demo.

- **Dataset:** Project-AgML/plant_village_classification (Hugging Face)
- **Models in notebook:** YOLOv8n-cls, YOLO11n-cls, YOLO12n-cls, YOLO26n-cls
- **Files:** `notebook.ipynb` (training/experiments), `app.py` (Gradio app), `export_model_cell.py` (paste into the notebook to export weights)

## Run the app
1. Train in the notebook (or run all cells), then export the weights: copy the best model's `best.pt` to `models/best.pt`.
2. Install and launch:
```bash
pip install -r requirements.txt
python app.py
```
3. Open the local URL shown (usually http://127.0.0.1:7860).

## Deploy (free) on Hugging Face Spaces
Create a new Space (SDK: Gradio), upload this folder's `app.py`, `requirements.txt` and the weights file in `models/`.

## Results
_Add your best model and test accuracy / F1 here after running the notebook._
