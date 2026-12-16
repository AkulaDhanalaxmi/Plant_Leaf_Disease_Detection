# Paste at the END of the notebook (Colab) to copy the best model for the app.
# Use the best model name from your results table, e.g. "YOLO11n-cls".
import shutil, glob
best = sorted(glob.glob("/content/**/weights/best.pt", recursive=True))
print("Found:", *best, sep="\n  ")
# pick the right run folder from the list above:
shutil.copy2(best[0], "/content/best.pt")
from google.colab import files; files.download("/content/best.pt")   # put it in models/best.pt
