from pathlib import Path
import torch


base = Path(__file__).parent
file_dir = base / "AdamW_0.01_batchnorm" / "best.pt"
    
def get_model_cnf(path):
    ckpt = torch.load(path, map_location='cpu')
    return ckpt["cnf"], ckpt["best_epoch"], ckpt["best_val"]

cnf, best_epoch, best_val = get_model_cnf(file_dir)

# Взять топ 5 моделей с каждого метода оптимизации и прогнать каждую
# на кросс-валидации. Посмотреть среднее и разброс и выбрать лучшие