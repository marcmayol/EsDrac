# -*- coding: utf-8 -*-
"""Publica EsDrac-v1-7B (modelo) y EsDrac-mallorqui (dataset) en HF, publicos."""
from huggingface_hub import HfApi, create_repo
api = HfApi()

print("[1/2] Creando/subiendo MODELO natzx94/EsDrac-v1-7B ...", flush=True)
create_repo("natzx94/EsDrac-v1-7B", repo_type="model", private=False, exist_ok=True)
api.upload_folder(
    folder_path=r"D:\esdrac\esdrac-7b-v5-2",
    repo_id="natzx94/EsDrac-v1-7B",
    repo_type="model",
    commit_message="EsDrac v1 7B — primer model que xerra mallorqui",
)
print("    MODELO subido: https://huggingface.co/natzx94/EsDrac-v1-7B", flush=True)

print("[2/2] Creando/subiendo DATASET natzx94/EsDrac-mallorqui ...", flush=True)
create_repo("natzx94/EsDrac-mallorqui", repo_type="dataset", private=False, exist_ok=True)
api.upload_folder(
    folder_path=r"D:\esdrac\ds_mallorqui",
    repo_id="natzx94/EsDrac-mallorqui",
    repo_type="dataset",
    commit_message="Dataset instruccions en mallorqui",
)
print("    DATASET subido: https://huggingface.co/datasets/natzx94/EsDrac-mallorqui", flush=True)
print("PUBLICADO_OK", flush=True)
