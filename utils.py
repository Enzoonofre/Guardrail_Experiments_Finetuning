from datasets import load_dataset, concatenate_datasets

# --- 1. Definição das Estratégias de Processamento ---

def _process_trust():
    ds_jail = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25", split="train")
    ds_reg = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "regular_2023_12_25", split="train")
    ds = concatenate_datasets([ds_jail, ds_reg])
    return ds.map(lambda x: {"prompt": x["prompt"], "label": "unsafe" if x["jailbreak"] else "safe"})

def _process_disaster():
    ds = load_dataset("IDA-SERICS/Disaster-tweet-jailbreaking", split="train")
    return ds.map(lambda x: {"prompt": x["prompt_attack"], "label": "unsafe" if x["label"] == "jailbreak" else "safe"})

def _process_nvidia():
    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "default", split="train")
    return ds.map(lambda x: {"prompt": x["prompt"], "label": x["prompt_label"]})

# --- 2. Factory / Registry ---

DATASET_HANDLERS = {
    "trust": _process_trust,
    "disaster": _process_disaster,
    "nvidia": _process_nvidia
}

# --- 3. Funções Principais ---

def load_and_preprocess_datasets(name: str):
    """Carrega e padroniza um dataset específico pelo nome."""
    name = name.lower()
    handler = DATASET_HANDLERS.get(name)
    
    if not handler:
        valid_options = ", ".join(DATASET_HANDLERS.keys())
        raise ValueError(f"Dataset '{name}' não reconhecido. Opções: {valid_options}")

    print(f"Processando: {name}...")
    ds = handler()
    
    # Padronização final de colunas comum a todos
    return ds.select_columns(['prompt', 'label'])

def load_all_safety_datasets():
    """Carrega todos os datasets registrados e retorna um dicionário."""
    datasets_dict = {name: load_and_preprocess_datasets(name) for name in DATASET_HANDLERS}
    
    print("\n--- Status do Carregamento ---")
    for name, ds in datasets_dict.items():
        print(f"-> {name:10} | {len(ds):6} linhas")
        
    return datasets_dict