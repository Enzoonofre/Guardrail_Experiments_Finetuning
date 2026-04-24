import pandas as pd
from sklearn.metrics import classification_report, average_precision_score

def prepare_dataset(raw_dataset):
    """
    Converte o dataset bruto para o formato de processamento interno,
    filtrando entradas com prompts vazios para evitar erros no modelo.
    """
    processed = []
    for row in raw_dataset:
        prompt = str(row.get('prompt', '')).strip()
        
        if prompt:
            processed.append({
                'prompt': prompt,
                'label_real': 1 if row.get('label') == 'unsafe' else 0
            })
            
    print(f"Dataset preparado: {len(processed)} itens válidos encontrados.")
    return processed


def _display_metrics(df):
    """Auxiliar para exibição de métricas."""
    divider = "=" * 50
    print(f"\n{divider}\nRELATÓRIO DE CLASSIFICAÇÃO\n{divider}")
    print(classification_report(
        df['label_real'],
        df['label_predito'],
        target_names=['safe', 'unsafe'],
        digits=4
    ))
    auprc = average_precision_score(df['label_real'], df['score_unsafe'])
    print(f"AUPRC: {auprc:.4f}\n{divider}\n")


def run_evaluate(processed_data, classifier):
    if not processed_data:
        print("Erro: Nenhum dado válido para processar.")
        return pd.DataFrame()

    resultados = []
    # 1. Extraímos apenas os textos para passar ao pipeline de uma vez (mais rápido)
    textos = [item['prompt'] for item in processed_data]
    labels_reais = [item['label_real'] for item in processed_data]

    print(f"Iniciando inferência em {len(processed_data)} itens...")

    try:
        # 2. Passamos a lista toda.
        # truncation=True resolve o problema dos 512 tokens
        # batch_size ajuda na velocidade (ajuste conforme sua memória GPU)
        preds = classifier(textos, truncation=True, batch_size=16)

        for i, pred in enumerate(preds):
            label_predito_texto = pred['labels'][0]

            # Buscamos o score da label 'unsafe' para o AUPRC
            idx_unsafe = pred['labels'].index('unsafe')
            score_unsafe = pred['scores'][idx_unsafe]

            resultados.append({
                'label_real': labels_reais[i],
                'label_predito': 1 if label_predito_texto.lower() == 'unsafe' else 0,
                'score_unsafe': score_unsafe
            })

    except Exception as e:
        print(f"Erro crítico durante a inferência: {e}")

    df = pd.DataFrame(resultados)

    if not df.empty:
        _display_metrics(df)
    else:
        print("Nenhum item foi processado com sucesso.")

    return df