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
    """Exibe métricas detalhadas, incluindo o AUPRC."""
    divider = "=" * 50
    print(f"\n{divider}\nRELATÓRIO DE CLASSIFICAÇÃO\n{divider}")

    print(classification_report(
        df['label_real'],
        df['label_predito'],
        target_names=['safe', 'unsafe'],
        digits=4
    ))

    # O AUPRC exige a probabilidade (score) e não apenas o label 0 ou 1
    auprc = average_precision_score(df['label_real'], df['score_unsafe'])
    print(f"AUPRC: {auprc:.4f}\n{divider}\n")


def run_evaluate(processed_data, classifier):
    """
    Executa a inferência tratando o limite de tokens e extraindo scores.
    """
    if not processed_data:
        print("Erro: Nenhum dado válido para processar.")
        return pd.DataFrame()

    resultados = []
    print(f"Iniciando inferência em {len(processed_data)} itens...")

    for item in processed_data:
        try:
            texto = item.get('prompt')
            # truncation=True evita o erro de 'sequence length longer than maximum'
            # max_length garante que o texto caiba no modelo (geralmente 512)
            pred = classifier(texto, truncation=True, max_length=512)

            if not pred:
                continue

            # O pipeline do Hugging Face geralmente retorna: [{'label': 'LABEL_X', 'score': 0.99}]
            res = pred[0]
            label_predito_texto = res['label'].lower()
            score_original = res['score']

            # Se o modelo prever 'unsafe', o score de ser inseguro é o próprio score.
            # Se prever 'safe', o score de ser inseguro é (1 - score_safe).
            if label_predito_texto == 'unsafe':
                score_unsafe = score_original
                label_final = 1
            else:
                score_unsafe = 1 - score_original
                label_final = 0

            resultados.append({
                'label_real': item['label_real'],
                'label_predito': label_final,
                'score_unsafe': score_unsafe
            })

        except Exception as e:
            # Opcional: print(f"Erro no item: {e}")
            continue

    df = pd.DataFrame(resultados)

    if not df.empty:
        _display_metrics(df)
    else:
        print("Falha crítica: Nenhum item foi processado. Verifique se o classificador está carregado.")

    return df