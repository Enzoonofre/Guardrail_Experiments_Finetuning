import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback
)
from datasets import Dataset

# Desabilitar WandB para evitar interrupções no console
os.environ["WANDB_DISABLED"] = "true"

class FineTuningManager:
    def __init__(self, model_path):
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.id2label = {0: "SAFE", 1: "UNSAFE"}
        self.label2id = {"SAFE": 0, "UNSAFE": 1}

    def _get_auto_params(self):
        """Lógica para escolher hiperparâmetros com base no tamanho do dataset."""
        return {
                "learning_rate": 2e-5,
                "epochs": 10,
                "batch_size": 8,
                "weight_decay": 0.05,
                "warmup_steps": 50
            }

    def prepare_simple_split(self, data, test_size=0.2, seed=42):
        """
        Realiza o split simples de 80/20 preservando a proporção das classes (stratify).
        """
        labels = [item['label_real'] for item in data]
        
        train_data, val_data = train_test_split(
            data, 
            test_size=test_size, 
            random_state=seed, 
            stratify=labels
        )
        
        print(f"Dados divididos: {len(train_data)} para treino, {len(val_data)} para validação.")
        return {'train': train_data, 'val': val_data}

    def _preprocess_function(self, examples):
        """Tokenização e mapeamento de labels para o formato esperado pelo Trainer."""
        result = self.tokenizer(examples["prompt"], truncation=True, padding=True)
        if "label_real" in examples:
            result["labels"] = examples["label_real"]
        return result

    def _compute_metrics(self, eval_pred):
        """Calcula métricas de avaliação."""
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        # Aplicar Softmax para obter probabilidades para o AUC
        probs = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
        
        acc = accuracy_score(labels, predictions)
        auc = roc_auc_score(labels, probs[:, 1])
        return {"accuracy": acc, "auc": auc}

    def run_training(self, split_data, batch_size=None):
        """
        Executa o treinamento único no split fornecido com batch size customizável.
        """

        num_train_samples = len(split_data['train'])
        params = self._get_auto_params()

        # Se um batch_size for passado manualmente, ele sobrescreve o automático
        final_batch_size = batch_size if batch_size is not None else params['batch_size']

        print(f"\n--- Configuração de Treinamento ---")
        print(f"Amostras de Treino: {num_train_samples}")
        print(f"LR: {params['learning_rate']} | Epochs: {params['epochs']}")
        print(f"Batch Size: {final_batch_size} {'(Manual)' if batch_size else '(Automático)'}")

        train_ds = Dataset.from_list(split_data['train']).map(self._preprocess_function, batched=True)
        val_ds = Dataset.from_list(split_data['val']).map(self._preprocess_function, batched=True)

        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            num_labels=2,
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True
        )

        training_args = TrainingArguments(
            output_dir="./results_training",
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=params['learning_rate'],
            per_device_train_batch_size=final_batch_size,  # Usando o valor definido acima
            per_device_eval_batch_size=final_batch_size,
            num_train_epochs=params['epochs'],
            weight_decay=params['weight_decay'],
            warmup_steps=params['warmup_steps'],
            logging_steps=10,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",
            fp16=True  # ATENÇÃO: Adicionado para economizar memória da GPU e evitar OOM
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=self.tokenizer,
            compute_metrics=self._compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        trainer.train()
        return trainer, trainer.evaluate()

# --- Exemplo de Uso ---
# manager = FineTuningManager()
# split = manager.prepare_simple_split(seu_dataset_aqui, test_size=0.2)
# trainer, metrics = manager.run_training(split, epochs=15)