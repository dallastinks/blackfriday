import pandas as pd
import joblib
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("A iniciar o treinamento do Sistema de Vendas...\n")

# 1. Carregar os dados
try:
    df = pd.read_csv("data/retail_black_friday_sales_100k.csv")
except FileNotFoundError:
    print("ERRO: O ficheiro 'retail_black_friday_sales_100k.csv' não foi encontrado.")
    exit()

# 2. Limpar colunas de identificação (Circunstância)
colunas_remover = ['transaction_id', 'customer_id', 'product_id', 'purchase_date']
df_clean = df.drop(columns=colunas_remover)

targets = ['product_category', 'payment_method', 'age_group']

def treinar_e_avaliar(target_col):
    print(f"\n==================================================")
    print(f"--- Treinando e Avaliando Modelo: {target_col.upper()} ---")
    print(f"==================================================")
    
    # 3. DEMONSTRAÇÃO DO PIPELINE (Exigência a)
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(include=['number']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ])
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=30, random_state=42, n_jobs=-1))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    # 4. CÁLCULO DAS MÉTRICAS EXIGIDAS (Exigência b e c)
    acc_global = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # Dicionário do Report para extrair Sensibilidade (Recall) e F1-Score
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    macro_sensibilidade = report_dict['macro avg']['recall']
    macro_f1 = report_dict['macro avg']['f1-score']
    
    # Cálculo da Especificidade a partir da Matriz de Confusão
    classes = pipeline.classes_
    specs = []
    for i in range(len(classes)):
        tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
        fp = cm[:, i].sum() - cm[i, i]
        especificidade_classe = tn / (tn + fp) if (tn + fp) > 0 else 0
        specs.append(especificidade_classe)
    macro_especificidade = np.mean(specs)

    print("\n[MATRIZ DE CONFUSÃO (Acurácia por classes)]")
    print(cm)
    print("\n[MÉTRICAS DE DESEMPENHO COMPUTADAS]")
    print(f"- Acurácia Global: {acc_global:.4f}")
    print(f"- Sensibilidade:   {macro_sensibilidade:.4f}")
    print(f"- Especificidade:  {macro_especificidade:.4f}")
    print(f"- F1-Score:        {macro_f1:.4f}")
    
    # Guardar modelo
    joblib.dump(pipeline, f'modelo_{target_col}.pkl')
    print(f"\n-> Modelo guardado: modelo_{target_col}.pkl")

for t in targets:
    treinar_e_avaliar(t)

print("\nProcesso concluído!")