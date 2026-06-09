import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

def carregar_modelos():
    targets = ['product_category', 'payment_method', 'age_group']
    modelos = {}
    for t in targets:
        caminho = f'modelo_{t}.pkl'
        try:
            modelos[t] = joblib.load(caminho)
        except FileNotFoundError:
            print(f"ERRO: O arquivo '{caminho}' não foi encontrado.")
            print("Execute o script 'treinar.py' primeiro para gerar os modelos .pkl!")
            exit()
    return modelos, targets

def demonstrar_sistema():
    modelos, targets = carregar_modelos()
    
    print("\n==================================================")
    print("      MÓDULO DE INFERÊNCIA: VENDAS INTELIGENTES      ")
    print("==================================================")
    
    # Dados de uma circunstância de venda (Pode alterar estes valores na hora de apresentar)
    circunstancia_venda = {
        'age_group': '26-35',          
        'gender': 'Male',
        'city': 'San Francisco',
        'customer_segment': 'Returning',
        'product_category': 'Books',   
        'original_price': 150.00,
        'discount_pct': 15,
        'final_price': 127.50,
        'quantity': 1,
        'purchase_amount': 127.50,
        'payment_method': 'Credit Card',
        'purchase_hour': 14,
        'is_weekend': 1,
        'is_black_friday': 0
    }

    df_nova_venda = pd.DataFrame([circunstancia_venda])

    print("\nCircunstância da Venda Analisada:")
    print(f"- Gênero: {circunstancia_venda['gender']}")
    print(f"- Cidade: {circunstancia_venda['city']}")
    print(f"- Valor Total: ${circunstancia_venda['purchase_amount']}")
    print(f"- Hora da Compra: {circunstancia_venda['purchase_hour']}h")
    print("--------------------------------------------------\n")

    print("PREDIÇÕES DO CLASSIFICADOR:\n")

    for t in targets:
        # Tira a coluna alvo dos dados de entrada para o modelo poder adivinhar
        X_entrada = df_nova_venda.drop(columns=[t], errors='ignore')
        modelo = modelos[t]
        
        # Faz a inferência
        predicao = modelo.predict(X_entrada)[0]
        probabilidades = modelo.predict_proba(X_entrada)[0]
        
        # Pega a probabilidade mais alta (grau de certeza)
        certeza = max(probabilidades) * 100
        
        print(f"Alvo: {t.replace('_', ' ').upper()}")
        print(f"   => Predição: {predicao}")
        print(f"   => Grau de Certeza: {certeza:.2f}%\n")

if __name__ == "__main__":
    demonstrar_sistema()