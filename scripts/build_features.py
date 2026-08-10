"""
Script para gerar o FeatureStore

Aqui eu tenho uma alternativa para a forma como o FeatureStore é criado na API.

Em vez de a própria API processar os CSVs toda vez que inicia, este script permite executar esse processamento separadamente e salvar o resultado em um arquivo. Isso pode ser útil futuramente se os dados crescerem ou se eu quiser usar um job separado para atualizar os dados.

"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config
from app.data_pipeline import build_feature_store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", default=str(config.EVENTS_PATH))
    parser.add_argument("--products", default=str(config.PRODUCTS_PATH))
    parser.add_argument("--out", default=str(config.DATA_DIR / "processed" / "feature_store.pkl"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    store = build_feature_store(args.events, args.products)
    with open(out_path, "wb") as f:
        pickle.dump(store, f)

    print(f"FeatureStore salvo em {out_path}")
    print(f"  produtos: {len(store.products_df)}")
    print(f"  usuários conhecidos: {len(store.known_users)}")
    print(f"  pares (user,product) com interações: {len(store.interaction_counts)}")


if __name__ == "__main__":
    main()
