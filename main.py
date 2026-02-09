# main.py
import argparse
from model_pipeline import run_pipeline   # <-- c’est bien run_pipeline qui existe !

def main():
    parser = argparse.ArgumentParser(description="Pipeline MLOps Attrition")
    parser.add_argument("--prepare", action="store_true", help="Préparer données + entraîner modèle")

    args = parser.parse_args()

    if args.prepare:
        print("=== Exécution du pipeline complet ===")
        run_pipeline()                     # <-- Fonction qui existe vraiment
        print("=== Modèle et fichiers enregistrés avec succès ===")
        print("Tu peux maintenant lancer : make web")

if __name__ == "__main__":
    main()
