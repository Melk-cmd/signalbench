"""
Configuration centrale du projet : chemins des dossiers et modèles utilisés.

Pour changer un modèle ou un chemin, on le change ICI, une seule fois :
le notebook, le chatbot et la démo lisent tous ce fichier.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Chemins (calculés à partir de l'emplacement de ce fichier : src/signalbench/config.py)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]            # racine du dépôt signalbench/

DATA_RAW = ROOT / "data" / "raw"                      # CSV Dans Ma Rue téléchargé (non versionné)
DATA_PROCESSED = ROOT / "data" / "processed"          # signalements nettoyés (non versionné)
DATA_REFERENCE = ROOT / "data" / "reference"          # grille, fiches et délais des services (versionné)
DATA_BENCHMARK = ROOT / "data" / "benchmark"          # messages, journal des LLM, notes (versionné)
MODELS_DIR = ROOT / "models"                          # modèles entraînés (non versionné)
FIGURES_DIR = ROOT / "reports" / "figures"            # graphiques du rapport

FICHIER_SIGNALEMENTS = DATA_RAW / "dans-ma-rue-2026.csv"

# ---------------------------------------------------------------------------
# Ollama : les LLM tournent sur le Mac
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"

# Les 4 LLM comparés : 4 éditeurs différents, 4 tailles différentes.
# Clé = nom exact dans Ollama (commande `ollama pull <nom>`), valeur = description.
MODELES_COMPARES = {
    "mistral-small3.2": "Mistral Small 3.2 · Mistral AI (France) · 24 milliards de paramètres",
    "gpt-oss:20b":      "gpt-oss 20B · OpenAI · 20 milliards · modèle de raisonnement",
    "gemma4":           "Gemma 4 12B · Google · 12 milliards",
    "llama3.1:8b":      "Llama 3.1 8B · Meta · 8 milliards",
}

# Générateur des messages d'habitants et juge des réponses : famille Qwen,
# volontairement DIFFÉRENTE des modèles comparés (évite qu'un modèle soit avantagé
# sur des textes qu'il a lui-même écrits).
MODELE_GENERATEUR = "qwen3.5:9b"      # rapide : produit des milliers de messages
#MODELE_JUGE = "qwen3.6:27b"           # plus gros : plus fiable pour noter

# Modèle entraîné par l'équipe : CamemBERT, le BERT français
MODELE_CAMEMBERT = "almanach/camembert-base"

SEED = 42                             # même tirage aléatoire à chaque exécution
