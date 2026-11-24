"""
Chatbot de traitement des signalements d'habitants.

Pour chaque message, le chatbot :
  1. classe le signalement dans une des catégories officielles ;
  2. le route vers le bon service, avec un niveau d'urgence ;
  3. rédige une réponse polie au riverain ;
  4. lui indique le service qui traitera sa demande et le délai prévu.

Répartition des rôles (choix d'architecture) :
  - le LLM comprend le message, classe, route, évalue l'urgence et rédige la réponse ;
  - le CODE ajoute le nom public du service et le délai, lus dans
    data/reference/referentiel_services.csv. Le délai n'est jamais inventé par le LLM :
    c'est un engagement de la mairie (les valeurs fournies sont des exemples à valider).

Le LLM tourne :
  - via Ollama, sur le Mac (par défaut, gratuit) ;
  - ou via OpenRouter (modèles hébergés, payants), avec le même format d'appel.

Test rapide, depuis la racine du dépôt :
  python -m signalbench.chatbot "Un matelas traîne devant chez moi depuis 3 jours" --modele mistral-small3.2
  (avec PYTHONPATH=src, ou après `pip install -e .`)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time

import requests

from signalbench import config

FOURNISSEURS = {
    "ollama": f"{config.OLLAMA_URL}/v1",               # modèle local, gratuit
    "openrouter": "https://openrouter.ai/api/v1",      # modèles hébergés, payants
}

URGENCES = ["faible", "moyenne", "haute"]

LONGUEURS_REPONSE = {
    "courte": "2 phrases maximum",
    "detaillee": "4 à 6 phrases, en expliquant la suite donnée au signalement",
}


# ---------------------------------------------------------------------------
# 1. Données de référence : catégories, services, fiches, délais
# ---------------------------------------------------------------------------
def charger_grille() -> tuple[list[str], list[str], str]:
    """Catégories, services et fiches des services (créés à l'étape 2 du notebook)."""
    grille_file = config.DATA_REFERENCE / "grille.json"
    fiches_file = config.DATA_REFERENCE / "fiches_services.md"
    if not grille_file.exists():
        raise FileNotFoundError("data/reference/grille.json introuvable : lancez l'étape 2 du notebook.")
    grille = json.loads(grille_file.read_text(encoding="utf-8"))
    fiches = fiches_file.read_text(encoding="utf-8") if fiches_file.exists() else ""
    return grille["categories"], grille["services"], fiches


def charger_referentiel() -> dict[str, dict]:
    """Nom public et délais de chaque service, fixés par la mairie."""
    with open(config.DATA_REFERENCE / "referentiel_services.csv", encoding="utf-8") as fh:
        return {row["service"]: row for row in csv.DictReader(fh, delimiter=";")}


def informations_service(service: str | None, urgence: str | None, referentiel: dict) -> dict:
    """Choisit le libellé public et le délai à annoncer au riverain."""
    info = referentiel.get(service or "", referentiel.get("Autre service", {}))
    delai = info.get("delai_urgent") if urgence == "haute" else info.get("delai_standard")
    return {
        "service_libelle": info.get("libelle_public", "Service compétent"),
        "destinataire": info.get("destinataire", "au service compétent"),
        "delai": delai or "selon le service concerné",
        "delai_source": info.get("source", ""),
    }


def services_sans_referentiel() -> list[str]:
    """Services de la grille qui n'ont pas encore de ligne dans le référentiel des délais."""
    return sorted(set(charger_grille()[1]) - set(charger_referentiel()))


def message_final(reponse_llm: str | None, destinataire: str, delai: str) -> str:
    """Réponse du LLM + phrase standard ajoutée par le code (service et délai toujours exacts)."""
    debut = (reponse_llm or "Bonjour, merci pour votre signalement.").strip()
    return (f"{debut}\n\nVotre demande est transmise {destinataire}. "
            f"Délai de traitement prévu : {delai}.")


# ---------------------------------------------------------------------------
# 2. La consigne (le « prompt »)
# ---------------------------------------------------------------------------
def construire_consigne(categories: list[str], services: list[str], fiches: str,
                        avec_contexte: bool, longueur_reponse: str = "courte") -> str:
    """Consigne système : rôle du chatbot, listes autorisées et format de sortie."""
    consigne = (
        "Tu es l'agent d'accueil numérique d'une mairie. Tu traites les signalements des habitants "
        "concernant l'espace public.\n\n"
        "Catégories possibles (choisis exactement une de ces valeurs) :\n"
        + "\n".join(f"- {c}" for c in categories)
        + "\n\nServices possibles (choisis exactement une de ces valeurs) :\n"
        + "\n".join(f"- {s}" for s in services)
        + f"\n\nNiveaux d'urgence possibles : {', '.join(URGENCES)}.\n"
    )
    if avec_contexte and fiches:
        # Injection de contexte : les fiches tiennent entières dans la consigne (pas besoin de RAG).
        consigne += "\nFiches des services, pour t'aider à choisir :\n" + fiches + "\n"
    consigne += (
        "\nRéponds UNIQUEMENT avec un objet JSON, sans texte autour, de la forme :\n"
        '{"categorie": "...", "service": "...", "urgence": "...", "reponse": "..."}\n'
        f"Le champ \"reponse\" est le message adressé à l'habitant : poli, "
        f"{LONGUEURS_REPONSE[longueur_reponse]}. Il remercie et reformule le problème. "
        "Ne mentionne NI le nom du service NI aucun délai : ces informations officielles "
        "seront ajoutées automatiquement après ta réponse."
    )
    return consigne


# ---------------------------------------------------------------------------
# 3. L'appel au LLM (Ollama ou OpenRouter, même format)
# ---------------------------------------------------------------------------
def lire_cle_openrouter() -> str | None:
    """Clé OpenRouter lue dans le fichier .env (seulement si on utilise OpenRouter)."""
    env_file = config.ROOT / ".env"
    if env_file.exists():
        for ligne in env_file.read_text(encoding="utf-8").splitlines():
            if ligne.strip().startswith("OPENROUTER_API_KEY"):
                return ligne.split("=", 1)[1].strip().strip('"').strip("'")
    return os.getenv("OPENROUTER_API_KEY")


def appeler_llm(modele: str, system: str, message: str, fournisseur: str = "ollama",
                temperature: float = 0.0, max_tokens: int = 2000, essais: int = 3,
                timeout: int = 600, reflexion: bool = True) -> dict:
    """Envoie la consigne et le message au LLM. Renvoie le texte, les tokens et la latence.

    max_tokens est large (2000) car les modèles de raisonnement (gpt-oss) « réfléchissent »
    avant de répondre : avec une limite trop basse, leur réponse finale serait coupée.
    """
    url = f"{FOURNISSEURS[fournisseur]}/chat/completions"
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": modele,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": message}],
        "temperature": temperature,      # 0 : réponses stables, indispensable pour comparer
        "max_tokens": max_tokens,
    }
    if not reflexion:
        payload["reasoning_effort"] = "none"     # désactive la phase de réflexion (modèles de raisonnement)

    
    if fournisseur == "openrouter":
        cle = lire_cle_openrouter()
        if not cle:
            raise RuntimeError("Clé OpenRouter introuvable : ajoutez OPENROUTER_API_KEY=... dans .env")
        headers.update({"Authorization": f"Bearer {cle}", "X-Title": "SignalBench"})
        payload["usage"] = {"include": True}     # coût réel de l'appel

    for essai in range(1, essais + 1):
        try:
            t0 = time.perf_counter()
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):        # erreurs passagères : on réessaie
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            return {
                "texte": (data["choices"][0]["message"].get("content") or "").strip(),
                "tokens_entree": usage.get("prompt_tokens"),
                "tokens_sortie": usage.get("completion_tokens"),
                "tokens_raisonnement": details.get("reasoning_tokens", 0) or 0,
                "cout_usd": usage.get("cost", 0.0 if fournisseur == "ollama" else None),
                "finish_reason": data["choices"][0].get("finish_reason"),
                "latence_ms": round((time.perf_counter() - t0) * 1000),
            }
        except (requests.RequestException, KeyError, ValueError) as e:
            if essai == essais:
                raise RuntimeError(f"Appel impossible après {essais} essais : {e}") from e
            time.sleep(2 ** essai + random.uniform(0, 1))


# ---------------------------------------------------------------------------
# 4. Lecture et contrôle de la réponse
# ---------------------------------------------------------------------------
def extraire_json(texte: str) -> dict | None:
    """Récupère l'objet JSON même si le LLM l'entoure de texte ou de ```json ... ```."""
    texte = re.sub(r"```(?:json)?", "", texte or "")
    debut, fin = texte.find("{"), texte.rfind("}")
    if debut == -1 or fin <= debut:
        return None
    try:
        return json.loads(texte[debut:fin + 1])
    except json.JSONDecodeError:
        return None


def valider(valeur, autorisees: list[str]) -> str | None:
    """Ramène la valeur à une valeur autorisée (insensible à la casse), sinon None."""
    if not isinstance(valeur, str):
        return None
    index = {a.lower().strip(): a for a in autorisees}
    return index.get(valeur.lower().strip())


# ---------------------------------------------------------------------------
# 5. LA fonction du chatbot
# ---------------------------------------------------------------------------
def traiter_signalement(message: str, modele: str, fournisseur: str = "ollama",
                        avec_contexte: bool = True, longueur_reponse: str = "courte") -> dict:
    """Traite un message d'habitant et renvoie la décision du chatbot + les mesures."""
    categories, services, fiches = charger_grille()
    system = construire_consigne(categories, services, fiches, avec_contexte, longueur_reponse)
    appel = appeler_llm(modele, system, message, fournisseur)

    donnees = extraire_json(appel["texte"]) or {}
    categorie = valider(donnees.get("categorie"), categories)
    service = valider(donnees.get("service"), services)
    urgence = valider(donnees.get("urgence"), URGENCES)

    info = informations_service(service, urgence, charger_referentiel())
    return {
        "categorie": categorie,
        "service": service,
        "urgence": urgence,
        "reponse": donnees.get("reponse"),
        **info,
        "message_habitant": message_final(donnees.get("reponse"), info["destinataire"], info["delai"]),
        "json_valide": bool(donnees),
        "hors_liste": bool(donnees) and (categorie is None or service is None),
        "modele": modele,
        "fournisseur": fournisseur,
        "avec_contexte": avec_contexte,
        "longueur_reponse": longueur_reponse,
        **{k: v for k, v in appel.items() if k != "texte"},
        "texte_brut": appel["texte"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tester le chatbot sur un message d'habitant.")
    p.add_argument("message")
    p.add_argument("--modele", default="mistral-small3.2")
    p.add_argument("--fournisseur", choices=list(FOURNISSEURS), default="ollama")
    p.add_argument("--sans-contexte", action="store_true", help="n'ajoute pas les fiches des services")
    p.add_argument("--longueur", choices=list(LONGUEURS_REPONSE), default="courte")
    a = p.parse_args()
    if manquants := services_sans_referentiel():
        print(f"Attention : services sans délai dans data/reference/referentiel_services.csv : {manquants}\n")
    res = traiter_signalement(a.message, a.modele, a.fournisseur, not a.sans_contexte, a.longueur)
    print("=== Réponse envoyée au riverain ===")
    print(res["message_habitant"])
    print("\n=== Détails ===")
    print(json.dumps({k: v for k, v in res.items() if k not in ("texte_brut", "message_habitant")},
                     ensure_ascii=False, indent=2))
