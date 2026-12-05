
import numpy as np

from detection import detecter_visage
from embedding import calculer_embedding
from bibliotheque import charger_bibliotheque


DIMENSION_EMBEDDING = 512

# Seuil de reconnaissance
SEUIL_DEFAUT = 0.33

# Correspondance entre les IDs et les noms des étudiants
NOMS_ETUDIANTS = {
    "ID_1": "khadiha essouni",
    "ID_3": "soukaina hamdani",
    "ID_4": "amine outaleb",
    "ID_5": "hiba amrani",
    "ID_6": "maryam radi",
    "ID_7": "hajar sakout",
    "ID_8": "aboubakr mikou",
    "ID_9": "ali ourahma",
    "ID_10": "khadija nahnahi",
    "ID_11": "hiba ouhoud"
}

_cache = {}


def normaliser_embedding(embedding):
    """Vérifie et normalise un embedding de 512 valeurs."""
    vecteur = np.asarray(embedding, dtype=np.float32)

    if vecteur.shape != (DIMENSION_EMBEDDING,):
        raise ValueError(
            f"Embedding attendu : ({DIMENSION_EMBEDDING},), "
            f"reçu : {vecteur.shape}"
        )

    if not np.isfinite(vecteur).all():
        raise ValueError("L'embedding contient des valeurs invalides.")

    norme = np.linalg.norm(vecteur)

    if norme == 0:
        raise ValueError("Impossible de normaliser un embedding nul.")

    return vecteur / norme


def distances_cosinus(embedding, bibliotheque):
    """
    Calcule la distance cosinus entre un embedding
    et chaque référence.
    """
    galerie = np.asarray(bibliotheque, dtype=np.float32)

    if galerie.ndim != 2 or galerie.shape[1] != DIMENSION_EMBEDDING:
        raise ValueError(
            "La bibliothèque doit avoir la forme "
            f"(nombre_etudiants, {DIMENSION_EMBEDDING}); "
            f"forme reçue : {galerie.shape}"
        )

    if galerie.shape[0] == 0:
        raise ValueError("La bibliothèque ne contient aucun étudiant.")

    if not np.isfinite(galerie).all():
        raise ValueError("La bibliothèque contient des valeurs invalides.")

    normes = np.linalg.norm(galerie, axis=1, keepdims=True)

    if np.any(normes == 0):
        raise ValueError("La bibliothèque contient un embedding nul.")

    galerie = galerie / normes
    requete = normaliser_embedding(embedding)

    similarites = galerie @ requete
    similarites = np.clip(similarites, -1.0, 1.0)

    return 1.0 - similarites


def identifier(embedding, bibliotheque, ids, seuil=SEUIL_DEFAUT):
    """
    Cherche la référence la plus proche.

    Retourne (identifiant, distance).
    """
    if not 0 <= seuil <= 2:
        raise ValueError("Le seuil doit être compris entre 0 et 2.")

    galerie = np.asarray(bibliotheque, dtype=np.float32)
    identifiants = np.asarray(ids)

    if galerie.ndim != 2:
        raise ValueError(
            "La bibliothèque doit être un tableau à deux dimensions."
        )

    if identifiants.ndim != 1 or len(identifiants) != len(galerie):
        raise ValueError(
            "Il faut un identifiant correspondant à chaque ligne "
            "de la bibliothèque."
        )

    distances = distances_cosinus(embedding, galerie)

    meilleur_index = int(np.argmin(distances))
    meilleure_distance = float(distances[meilleur_index])

    if meilleure_distance < seuil:
        return str(identifiants[meilleur_index]), meilleure_distance

    return "Non reconnu", meilleure_distance


def charger_bibliotheque_cachee(prefixe="bibliotheque"):
    """Charge et vérifie la bibliothèque une seule fois."""
    if prefixe not in _cache:

        bibliotheque, ids = charger_bibliotheque(prefixe)

        bibliotheque = np.asarray(bibliotheque, dtype=np.float32)
        ids = np.asarray(ids)

        if bibliotheque.ndim != 2:
            raise ValueError(
                "Le fichier des embeddings doit contenir un tableau 2D."
            )

        if bibliotheque.shape[1] != DIMENSION_EMBEDDING:
            raise ValueError(
                f"FaceNet doit produire {DIMENSION_EMBEDDING} valeurs par "
                f"embedding; la bibliothèque en contient "
                f"{bibliotheque.shape[1]}."
            )

        if ids.ndim != 1 or len(ids) != len(bibliotheque):
            raise ValueError(
                "Le nombre d'identifiants ne correspond pas "
                "au nombre d'embeddings."
            )

        _cache[prefixe] = (bibliotheque, ids)

    return _cache[prefixe]


def reconnaitre(img, seuil=SEUIL_DEFAUT, prefixe="bibliotheque"):
    """
    img : image PIL en RGB.

    Retourne (nom_complet, distance, statut).
    """

    bibliotheque, ids = charger_bibliotheque_cachee(prefixe)

    visage, statut = detecter_visage(img)

    if visage is None:
        return None, None, statut

    embedding = calculer_embedding(visage)

    identifiant, distance = identifier(
        embedding,
        bibliotheque,
        ids,
        seuil
    )

    # Si le visage n'est pas reconnu
    if identifiant == "Non reconnu":
        return "Non reconnu", distance, "ok"

    # Récupération du nom à partir de l'ID
    nom_complet = NOMS_ETUDIANTS.get(
        identifiant,
        identifiant
    )

    return nom_complet, distance, "ok"
