
import cv2
import numpy as np
import torch
import importlib.util

from pathlib import Path


# Chemins du projet
DOSSIER = Path(__file__).resolve().parent

CHEMIN_POIDS = DOSSIER / "modeles" / "MiniFASNetV2.pth"

CHEMIN_ARCHITECTURE = (
    DOSSIER
    / "models"
    / "face-anti-spoofing-main"
    / "models"
    / "fastnet.py"
)

# Configuration
TAILLE = 80
ECHELLE = 2.7
SEUIL_CONFIANCE = 0.60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

_modele = None


def charger_modele():
    """Charge MiniFASNetV2 une seule fois."""

    global _modele

    if _modele is not None:
        return _modele

    if not CHEMIN_ARCHITECTURE.exists():
        raise FileNotFoundError(
            f"Architecture introuvable : {CHEMIN_ARCHITECTURE}"
        )

    if not CHEMIN_POIDS.exists():
        raise FileNotFoundError(
            f"Poids introuvables : {CHEMIN_POIDS}"
        )

    # Importer fastnet.py depuis son chemin exact
    spec = importlib.util.spec_from_file_location(
        "fastnet_reference",
        CHEMIN_ARCHITECTURE
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Créer le modèle
    modele = module.MiniFASNetV2()

    # Charger les poids pré-entraînés
    poids = torch.load(
        CHEMIN_POIDS,
        map_location=DEVICE,
        weights_only=True
    )

    modele.load_state_dict(poids, strict=True)

    modele.to(DEVICE)
    modele.eval()

    _modele = modele

    print("MiniFASNetV2 chargé avec succès sur", DEVICE)

    return _modele


def preparer_visage(image_bgr, boite):
    """
    Recadre le visage et le prépare au format 80x80.
    image_bgr : image OpenCV en BGR.
    boite : coordonnées [x1, y1, x2, y2].
    """

    hauteur, largeur = image_bgr.shape[:2]

    x1, y1, x2, y2 = [int(round(v)) for v in boite]

    box_w = x2 - x1
    box_h = y2 - y1

    if box_w <= 0 or box_h <= 0:
        raise ValueError("Boite de visage invalide")

    echelle = min(
        (hauteur - 1) / box_h,
        (largeur - 1) / box_w,
        ECHELLE
    )

    nouvelle_largeur = box_w * echelle
    nouvelle_hauteur = box_h * echelle

    centre_x = x1 + box_w / 2
    centre_y = y1 + box_h / 2

    gauche = max(
        0, int(centre_x - nouvelle_largeur / 2)
    )
    haut = max(
        0, int(centre_y - nouvelle_hauteur / 2)
    )
    droite = min(
        largeur - 1,
        int(centre_x + nouvelle_largeur / 2)
    )
    bas = min(
        hauteur - 1,
        int(centre_y + nouvelle_hauteur / 2)
    )

    visage = image_bgr[haut:bas + 1, gauche:droite + 1]

    if visage.size == 0:
        raise ValueError("Recadrage du visage impossible")

    visage = cv2.resize(
        visage,
        (TAILLE, TAILLE)
    )

    # BGR -> tenseur PyTorch, sans normalisation
    tenseur = torch.from_numpy(
        np.ascontiguousarray(
            visage.transpose(2, 0, 1)
        )
    ).float()

    return tenseur.unsqueeze(0).to(DEVICE)


def verifier_visage(image_bgr, boite, seuil=SEUIL_CONFIANCE):
    """
    Vérifie si le visage semble réel ou faux.

    Retourne les scores et la décision anti-spoofing.
    """

    modele = charger_modele()

    entree = preparer_visage(image_bgr, boite)

    with torch.inference_mode():
        sortie = modele(entree)
        probabilites = torch.softmax(sortie, dim=1)

    indice = int(torch.argmax(probabilites, dim=1).item())
    confiance = float(probabilites[0, indice].item())

    # Dans cette architecture : classe 1 = REAL
    classe = "REAL" if indice == 1 else "FAKE"

    vivant = (
        indice == 1
        and confiance >= seuil
    )

    return {
        "classe_modele": classe,
        "vivant": vivant,
        "confiance": confiance,
        "scores": probabilites[0].cpu().tolist()
    }
