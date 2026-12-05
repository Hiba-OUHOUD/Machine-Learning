
from pathlib import Path
import cv2
import numpy as np

from detection import mtcnn
from anti_spoofing import verifier_visage


# ==========================================
# CONFIGURATION
# ==========================================

DOSSIER_DATASET = (
    Path(__file__).resolve().parent
    / "dataset_anti_spoofing"
)

# Seuils a tester
SEUILS = np.arange(0.50, 1.00, 0.05)


# ==========================================
# EVALUATION DES IMAGES
# ==========================================

def evaluer_images():

    resultats = []

    for categorie in ["REAL", "FAKE"]:

        dossier = DOSSIER_DATASET / categorie

        if not dossier.exists():
            print(f"Dossier introuvable : {dossier}")
            return []

        images = [
            f for f in dossier.iterdir()
            if f.suffix.lower() in [
                ".jpg", ".jpeg", ".png", ".bmp"
            ]
        ]

        print(
            f"\nCategorie {categorie} : "
            f"{len(images)} images"
        )

        for chemin in images:

            image_bgr = cv2.imread(str(chemin))

            if image_bgr is None:
                print("Image illisible :", chemin.name)
                continue

            # Conversion BGR vers RGB pour MTCNN
            image_rgb = cv2.cvtColor(
                image_bgr,
                cv2.COLOR_BGR2RGB
            )

            # Detection du visage
            boites, probabilites = mtcnn.detect(image_rgb)

            if boites is None or len(boites) != 1:
                print(
                    "Visage absent ou multiple :",
                    chemin.name
                )
                continue

            # Prediction MiniFASNetV2
            resultat = verifier_visage(
                image_bgr,
                boites[0],
                seuil=0.0
            )

            # Recuperation du score de la classe REAL
            score_real = resultat["scores"][1]

            resultats.append({
                "nom": chemin.name,
                "categorie": categorie,
                "classe": resultat["classe_modele"],
                "score_real": score_real
            })

            print(
                f"{chemin.name} | "
                f"Attendu={categorie} | "
                f"Prediction={resultat['classe_modele']} | "
                f"Score REAL={score_real:.4f}"
            )

    return resultats


# ==========================================
# CALCUL DES METRIQUES
# ==========================================

def calculer_metriques(resultats):

    reels = [
        r for r in resultats
        if r["categorie"] == "REAL"
    ]

    faux = [
        r for r in resultats
        if r["categorie"] == "FAKE"
    ]

    if not reels or not faux:
        print(
            "\nErreur : il faut des images REAL "
            "et FAKE exploitables."
        )
        return

    print("\n===================================")
    print("       BILAN DU DATASET")
    print("===================================")

    print("Images REAL :", len(reels))
    print("Images FAKE :", len(faux))
    print("Total :", len(resultats))

    print("\n===================================")
    print("       RESULTATS PAR SEUIL")
    print("===================================")

    meilleur = None

    for seuil in SEUILS:

        # Vrais visages acceptes
        reels_acceptes = sum(
            r["score_real"] >= seuil
            for r in reels
        )

        # Fausses images acceptees comme reelles
        faux_acceptes = sum(
            r["score_real"] >= seuil
            for r in faux
        )

        # FAR : False Acceptance Rate
        far = (
            faux_acceptes / len(faux)
        ) * 100

        # FRR : False Rejection Rate
        frr = (
            (len(reels) - reels_acceptes) / len(reels)
        ) * 100

        # Accuracy globale
        exactitude = (
            reels_acceptes
            + len(faux)
            - faux_acceptes
        ) / (len(reels) + len(faux)) * 100

        print(
            f"Seuil={seuil:.2f} | "
            f"FAR={far:.2f}% | "
            f"FRR={frr:.2f}% | "
            f"Accuracy={exactitude:.2f}%"
        )

        # Choix indicatif du seuil
        score = far + frr

        if meilleur is None or score < meilleur["score"]:

            meilleur = {
                "seuil": seuil,
                "far": far,
                "frr": frr,
                "accuracy": exactitude,
                "score": score
            }

    # Affichage du meilleur seuil
    print("\n===================================")
    print("       MEILLEUR SEUIL INDICATIF")
    print("===================================")

    print(f"Seuil    : {meilleur['seuil']:.2f}")
    print(f"FAR      : {meilleur['far']:.2f}%")
    print(f"FRR      : {meilleur['frr']:.2f}%")
    print(f"Accuracy : {meilleur['accuracy']:.2f}%")


# ==========================================
# PROGRAMME PRINCIPAL
# ==========================================

if __name__ == "__main__":

    print("========================================")
    print("       EVALUATION DE MINIFASNETV2")
    print("========================================")

    resultats = evaluer_images()

    if resultats:
        calculer_metriques(resultats)

    print("\nEvaluation terminee.")
