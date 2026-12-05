
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from reconnaissance import (
    reconnaitre,
    SEUIL_DEFAUT,
    NOMS_ETUDIANTS
)

from detection import mtcnn
from anti_spoofing import verifier_visage
from vivacite import verifier_vivacite, SEUIL_VIVACITE


PREFIXE = "bibliotheque"
NB_IMAGES = 3
INTERVALLE = 0.5


def bibliotheque_disponible(prefixe=PREFIXE):
    return (
        Path(f"{prefixe}_embeddings.npy").exists()
        and Path(f"{prefixe}_ids.npy").exists()
    )


def controler_anti_spoofing(frames):
    """Vérifie si le visage central semble réel ou faux."""

    image_centrale = frames[len(frames) // 2]

    # Détection du visage avec MTCNN
    boites, probabilites = mtcnn.detect(image_centrale)

    if boites is None:
        return False, 0.0, "aucun_visage"

    if len(boites) > 1:
        return False, 0.0, "plusieurs_visages"

    # Conversion PIL RGB vers OpenCV BGR
    image_rgb = np.array(image_centrale)
    image_bgr = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2BGR
    )

    # Vérification avec MiniFASNetV2
    resultat = verifier_visage(
        image_bgr,
        boites[0]
    )

    classe = resultat["classe_modele"]
    confiance = resultat["confiance"]
    vivant = resultat["vivant"]

    print(
        f"Anti-spoofing : {classe} | "
        f"Confiance : {confiance:.3f}"
    )

    return vivant, confiance, "ok"


def controler_presence(
    frames,
    seuil=SEUIL_DEFAUT,
    seuil_vivacite=SEUIL_VIVACITE,
    prefixe=PREFIXE
):
    """Anti-spoofing, vivacité puis reconnaissance."""

    debut = time.perf_counter()

    res = {
        "decision": None,
        "nom": None,
        "distance": None,
        "vivant": False,
        "score_anti_spoofing": 0.0,
        "score_vivacite": 0.0,
        "statut": "ok",
        "temps": 0.0,
    }

    # 1. Vérification anti-spoofing
    vivant_anti, score_anti, statut_anti = (
        controler_anti_spoofing(frames)
    )

    res["score_anti_spoofing"] = score_anti

    if statut_anti != "ok":
        res["statut"] = statut_anti
        res["decision"] = "VISAGE_NON_EXPLOITABLE"

    elif not vivant_anti:
        res["decision"] = "ANTI_SPOOFING_NON_VALIDE"

    else:

        # 2. Vérification du mouvement
        vivant, score, statut = verifier_vivacite(
            frames,
            seuil_vivacite
        )

        res.update(
            vivant=vivant,
            score_vivacite=score,
            statut=statut
        )

        if statut != "ok":
            res["decision"] = "VISAGE_NON_EXPLOITABLE"

        elif not vivant:
            res["decision"] = "VIVACITE_NON_VALIDEE"

        else:

            # 3. Reconnaissance FaceNet
            image_centrale = frames[len(frames) // 2]

            nom, distance, statut_reco = reconnaitre(
                image_centrale,
                seuil,
                prefixe
            )

            res.update(
                nom=nom,
                distance=distance,
                statut=statut_reco
            )

            if statut_reco != "ok" or nom is None:
                res["nom"] = None
                res["decision"] = "VISAGE_NON_EXPLOITABLE"

            elif nom == "Non reconnu":
                res["nom"] = None
                res["decision"] = "NON_RECONNU"

            elif nom in NOMS_ETUDIANTS:
                res["nom"] = NOMS_ETUDIANTS[nom]
                res["decision"] = "PRESENT"

            elif nom in NOMS_ETUDIANTS.values():
                res["nom"] = nom
                res["decision"] = "PRESENT"

            else:
                res["nom"] = None
                res["decision"] = "NON_RECONNU"

    res["temps"] = time.perf_counter() - debut

    return res


def capturer_images(cap, nb=NB_IMAGES, intervalle=INTERVALLE):
    """Capture plusieurs images RGB depuis la webcam."""

    frames = []

    for _ in range(nb):
        fin = time.time() + intervalle
        bgr = None

        while time.time() < fin or bgr is None:
            ok, image_lue = cap.read()

            if not ok:
                return None

            bgr = image_lue

        rgb = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB
        )

        frames.append(Image.fromarray(rgb))

    return frames


def lancer_webcam(camera=0):

    avec_biblio = bibliotheque_disponible()

    if not avec_biblio:
        print("Bibliothèque introuvable : mode tests anti-spoofing et vivacité.")
        print(
            "Lancez python bibliotheque.py "
            "quand les images seront prêtes."
        )

    api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY

    cap = cv2.VideoCapture(camera, api)

    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam.")
        return

    police = cv2.FONT_HERSHEY_SIMPLEX
    message = ""
    couleur = (255, 255, 255)
    jusqu_a = 0.0

    while True:

        ok, bgr = cap.read()

        if not ok:
            break

        affichage = bgr.copy()

        cv2.putText(
            affichage,
            "C = controler | Q = quitter",
            (10, 25),
            police,
            0.6,
            (255, 255, 255),
            2
        )

        if time.time() < jusqu_a:

            cv2.putText(
                affichage,
                message,
                (10, 60),
                police,
                0.65,
                couleur,
                2
            )

        cv2.imshow("Controle d'assiduite", affichage)

        touche = cv2.waitKey(1) & 0xFF

        if touche == ord("q"):
            break

        if touche == ord("c"):

            debut = time.perf_counter()

            print("\n--- NOUVEAU CONTROLE ---")
            print("Bouge legerement la tete pendant la capture.")

            time.sleep(1.0)

            frames = capturer_images(cap)

            if frames is None:
                print("Erreur de lecture de la webcam.")
                break

            if avec_biblio:

                resultat = controler_presence(frames)

                total = time.perf_counter() - debut

                print("\nResultat :", resultat)

                print(
                    f"Temps capture + traitement : {total:.2f} s"
                )

                decision = resultat["decision"]

                if decision == "PRESENT":

                    message = f"PRESENT : {resultat['nom']}"
                    couleur = (0, 200, 0)

                elif decision == "ANTI_SPOOFING_NON_VALIDE":

                    message = "PHOTO OU VISAGE SUSPECT"
                    couleur = (0, 0, 255)

                elif decision == "VIVACITE_NON_VALIDEE":

                    message = "MOUVEMENT NON VALIDE"
                    couleur = (0, 0, 255)

                else:

                    message = decision
                    couleur = (0, 0, 255)

            else:

                # Mode test sans bibliothèque FaceNet

                vivant_anti, score_anti, statut_anti = (
                    controler_anti_spoofing(frames)
                )

                if statut_anti != "ok":

                    print("Statut anti-spoofing :", statut_anti)
                    message = "VISAGE NON EXPLOITABLE"
                    couleur = (0, 0, 255)

                elif not vivant_anti:

                    print(
                        f"Anti-spoofing non valide : "
                        f"{score_anti:.3f}"
                    )

                    message = "PHOTO OU VISAGE SUSPECT"
                    couleur = (0, 0, 255)

                else:

                    vivant, score, statut = verifier_vivacite(
                        frames
                    )

                    print(
                        f"Anti-spoofing : REAL "
                        f"({score_anti:.3f})"
                    )

                    print(
                        f"Vivacite : {vivant} | "
                        f"Score : {score:.2f} | "
                        f"Statut : {statut}"
                    )

                    message = (
                        "CONTROLES VALIDES"
                        if vivant and statut == "ok"
                        else "VIVACITE NON VALIDEE"
                    )

                    couleur = (
                        (0, 200, 0)
                        if vivant and statut == "ok"
                        else (0, 0, 255)
                    )

            jusqu_a = time.time() + 3

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    lancer_webcam()
