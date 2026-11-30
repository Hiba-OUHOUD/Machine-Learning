import os
import time
from pathlib import Path

import cv2
from PIL import Image

from reconnaissance import reconnaitre, SEUIL_DEFAUT
from vivacite import verifier_vivacite, SEUIL_VIVACITE


PREFIXE = "bibliotheque"
NB_IMAGES = 3
INTERVALLE = 0.5


def bibliotheque_disponible(prefixe=PREFIXE):
    return (
        Path(f"{prefixe}_embeddings.npy").exists()
        and Path(f"{prefixe}_ids.npy").exists()
    )


def controler_presence(
    frames,
    seuil=SEUIL_DEFAUT,
    seuil_vivacite=SEUIL_VIVACITE,
    prefixe=PREFIXE
):
    """Vérifie la vivacité puis reconnaît le visage.

    frames : liste de 3 images PIL en RGB.
    """
    debut = time.perf_counter()

    res = {
        "decision": None,
        "nom": None,
        "distance": None,
        "vivant": False,
        "score_vivacite": 0.0,
        "statut": "ok",
        "temps": 0.0,
    }

    vivant, score, statut = verifier_vivacite(frames, seuil_vivacite)
    res.update(vivant=vivant, score_vivacite=score, statut=statut)

    if statut != "ok":
        res["decision"] = "VISAGE_NON_EXPLOITABLE"

    elif not vivant:
        res["decision"] = "VIVACITE_NON_VALIDEE"

    else:
        image_centrale = frames[len(frames) // 2]
        nom, distance, statut_reco = reconnaitre(
            image_centrale, seuil, prefixe
        )

        res.update(nom=nom, distance=distance, statut=statut_reco)

        if nom is None:
            res["decision"] = "VISAGE_NON_EXPLOITABLE"
        elif nom == "Non reconnu":
            res["decision"] = "NON_RECONNU"
        else:
            res["decision"] = "PRESENT"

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

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    return frames


def lancer_webcam(camera=0):
    avec_biblio = bibliotheque_disponible()

    if not avec_biblio:
        print("Bibliothèque introuvable : mode vivacité seule.")
        print("(lancez python bibliotheque.py quand les images seront prêtes)")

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
            2,
        )

        if time.time() < jusqu_a:
            cv2.putText(
                affichage, message, (10, 60), police, 0.8, couleur, 2
            )

        cv2.imshow("Controle d'assiduite", affichage)

        touche = cv2.waitKey(1) & 0xFF

        if touche == ord("q"):
            break

        if touche == ord("c"):
            debut = time.perf_counter()

            print("Bouge legerement la tete pendant la capture.")
            time.sleep(1.0)

            frames = capturer_images(cap)

            if frames is None:
                print("Erreur de lecture de la webcam.")
                break

            if avec_biblio:
                resultat = controler_presence(frames)
                total = time.perf_counter() - debut

                print(resultat)
                print(f"Temps capture + traitement : {total:.2f} s")

                if resultat["decision"] == "PRESENT":
                    message = f"PRESENT : {resultat['nom']}"
                    couleur = (0, 200, 0)
                else:
                    message = resultat["decision"]
                    couleur = (0, 0, 255)

            else:
                vivant, score, statut = verifier_vivacite(frames)
                print(
                    f"vivant={vivant}  score={score:.2f}  statut={statut}"
                )
                message = (
                    f"{'VIVANT' if vivant else 'VIVACITE NON VALIDEE'} "
                    f"score={score:.1f}"
                )
                couleur = (0, 200, 0) if vivant else (0, 0, 255)

            jusqu_a = time.time() + 3

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    lancer_webcam()