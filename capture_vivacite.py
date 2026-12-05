"""Enregistre des sequences de 3 images consecutives pour tester la vivacite.

Types de sequences :
    vivant : un vrai visage devant la camera (naturel, sans rester fige)
    ecran  : une photo affichee sur un telephone (pose sur un support)

Exemples :
    python capture_vivacite.py vivant ID_01
    python capture_vivacite.py ecran ID_01_ecran --nombre 10
    python capture_vivacite.py ecran ID_01_ecran --intervalle 0.3

ESPACE = enregistrer une sequence | Q = quitter

Les sequences vont dans dataset/vivacite/<type>/<nom>/seq_001/ (frame_0.jpg,
frame_1.jpg, frame_2.jpg), ce que lit evaluer_vivacite.py.
"""
import argparse
import os
import re
import time
from pathlib import Path

import cv2

DOSSIER = Path("dataset/vivacite")

CONSIGNES = {
    "vivant": "Vrai visage : naturel, ne restez pas fige",
    "ecran": "Montrez la photo sur l'ecran du telephone",
}


def lire_pendant(cap, duree):
    """Continue de lire la webcam pendant 'duree' secondes (vide le tampon)
    et retourne la derniere image."""
    fin = time.time() + duree
    bgr = None
    while time.time() < fin:
        ok, img = cap.read()
        if ok:
            bgr = img
    return bgr


def main():
    ap = argparse.ArgumentParser(description="Capture de sequences pour la vivacite")
    ap.add_argument("type", choices=["vivant", "ecran"])
    ap.add_argument("nom", help="ex. ID_01 (vivant) ou ID_01_ecran (attaque)")
    ap.add_argument("--nombre", type=int, default=10, help="nombre de sequences")
    ap.add_argument("--intervalle", type=float, default=0.3,
                    help="secondes entre 2 images (doit correspondre a pipeline.py)")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.nom):
        print("Nom invalide : lettres, chiffres, _ et - seulement.")
        return

    # Exigence du cahier des charges : consentement ecrit avant toute collecte
    # (necessaire pour les vrais visages ; pour une attaque, c'est la photo d'un etudiant)
    rep = input(f"{args.nom} : le formulaire de consentement est-il signe ? (o/n) ")
    if rep.strip().lower() not in ("o", "oui"):
        print("Collecte annulee : consentement requis.")
        return

    dossier = DOSSIER / args.type / args.nom
    dossier.mkdir(parents=True, exist_ok=True)
    numero = sum(1 for d in dossier.iterdir() if d.is_dir()) + 1

    api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, api)
    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam.")
        return

    police = cv2.FONT_HERSHEY_SIMPLEX
    faites = 0
    while faites < args.nombre:
        ok, bgr = cap.read()
        if not ok:
            print("Erreur de lecture de la webcam.")
            break
        aff = bgr.copy()
        cv2.putText(aff, f"{args.type} / {args.nom} : {faites}/{args.nombre}",
                    (10, 25), police, 0.7, (255, 255, 255), 2)
        cv2.putText(aff, CONSIGNES[args.type], (10, 55), police, 0.6, (0, 255, 255), 2)
        cv2.putText(aff, "ESPACE = sequence de 3 images | Q = quitter",
                    (10, aff.shape[0] - 12), police, 0.5, (255, 255, 255), 1)
        cv2.imshow("Capture vivacite", aff)

        touche = cv2.waitKey(1) & 0xFF
        if touche == ord("q"):
            break
        if touche == 32:
            images = [bgr]
            for _ in range(2):
                images.append(lire_pendant(cap, args.intervalle))
            if any(img is None for img in images):
                print("Sequence incomplete (erreur webcam), ignoree.")
                continue
            # On cree le dossier seulement si les 3 images sont valides
            seq = dossier / f"seq_{numero:03d}"
            seq.mkdir()
            for i, img in enumerate(images):
                cv2.imwrite(str(seq / f"frame_{i}.jpg"), img)
            numero += 1
            faites += 1
            print(f"Sequence enregistree : {seq}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"{faites} sequence(s) enregistree(s) dans {dossier}")


if __name__ == "__main__":
    main()
