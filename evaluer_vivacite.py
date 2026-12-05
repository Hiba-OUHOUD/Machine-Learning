"""Evalue le module de vivacite sur les sequences enregistrees.

    python evaluer_vivacite.py

Lit dataset/vivacite/{vivant,ecran}/<nom>/seq_XXX/frame_{0,1,2}.jpg,
calcule le score de mouvement de chaque sequence avec vivacite.py, puis affiche
pour plusieurs seuils la part de sequences acceptees comme "vivantes".
"""
from pathlib import Path

import numpy as np
from PIL import Image

from vivacite import verifier_vivacite, SEUIL_VIVACITE

DOSSIER = Path("dataset/vivacite")
TYPES = ["vivant", "ecran"]
SEUILS_TESTES = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]


def scores_du_type(type_):
    """Retourne la liste des scores de mouvement du type (0 si aucun visage detecte).
    Les sequences incompletes (moins de 3 images) sont ignorees."""
    scores = []
    racine = DOSSIER / type_
    if not racine.exists():
        return scores
    for seq in sorted(p for p in racine.rglob("seq_*") if p.is_dir()):
        chemins = [seq / f"frame_{i}.jpg" for i in range(3)]
        if not all(c.exists() for c in chemins):
            print(f"  {seq.parent.name}/{seq.name} : sequence incomplete, ignoree")
            continue
        frames = [Image.open(c).convert("RGB") for c in chemins]
        _, score, statut = verifier_vivacite(frames)
        if statut != "ok":
            print(f"  {seq.parent.name}/{seq.name} : {statut} (compte comme non vivant)")
        scores.append(score)
    return scores


def main():
    scores = {t: np.array(scores_du_type(t)) for t in TYPES}
    print()
    for t in TYPES:
        s = scores[t]
        if len(s):
            print(f"{t:7s}: {len(s)} sequences, score moyen {s.mean():.2f} "
                  f"(min {s.min():.2f}, max {s.max():.2f})")
        else:
            print(f"{t:7s}: aucune sequence")

    print(f"\nSeuil actuel dans vivacite.py : {SEUIL_VIVACITE}")
    print(f"\n{'Seuil':>6} {'Vivants acceptes':>17} {'Ecran accepte':>14}")
    for seuil in SEUILS_TESTES:
        ligne = f"{seuil:6.1f}"
        for t in TYPES:
            s = scores[t]
            ligne += f" {(s > seuil).mean():>16.0%}" if len(s) else f" {'-':>16}"
        print(ligne)
    print("\nObjectif : 'Vivants acceptes' le plus haut possible, "
          "'Ecran' le plus bas possible.")
    print("Mettez le seuil retenu dans SEUIL_VIVACITE (vivacite.py).")


if __name__ == "__main__":
    main()
