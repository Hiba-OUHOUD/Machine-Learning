"""Tests du module de vivacite avec des images synthetiques (sans webcam).

    python test_vivacite.py          # affiche les scores et PASS / ECHEC
    pytest test_vivacite.py          # fonctionne aussi avec pytest

Ces tests verifient le CALCUL (preparer_zone, score_mouvement). Ils ne remplacent
pas evaluer_vivacite.py, qui mesure le module sur de vraies sequences de webcam.
"""
import cv2
import numpy as np

from vivacite import preparer_zone, score_mouvement, SEUIL_VIVACITE

BOITE = (200, 100, 440, 380)


def image_de_base():
    rng = np.random.default_rng(0)
    return cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 8)


def bruit(img, rng, sigma=3):
    """Simule le bruit d'une camera."""
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape),
                   0, 255).astype(np.uint8)


def score(frames):
    return score_mouvement([preparer_zone(f, BOITE) for f in frames])


def score_statique():
    """Image fixe (photo) : seul le bruit de camera change."""
    base, rng = image_de_base(), np.random.default_rng(1)
    return score([bruit(base, rng) for _ in range(3)])


def score_clignement():
    """Clignement simule : une zone s'eclaircit a la 2e image."""
    base, rng = image_de_base(), np.random.default_rng(2)
    frames = []
    for k in range(3):
        f = base.copy()
        f[180:230, 260:380] = np.clip(
            f[180:230, 260:380].astype(int) + (50 if k == 1 else 0), 0, 255)
        frames.append(bruit(f, rng))
    return score(frames)


def score_exposition():
    """Changement d'exposition de la webcam : toute l'image s'eclaircit a la 2e image,
    mais personne ne bouge."""
    base, rng = image_de_base(), np.random.default_rng(3)
    frames = [bruit(np.clip(base.astype(int) + (20 if k == 1 else 0), 0, 255)
                    .astype(np.uint8), rng) for k in range(3)]
    return score(frames)


# ---------------------------------------------------------------- tests
def test_photo_statique_non_vivante():
    s = score_statique()
    assert s < SEUIL_VIVACITE, f"photo statique : score {s:.2f} >= seuil {SEUIL_VIVACITE}"


def test_clignement_bien_plus_fort_que_statique():
    # Test relatif : reste valable si le seuil est recalibre plus tard
    s_clign, s_stat = score_clignement(), score_statique()
    assert s_clign > 5 * s_stat, f"clignement {s_clign:.2f} pas assez au-dessus de {s_stat:.2f}"


def test_changement_exposition_ignore():
    # Sans le retrait de la luminosite moyenne, ce score serait ~20 (faux mouvement)
    s = score_exposition()
    assert s < SEUIL_VIVACITE, f"exposition : score {s:.2f} >= seuil {SEUIL_VIVACITE}"


def test_zone_centree():
    z = preparer_zone(image_de_base(), BOITE)
    assert z.shape == (64, 64)
    assert abs(float(z.mean())) < 1e-3, "la zone doit etre centree (luminosite moyenne retiree)"


def test_boite_trop_petite():
    assert preparer_zone(image_de_base(), (0, 0, 5, 5)) is None


def test_boite_hors_image():
    assert preparer_zone(image_de_base(), (700, 500, 800, 600)) is None


TESTS = [test_photo_statique_non_vivante, test_clignement_bien_plus_fort_que_statique,
         test_changement_exposition_ignore, test_zone_centree,
         test_boite_trop_petite, test_boite_hors_image]


if __name__ == "__main__":
    print(f"Seuil actuel : {SEUIL_VIVACITE}")
    print(f"Score photo statique     : {score_statique():.2f}")
    print(f"Score clignement simule  : {score_clignement():.2f}")
    print(f"Score changement exposition : {score_exposition():.2f}\n")
    echecs = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            echecs += 1
            print(f"ECHEC {t.__name__} : {e}")
    print(f"\n{len(TESTS) - echecs}/{len(TESTS)} tests reussis")
    raise SystemExit(1 if echecs else 0)

