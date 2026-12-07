"""Logique de la séance d'assiduité (sans Streamlit, sans modèles).

Ce module ne dépend d'aucun modèle : il reçoit le dictionnaire produit par
pipeline.controler_presence() et décide quoi afficher / enregistrer.
Il peut donc être testé sans webcam (voir test_logique.py).
"""
import csv
import io
import time
from datetime import datetime
from pathlib import Path

STATUT_PRESENT = "PRESENT"
STATUT_MANUEL = "PRESENT_MANUEL"
STATUT_ABSENT = "ABSENT"

COLONNES_CSV = ["date", "heure", "identifiant", "statut"]   # cahier des charges 6.1
COLONNES_JOURNAL = ["horodatage", "decision", "identifiant", "distance",
                    "score_anti_spoofing", "score_vivacite", "temps_s"]

DETAIL_STATUT = {
    "aucun_visage": "aucun visage détecté",
    "plusieurs_visages": "plusieurs visages dans l'image (un seul à la fois)",
    "confiance_faible": "visage pas assez net / mal éclairé",
}


def message_pour(resultat, nom=None):
    """Retourne (niveau, message) ; niveau = succes | erreur | avertissement."""
    decision = resultat.get("decision")
    if decision == "PRESENT":
        return "succes", f"Présence enregistrée : {nom}"
    if decision == "NON_RECONNU":
        return "erreur", "Visage non reconnu. Réessayez ou utilisez la confirmation manuelle."
    if decision == "ANTI_SPOOFING_NON_VALIDE":
        return "erreur", "Photo ou écran suspecté : contrôle refusé."
    if decision == "VIVACITE_NON_VALIDEE":
        return "avertissement", "Mouvement insuffisant : bougez légèrement la tête et recommencez."
    if decision == "VISAGE_NON_EXPLOITABLE":
        detail = DETAIL_STATUT.get(resultat.get("statut"), resultat.get("statut") or "inconnu")
        return "avertissement", f"Visage non exploitable : {detail}."
    return "erreur", f"Résultat inattendu : {decision}"


class SeanceAssiduite:
    """Une séance de contrôle : présences, journal des tentatives, export CSV."""

    def __init__(self, etudiants, dossier_sortie, maintenant=datetime.now):
        self.etudiants = dict(etudiants)                       # {"ID_1": "nom complet"}
        self._id_par_nom = {nom: i for i, nom in self.etudiants.items()}
        self._maintenant = maintenant
        self.debut = maintenant()
        self.presences = {}        # identifiant -> {"date", "heure", "statut"}
        self.journal = []          # toutes les tentatives (réussies ou non)
        dossier = Path(dossier_sortie)
        dossier.mkdir(parents=True, exist_ok=True)
        base = f"{self.debut:%Y-%m-%d_%H%M%S}"
        self.chemin_csv = dossier / f"presences_{base}.csv"
        self.chemin_journal = dossier / f"journal_{base}.csv"

    # ---------- état ----------
    def identifiants_presents(self):
        return [i for i in self.etudiants if i in self.presences]

    def identifiants_absents(self):
        return [i for i in self.etudiants if i not in self.presences]

    # ---------- enregistrement ----------
    def _noter(self, identifiant, statut):
        t = self._maintenant()
        self.presences[identifiant] = {"date": f"{t:%Y-%m-%d}",
                                       "heure": f"{t:%H:%M:%S}", "statut": statut}

    def traiter_resultat(self, resultat):
        """resultat : dict de pipeline.controler_presence().
        Retourne (niveau, message, identifiant_ou_None, nouveau)."""
        identifiant = None
        if resultat.get("decision") == "PRESENT":
            identifiant = self._id_par_nom.get(resultat.get("nom"))
            if identifiant is None:         # nom inconnu de la liste de classe
                resultat = dict(resultat, decision="NON_RECONNU")

        nouveau = False
        if identifiant is not None:
            nouveau = identifiant not in self.presences
            if nouveau:
                self._noter(identifiant, STATUT_PRESENT)
            niveau, message = "succes", (
                f"Présence enregistrée : {resultat['nom']}" if nouveau
                else f"{resultat['nom']} est déjà marqué présent(e).")
        else:
            niveau, message = message_pour(resultat)

        self._journaliser(resultat, identifiant)
        self.sauvegarder()
        return niveau, message, identifiant, nouveau

    def confirmer_manuellement(self, identifiant):
        """Mécanisme de secours : l'enseignant confirme la présence."""
        if identifiant not in self.etudiants:
            raise KeyError(identifiant)
        if identifiant in self.presences:
            return False
        self._noter(identifiant, STATUT_MANUEL)
        self.journal.append(self._ligne_journal("CONFIRMATION_MANUELLE", identifiant, {}))
        self.sauvegarder()
        return True

    def _ligne_journal(self, decision, identifiant, res):
        def f(v, n):
            return "" if v is None else round(float(v), n)
        return {"horodatage": f"{self._maintenant():%Y-%m-%d %H:%M:%S}",
                "decision": decision, "identifiant": identifiant or "",
                "distance": f(res.get("distance"), 4),
                "score_anti_spoofing": f(res.get("score_anti_spoofing"), 3),
                "score_vivacite": f(res.get("score_vivacite"), 3),
                "temps_s": f(res.get("temps"), 2)}

    def _journaliser(self, resultat, identifiant):
        self.journal.append(self._ligne_journal(resultat.get("decision"), identifiant, resultat))

    # ---------- export ----------
    def lignes_csv(self):
        """Présents + absents (date, heure, identifiant, statut)."""
        lignes = []
        fin = self._maintenant()
        for i in self.etudiants:
            p = self.presences.get(i)
            lignes.append(dict(p, identifiant=i) if p else
                          {"date": f"{fin:%Y-%m-%d}", "heure": f"{fin:%H:%M:%S}",
                           "identifiant": i, "statut": STATUT_ABSENT})
        return lignes

    @staticmethod
    def _vers_csv(lignes, colonnes):
        tampon = io.StringIO()
        w = csv.DictWriter(tampon, fieldnames=colonnes, delimiter=";",
                           extrasaction="ignore", lineterminator="\r\n")
        w.writeheader()
        w.writerows(lignes)
        return tampon.getvalue()

    def csv_texte(self):
        return self._vers_csv(self.lignes_csv(), COLONNES_CSV)

    def sauvegarder(self):
        """Sauvegarde automatique (utf-8-sig + ';' : s'ouvre correctement dans Excel FR)."""
        try:
            self.chemin_csv.write_text(self.csv_texte(), encoding="utf-8-sig", newline="")
            self.chemin_journal.write_text(self._vers_csv(self.journal, COLONNES_JOURNAL),
                                           encoding="utf-8-sig", newline="")
            return True
        except PermissionError:         # fichier ouvert dans Excel
            return False


class DeclencheurAuto:
    """Décide QUAND lancer un contrôle quand la caméra reste ouverte (aucune dépendance à OpenCV).

    mettre_a_jour(nb_visages) est appelé à chaque image de la caméra ; il retourne True quand
    il faut lancer le contrôle : un seul visage, stable pendant `images_stables` images, et pas
    pendant la pause qui suit un contrôle. Après une présence validée, il attend que la personne
    s'en aille (`images_sans_visage` images sans visage) avant de se ré-armer."""

    def __init__(self, images_stables=8, pause=3.0, images_sans_visage=15, horloge=time.monotonic):
        self.images_stables = images_stables
        self.pause = pause
        self.images_sans_visage = images_sans_visage
        self.horloge = horloge
        self.arme = True
        self._stables = 0
        self._absents = 0
        self._pas_avant = 0.0

    def mettre_a_jour(self, nb_visages):
        if nb_visages == 0:
            self._stables = 0
            self._absents += 1
            if self._absents >= self.images_sans_visage:
                self.arme = True
            return False
        self._absents = 0
        if nb_visages > 1:                   # un seul visage à la fois
            self._stables = 0
            return False
        self._stables += 1
        if self.arme and self._stables >= self.images_stables and self.horloge() >= self._pas_avant:
            self._stables = 0
            return True
        return False

    def controle_termine(self, reconnu):
        """À appeler après chaque contrôle. reconnu=True : on attend que la personne parte."""
        self._pas_avant = self.horloge() + self.pause
        self._stables = 0
        if reconnu:
            self.arme = False