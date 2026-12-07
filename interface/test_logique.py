"""Tests sans webcam ni modèles :  python -m unittest interface.test_logique -v"""
import tempfile
import unittest
from datetime import datetime

from interface.logique import SeanceAssiduite

ETU = {"ID_1": "khadiha essouni", "ID_3": "soukaina hamdani", "ID_4": "amine outaleb"}


def seance(dossier):
    return SeanceAssiduite(ETU, dossier, maintenant=lambda: datetime(2026, 12, 7, 9, 30, 5))


def res(decision, nom=None, statut="ok"):
    return {"decision": decision, "nom": nom, "statut": statut, "distance": 0.21,
            "score_anti_spoofing": 0.97, "score_vivacite": 5.1, "temps": 1.4}


class TestSeance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = seance(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_present_enregistre(self):
        niveau, msg, ident, nouveau = self.s.traiter_resultat(res("PRESENT", "amine outaleb"))
        self.assertEqual((niveau, ident, nouveau), ("succes", "ID_4", True))
        self.assertEqual(self.s.identifiants_presents(), ["ID_4"])
        self.assertEqual(self.s.identifiants_absents(), ["ID_1", "ID_3"])

    def test_pas_de_doublon(self):
        self.s.traiter_resultat(res("PRESENT", "amine outaleb"))
        _, msg, _, nouveau = self.s.traiter_resultat(res("PRESENT", "amine outaleb"))
        self.assertFalse(nouveau)
        self.assertIn("déjà", msg)
        self.assertEqual(len(self.s.presences), 1)

    def test_echecs_ne_marquent_personne(self):
        for d in ("NON_RECONNU", "ANTI_SPOOFING_NON_VALIDE", "VIVACITE_NON_VALIDEE"):
            self.s.traiter_resultat(res(d))
        self.s.traiter_resultat(res("VISAGE_NON_EXPLOITABLE", statut="aucun_visage"))
        self.assertEqual(self.s.presences, {})
        self.assertEqual(len(self.s.journal), 4)

    def test_nom_hors_liste_refuse(self):
        niveau, _, ident, _ = self.s.traiter_resultat(res("PRESENT", "inconnu total"))
        self.assertEqual((niveau, ident), ("erreur", None))
        self.assertEqual(self.s.presences, {})

    def test_confirmation_manuelle(self):
        self.assertTrue(self.s.confirmer_manuellement("ID_1"))
        self.assertFalse(self.s.confirmer_manuellement("ID_1"))
        self.assertEqual(self.s.presences["ID_1"]["statut"], "PRESENT_MANUEL")
        with self.assertRaises(KeyError):
            self.s.confirmer_manuellement("ID_99")

    def test_csv_format_cahier_des_charges(self):
        self.s.traiter_resultat(res("PRESENT", "amine outaleb"))
        self.s.confirmer_manuellement("ID_1")
        lignes = self.s.csv_texte().strip().split("\r\n")
        self.assertEqual(lignes[0], "date;heure;identifiant;statut")
        self.assertIn("2026-12-07;09:30:05;ID_4;PRESENT", lignes)
        self.assertIn("2026-12-07;09:30:05;ID_1;PRESENT_MANUEL", lignes)
        self.assertIn("2026-12-07;09:30:05;ID_3;ABSENT", lignes)
        self.assertEqual(len(lignes), 4)

    def test_sauvegarde_automatique_sans_noms(self):
        self.s.traiter_resultat(res("PRESENT", "amine outaleb"))
        contenu = self.s.chemin_csv.read_text(encoding="utf-8-sig")
        self.assertIn("ID_4;PRESENT", contenu)
        self.assertNotIn("amine", contenu)                 # pseudonymes seulement
        self.assertNotIn("amine", self.s.chemin_journal.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
