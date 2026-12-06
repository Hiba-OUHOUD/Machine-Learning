import unittest
from tests_ethique import analyse as a


def row(group,real,candidate,d):
    return dict(groupe=group,id_reel=real,candidat=candidate,distance=d,statut_detection='ok' if d is not None else 'aucun_visage',temps_s=None,source='synthétique',capture=1)

class Tests(unittest.TestCase):
    def setUp(self):
        self.r=[row('inscrit','A','A',.2),row('inscrit','B','A',.2),row('inscrit','B','B',.33),row('inscrit','A',None,None),row('imposteur','X','A',.2),row('imposteur','Y','B',.7)]
    def test_seuil_strict(self): self.assertEqual(a.decide(self.r[2],.33)['prediction'],a.UNKNOWN)
    def test_echec_detection(self): self.assertEqual(a.decide(self.r[3],.33)['resultat'],'FAUX_REJET')
    def test_metriques(self):
        m=a.metrics(self.r,.33); self.assertEqual(m['FAR_interne_pct'],25); self.assertEqual(m['FAR_externe_pct'],50); self.assertEqual(m['FRR_pct'],50); self.assertEqual(m['FNIR_pct'],75); self.assertAlmostEqual(m['Accuracy_globale_pct'],100/3)
    def test_precision(self):
        m=a.metrics(self.r,.33); self.assertAlmostEqual(m['Precision_ID_pct'],100/3); self.assertEqual(m['Recall_ID_pct'],25); self.assertAlmostEqual(m['F1_ID_pct'],200/7)
    def test_roc_parfaite(self):
        r=[row('inscrit','A','A',.1),row('imposteur','X','A',.7)]; _,auc,eer,n=a.roc(r); self.assertAlmostEqual(auc,1); self.assertAlmostEqual(eer,0); self.assertEqual(n,2)
    def test_auc_egalite(self):
        _,auc,eer,_=a.roc([row('inscrit','A','A',.3),row('imposteur','X','A',.3)]); self.assertAlmostEqual(auc,.5); self.assertAlmostEqual(eer,.5)
    def test_securite(self):
        m=a.binary_summary([dict(categorie='REAL',accepte=True,statut='ok'),dict(categorie='REAL',accepte=False,statut='aucun_visage'),dict(categorie='FAKE',accepte=True,statut='ok'),dict(categorie='FAKE',accepte=False,statut='aucun_visage')],'test'); self.assertEqual(m['taux_blocage_pct'],50); self.assertEqual(m['APCER_sur_exploitables_pct'],100); self.assertEqual(m['BPCER_sur_exploitables_pct'],0); self.assertEqual(m['FAKE_non_exploitables'],1)
    def test_intervalle(self):
        lo,hi=a.wilson(0,30); self.assertAlmostEqual(lo,0); self.assertGreater(hi,5)
    def test_donnees_fournies(self):
        r=a.scores(); m=a.metrics(r,.33); self.assertEqual((len(r),m['n_inscrits'],m['n_imposteurs']),(130,100,30)); self.assertEqual((m['corrects_inscrits'],m['fausses_acceptations'],m['rejets_inscrits']),(98,0,2)); self.assertAlmostEqual(m['Accuracy_globale_pct'],128/130*100); self.assertEqual(len(a.SEUILS),51)

if __name__=='__main__': unittest.main()
