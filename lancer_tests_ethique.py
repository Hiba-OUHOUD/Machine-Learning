"""Point d'entrée du module Tests & Éthique (sans webcam)."""
import argparse
from tests_ethique import analyse as a

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Évaluation hors ligne du projet de contrôle d’assiduité')
    p.add_argument('--tout',action='store_true',help='exécuter toutes les analyses')
    p.add_argument('--cache',action='store_true',help='analyses de reconnaissance à partir du cache équipe, sans inférence')
    args=p.parse_args()
    if args.tout: a.execute_all()
    elif args.cache:
        for f in [a.verify,a.details,a.all_metrics,a.calibration,a.comparaison,a.erreurs,a.equite,a.graphes,a.bilan]: a.run_action(f)
    else: a.menu()
