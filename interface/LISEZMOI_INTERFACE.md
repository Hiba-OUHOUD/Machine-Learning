# Interface – Contrôle d'assiduité (partie Ingénieur interface)

Dossier **autonome** : il s'ajoute au projet sans modifier aucun fichier existant.

## Installation
1. Copier le dossier `interface/` à la racine du projet (là où se trouvent `pipeline.py`, `reconnaissance.py`, `bibliotheque_embeddings.npy`…).
   ```
   Machine-Learning/
   ├── pipeline.py, reconnaissance.py, ...   (inchangés)
   └── interface/                            (nouveau)
   ```
2. Dans le même environnement Python 3.11 que le projet :
   ```
   pip install -r interface/requirements_interface.txt
   pip check
   ```
3. Lancer (depuis la racine du projet) :
   ```
   streamlit run interface/app.py
   ```

## Utilisation
1. **Démarrer le contrôle** → ouvre la séance.
2. **Contrôler un étudiant** → aperçu caméra, capture de 3 images, puis anti-spoofing → vivacité → reconnaissance (`pipeline.controler_presence`).
3. Les listes Présents / Absents se mettent à jour ; un étudiant déjà présent n'est pas compté deux fois.
4. **Confirmation manuelle** : secours de l'enseignant (case à cocher obligatoire), statut `PRESENT_MANUEL`.
5. **Export CSV** : bouton de téléchargement + sauvegarde automatique dans `interface/sorties/`.

## Fichiers
- `app.py` : écran Streamlit (aucune logique métier).
- `logique.py` : séance, doublons, secours, CSV (testable sans webcam).
- `test_logique.py` : `python -m unittest interface.test_logique -v` (depuis la racine du projet).

## CSV produits (`interface/sorties/`)
- `presences_<date>.csv` : `date;heure;identifiant;statut` (PRESENT / PRESENT_MANUEL / ABSENT). Séparateur `;`, s'ouvre directement dans Excel.
- `journal_<date>.csv` : toutes les tentatives (décision, distance, scores, temps) pour les tests et le rapport.

## Données sensibles
Les CSV contiennent uniquement les identifiants (ID_x), pas les noms. Ne pas les pousser sur un dépôt public : ajouter `interface/sorties/` à **votre** `.gitignore` (je n'ai pas touché celui du projet).
