from pathlib import Path
import ast, csv, hashlib, json, math, os, platform, statistics, time, webbrowser, sys, shutil
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'resultats_tests_ethique'
GRAPH = OUT / 'graphiques'
EXT = {'.jpg','.jpeg','.png','.bmp'}
UNKNOWN = 'INCONNU'
SEUILS = [i/100 for i in range(30,81)]


def constant(file, name):
    for node in ast.parse((ROOT/file).read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return float(ast.literal_eval(node.value))
    raise ValueError(f'{name} absent de {file}')


def seuil(): return constant('reconnaissance.py','SEUIL_DEFAUT')

def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT) if folder.is_dir() else []

def groupes(folder):
    return [(d.name,p) for d in sorted(folder.iterdir()) if d.is_dir() for p in images(d)] if folder.is_dir() else []

def groupes_reco():
    return [('inscrit',ROOT/'dataset/test','test_embeddings.npz'),('imposteur',ROOT/'dataset/imposteurs','imposteurs_embeddings.npz')]

def sequences(cat):
    return sorted(p for p in (ROOT/'dataset/vivacite'/cat).rglob('seq_*') if p.is_dir())

def galerie():
    g=np.load(ROOT/'bibliotheque_embeddings.npy',allow_pickle=False)
    ids=np.load(ROOT/'bibliotheque_ids.npy',allow_pickle=False).astype(str)
    if g.ndim!=2 or g.shape[1]!=512 or ids.shape!=(len(g),) or not len(g) or len(set(ids))!=len(ids) or not np.isfinite(g).all() or np.any(np.linalg.norm(g,axis=1)==0):
        raise ValueError('Bibliothèque incohérente.')
    return g.astype(np.float32),ids

def hfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def signature(kind):
    if kind=='reco':
        paths=[ROOT/n for n in ['detection.py','embedding.py','reconnaissance.py','bibliotheque_embeddings.npy','bibliotheque_ids.npy','test_embeddings.npz','imposteurs_embeddings.npz']]
        paths += [p for _,d,_ in groupes_reco() for _,p in groupes(d)]
    elif kind=='vivacite':
        paths=[ROOT/n for n in ['detection.py','vivacite.py']]+[p for c in ['vivant','ecran'] for s in sequences(c) for p in images(s)]
    else:
        paths=[ROOT/n for n in ['detection.py','anti_spoofing.py','modeles/MiniFASNetV2.pth','models/face-anti-spoofing-main/models/fastnet.py']]+[p for c in ['REAL','FAKE'] for p in images(ROOT/'dataset_anti_spoofing'/c)]
    return hashlib.sha256('\n'.join(f'{p.relative_to(ROOT).as_posix()}:{hfile(p) if p.is_file() else "ABSENT"}' for p in sorted(paths)).encode()).hexdigest()

def write_csv(name, rows, fields=None, display=True):
    OUT.mkdir(parents=True,exist_ok=True); path=OUT/name
    fields=fields or (list(rows[0]) if rows else ['information'])
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',delimiter=';'); w.writeheader(); w.writerows(rows)
    while True:
        try:
            temp.replace(path); break
        except PermissionError:
            print(f'Fichier verrouillé : {path.name}. Fermez-le dans Excel avant de sauvegarder.')
            print(f'Les données calculées sont conservées dans {temp.name}.')
            if not sys.stdin.isatty() or input('Entrée = réessayer sans recalculer ; q = annuler : ').strip().lower()=='q':
                raise
    if display: show_rows(rows,fields); print('Sauvegardé :',path.relative_to(ROOT))
    return rows

def show_rows(rows, fields=None):
    if not rows: print('(aucune ligne)'); return
    fields=fields or list(rows[0])
    def fmt(v):
        if v is None or v=='': return 'N/D'
        if isinstance(v,(float,np.floating)): return f'{v:.6g}'
        return str(v)
    vals=[[fmt(r.get(k,'')) for k in fields] for r in rows]
    widths=[max(len(k),*(len(v[i]) for v in vals)) for i,k in enumerate(fields)]
    print(' | '.join(k.ljust(w) for k,w in zip(fields,widths)))
    print('-+-'.join('-'*w for w in widths))
    for v in vals: print(' | '.join(s.ljust(w) for s,w in zip(v,widths)))

LABELS={
 'seuil':'Seuil', 'n_inscrits':'Captures des inscrits','n_imposteurs':'Captures des imposteurs',
 'corrects_inscrits':'Identifications correctes','rejets_inscrits':'Faux rejets','erreurs_identite':'Mauvaises identifications','fausses_acceptations':'Fausses acceptations','rejets_corrects':'Rejets corrects',
 'FAR_interne_pct':'FAR interne','FAR_externe_pct':'FAR externe','FRR_pct':'FRR','FNIR_pct':'FNIR','Accuracy_inscrits_pct':'Accuracy inscrits','Accuracy_globale_pct':'Accuracy globale','Precision_ID_pct':'Précision ID','Recall_ID_pct':'Rappel ID','F1_ID_pct':'F1-score ID','echec_detection_pct':'Échec de détection','AUC_presence':'AUC (présence)','EER_presence_pct':'EER (présence)','n_scores_ROC':'Scores ROC',
 'n_REAL':'Tentatives réelles','n_FAKE':'Tentatives FAKE','REAL_acceptes':'Réelles acceptées','REAL_rejetes':'Réelles rejetées','FAKE_acceptes':'FAKE acceptées','FAKE_bloques':'FAKE bloquées','Accuracy_operationnelle_pct':'Accuracy opérationnelle','Precision_REAL_pct':'Précision REAL','Recall_REAL_pct':'Rappel REAL','F1_REAL_pct':'F1-score REAL','taux_blocage_pct':'Taux de blocage','APCER_sur_exploitables_pct':'APCER (exploitables)','BPCER_sur_exploitables_pct':'BPCER (exploitables)','REAL_non_exploitables':'REAL non exploitables','FAKE_non_exploitables':'FAKE non exploitables','taux_rejet_REAL_operationnel_pct':'Taux de rejet REAL opérationnel'}
DEFINITIONS={
 'FAR_interne_pct':'Inscrits acceptés sous une mauvaise identité.', 'FAR_externe_pct':'Imposteurs acceptés par erreur.', 'FRR_pct':'Inscrits rejetés.', 'FNIR_pct':'Inscrits rejetés ou mal identifiés.', 'Accuracy_inscrits_pct':'Inscrits correctement identifiés.', 'Accuracy_globale_pct':'Décisions correctes sur toutes les tentatives.', 'Precision_ID_pct':'Identités correctes parmi les identités acceptées.', 'Recall_ID_pct':'Inscrits correctement identifiés parmi les inscrits testés.', 'F1_ID_pct':'Moyenne harmonique précision / rappel.', 'echec_detection_pct':'Tentatives sans score exploitable.', 'AUC_presence':'Séparation inscrits / inconnus (scores valides).', 'EER_presence_pct':'Point approximatif où FPR = FNR (présence).'}

def format_value(k,v):
    if v is None: return 'N/D'
    if k.endswith('_pct'): return f'{v:.2f} %'
    if k=='seuil': return f'{v:.2f}'
    if k=='AUC_presence': return f'{v:.4f}'
    return str(v)

def show_metrics(m,keys=None,definitions=False):
    keys=list(m) if keys is None else keys
    show_rows([{'Indicateur':LABELS.get(k,k),'Valeur':format_value(k,m[k])} for k in keys])
    if definitions:
        print('\nDéfinitions :')
        for k in keys:
            if k in DEFINITIONS: print(f'- {LABELS[k]} : {DEFINITIONS[k]}')

def show_details(rows):
    show_rows([{'Groupe':r['groupe'],'ID réel':r['id_reel'],'N°':r['capture'],'Candidat':r['candidat'],'Distance':f"{r['distance']:.4f}" if r['distance'] is not None else 'N/D','Prédiction':r['prediction'],'Résultat':r['resultat']} for r in rows])
    if rows: print(f"Seuil : {rows[0]['seuil']:.2f} | Source : {rows[0]['source']}")
    print('Toutes les colonnes, y compris les temps et le statut de détection, sont dans le CSV.')

def conformity(m):
    res=[]
    for k,target,op in [('FAR_interne_pct',5,'<'),('FAR_externe_pct',5,'<'),('FRR_pct',5,'<'),('Accuracy_inscrits_pct',90,'>='),('Accuracy_globale_pct',90,'>=')]:
        v=m[k]; good=(v<target if op=='<' else v>=target) if v is not None else None
        res.append({'Critère':LABELS[k],'Résultat':format_value(k,v),'Objectif':f'{op} {target} %','Statut':'ATTEINT' if good else 'NON ATTEINT' if good is not None else 'N/D'})
    return res

def wait_q():
    while True:
        try:
            if input('\nAppuyez sur Q puis Entrée pour revenir au menu : ').strip().lower()=='q': return
        except (EOFError,KeyboardInterrupt): return

def write_text(name,text):
    OUT.mkdir(exist_ok=True); (OUT/name).write_text(text+'\n',encoding='utf-8'); print(text); print('Sauvegardé :',name)

def load_json(name):
    try: return json.loads((OUT/name).read_text(encoding='utf-8'))
    except (FileNotFoundError,ValueError): return None

def save_json(name,obj):
    OUT.mkdir(exist_ok=True); p=OUT/name; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf-8'); tmp.replace(p)

def verify():
    g,ids=galerie(); ins=groupes(ROOT/'dataset/inscription'); tests=groupes(ROOT/'dataset/test'); imp=groupes(ROOT/'dataset/imposteurs'); a={i for i,_ in tests}; b={i for i,_ in imp}; notes=[]
    if a!=set(ids): notes.append('IDs de test différents de la bibliothèque.')
    if b&set(ids): notes.append('Des identifiants imposteurs existent dans la bibliothèque.')
    if not tests or not imp: notes.append('Groupe de test manquant.')
    hashes={hfile(p) for _,p in ins}; overlap=sum(hfile(p) in hashes for _,p in tests)
    if overlap: notes.append(f'{overlap} image(s) de test identique(s) octet par octet à une image d’inscription.')
    else: notes.append('Aucun doublon exact inscription/test détecté.')
    for _,folder,cache in groupes_reco():
        try:
            with np.load(ROOT/cache,allow_pickle=False) as d:
                if d['embs'].shape!=(len(groupes(folder)),512) or list(d['noms'].astype(str))!=[i for i,_ in groupes(folder)]: notes.append(f'{cache} : incohérence ordre/effectif.')
        except Exception: notes.append(f'{cache} : indisponible ou invalide.')
    v={c:sequences(c) for c in ['vivant','ecran']}
    incomplete=sum(not all((s/f'frame_{i}.jpg').is_file() for i in range(3)) for ss in v.values() for s in ss)
    if incomplete: notes.append(f'{incomplete} séquence(s) incomplète(s).')
    text='=== VERIFICATION DES DATASETS ===\n'+f'Bibliothèque : {len(ids)} inscrits, {g.shape[1]} valeurs par embedding\nSeuil actuel : {seuil():.2f}\nInscription : {len(ins)} photos\nTest : {len(tests)} photos / {len(a)} inscrits\nImposteurs : {len(imp)} photos / {len(b)} personnes\nVivacité réelle : {len(v["vivant"])} séquences\nVivacité écran : {len(v["ecran"])} séquences\nAnti-spoofing REAL : {len(images(ROOT/"dataset_anti_spoofing/REAL"))}\nAnti-spoofing FAKE : {len(images(ROOT/"dataset_anti_spoofing/FAKE"))}\n'+'\n'.join('- '+n for n in notes)
    def effectifs(pairs):
        c=Counter(i for i,_ in pairs); v=sorted(set(c.values()))
        return ', '.join(map(str,v)) if v else 'N/D'
    extra=[f'Total des captures de reconnaissance : {len(tests)+len(imp)}',f'Captures par inscrit : {effectifs(tests)}',f'Captures par imposteur : {effectifs(imp)}',f'Images par séquence de vivacité : {", ".join(map(str,sorted({len(images(x)) for ss in v.values() for x in ss}))) or "N/D"}']
    text=text.replace('\n- ', '\n'+'\n'.join(extra)+'\n- ',1) if notes else text+'\n'+'\n'.join(extra)
    write_text('verification_datasets.txt',text)

def scores(recalculer=False):
    sig=signature('reco'); old=load_json('_scores_reco.json')
    if not recalculer and old and old.get('signature')==sig: return old['rows']
    g,ids=galerie(); gn=g/np.linalg.norm(g,axis=1,keepdims=True)
    # Cache d'origine seulement si fichiers inchangés depuis l'archive fournie.
    baseline=json.loads((ROOT/'tests_ethique/manifest_reference.json').read_text())
    from_cache=not recalculer and sig==baseline['reco']
    if not from_cache:
        from detection import detecter_visage
        from embedding import calculer_embedding
        from PIL import Image,ImageOps
        import torch
        print('Inférence locale MTCNN + FaceNet; pas de webcam.')
    rows=[]
    for typ,folder,cache in groupes_reco():
        pairs=groupes(folder)
        if not pairs: raise ValueError(f'Données absentes : {folder.name}')
        if typ=='inscrit' and any(i not in ids for i,_ in pairs): raise ValueError('ID inscrit absent de la bibliothèque.')
        if typ=='imposteur' and any(i in ids for i,_ in pairs): raise ValueError('ID imposteur présent dans la bibliothèque.')
        if from_cache:
            with np.load(ROOT/cache,allow_pickle=False) as d:
                emb=d['embs'].copy(); names=list(d['noms'].astype(str))
            if emb.shape!=(len(pairs),512) or names!=[i for i,_ in pairs]: raise ValueError('Cache incompatible; relancer option 2 en mode recalcul.')
        counters=Counter()
        for j,(real,p) in enumerate(pairs):
            counters[real]+=1; elapsed=None; status='ok'; src='cache équipe (ordre trié présumé)' if from_cache else 'inférence locale'
            if from_cache:
                e=emb[j]
                if not np.isfinite(e).all(): status='echec_cache_non_documente'; e=None
            else:
                with Image.open(p) as im: img=ImageOps.exif_transpose(im).convert('RGB')
                if torch.cuda.is_available(): torch.cuda.synchronize()
                start=time.perf_counter(); v,status=detecter_visage(img); e=calculer_embedding(v) if v is not None else None
                if e is not None:
                    e=np.asarray(e,dtype=np.float32)
                    if e.shape!=(512,) or not np.isfinite(e).all() or np.linalg.norm(e)==0: raise ValueError('Embedding invalide en inférence.')
                    ds=1-np.clip(gn@(e/np.linalg.norm(e)), -1,1)
                if torch.cuda.is_available(): torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
            best=None; dmin=None
            if e is not None:
                e=np.asarray(e,dtype=np.float32)
                if np.linalg.norm(e)==0: raise ValueError('Embedding nul.')
                ds=1-np.clip(gn@(e/np.linalg.norm(e)), -1,1); idx=int(np.argmin(ds)); best=str(ids[idx]); dmin=float(ds[idx])
            rows.append(dict(groupe=typ,id_reel=real,capture=counters[real],candidat=best,distance=dmin,statut_detection=status,temps_s=elapsed,source=src))
            if not from_cache and ((j+1)%10==0 or j+1==len(pairs)): print(f'{typ}: {j+1}/{len(pairs)}')
    save_json('_scores_reco.json',dict(signature=sig,rows=rows)); return rows

def decide(r,t):
    accept=r['distance'] is not None and r['distance']<t
    pred=r['candidat'] if accept else UNKNOWN
    if r['groupe']=='inscrit': result='CORRECT' if pred==r['id_reel'] else 'FAUX_REJET' if not accept else 'MAUVAISE_IDENTIFICATION'
    else: result='FAUSSE_ACCEPTATION' if accept else 'CORRECT'
    return dict(r,seuil=t,prediction=pred,resultat=result)

def details(recalculer=False,display=True):
    rows=[decide(r,seuil()) for r in scores(recalculer)]
    write_csv('details_captures.csv',rows,display=False)
    if display: show_details(rows); print('Sauvegardé :',OUT.relative_to(ROOT)/'details_captures.csv')
    return rows

def rate(a,b): return a/b if b else None

def pct(x): return x*100 if x is not None else None

def wilson(k,n):
    if not n:return (None,None)
    z=1.95996398454; p=k/n; den=1+z*z/n; mid=(p+z*z/(2*n))/den; delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (max(0,mid-delta)*100,min(1,mid+delta)*100)

def metrics(rows,t):
    d=[decide(r,t) for r in rows]; i=[r for r in d if r['groupe']=='inscrit']; x=[r for r in d if r['groupe']=='imposteur']; ni,nx=len(i),len(x)
    tp=sum(r['resultat']=='CORRECT' for r in i); fr=sum(r['resultat']=='FAUX_REJET' for r in i); wrong=ni-tp-fr; fa=sum(r['resultat']=='FAUSSE_ACCEPTATION' for r in x); tn=nx-fa
    pr=rate(tp,tp+wrong+fa); rec=rate(tp,ni); f1=rate(2*tp,2*tp+wrong+fa+ni-tp)
    return dict(seuil=t,n_inscrits=ni,n_imposteurs=nx,corrects_inscrits=tp,rejets_inscrits=fr,erreurs_identite=wrong,fausses_acceptations=fa,rejets_corrects=tn,FAR_interne_pct=pct(rate(wrong,ni)),FAR_externe_pct=pct(rate(fa,nx)),FRR_pct=pct(rate(fr,ni)),FNIR_pct=pct(rate(fr+wrong,ni)),Accuracy_inscrits_pct=pct(rec),Accuracy_globale_pct=pct(rate(tp+tn,ni+nx)),Precision_ID_pct=pct(pr),Recall_ID_pct=pct(rec),F1_ID_pct=pct(f1),echec_detection_pct=pct(rate(sum(r['distance'] is None for r in d),len(d))))

def roc(rows):
    # ROC binaire de présence en galerie, sur scores exploitables uniquement.
    valid=[r for r in rows if r['distance'] is not None]; pos=[r['distance'] for r in valid if r['groupe']=='inscrit']; neg=[r['distance'] for r in valid if r['groupe']=='imposteur']
    if not pos or not neg:return [],None,None,len(valid)
    thresholds=[-1.0]+[math.nextafter(x,math.inf) for x in sorted(set(pos+neg))]+[3.0]
    pts=[dict(seuil=t,FPR=sum(x<t for x in neg)/len(neg),TPR=sum(x<t for x in pos)/len(pos)) for t in thresholds]
    auc=sum((b['FPR']-a['FPR'])*(a['TPR']+b['TPR'])/2 for a,b in zip(pts,pts[1:])); eer=None
    for a,b in zip(pts,pts[1:]):
        da=a['FPR']-(1-a['TPR']); db=b['FPR']-(1-b['TPR'])
        if da<=0<=db:
            w=0 if db==da else -da/(db-da); eer=a['FPR']+w*(b['FPR']-a['FPR']); break
    return pts,auc,eer,len(valid)

def all_metrics():
    r=scores(); m=metrics(r,seuil()); pts,auc,eer,n=roc(r); m.update(AUC_presence=auc,EER_presence_pct=pct(eer),n_scores_ROC=n)
    write_csv('metriques_completes.csv',[{'metrique':k,'valeur':v} for k,v in m.items()],display=False)
    print('=== EFFECTIFS ET DECISIONS ==='); show_metrics(m,list(m)[:8]); print('\n=== METRIQUES ==='); show_metrics(m,list(m)[8:],True); print('Sauvegardé : metriques_completes.csv'); intervals=[]
    for label,k,n in [('FAR externe',m['fausses_acceptations'],m['n_imposteurs']),('FRR',m['rejets_inscrits'],m['n_inscrits']),('FNIR',m['rejets_inscrits']+m['erreurs_identite'],m['n_inscrits']),('Accuracy globale',m['corrects_inscrits']+m['rejets_corrects'],len(r))]:
        lo,hi=wilson(k,n); intervals.append(dict(metrique=label,n=n,evenements=k,IC95_bas_pct=lo,IC95_haut_pct=hi))
    write_csv('incertitude_statistique.csv',intervals,display=False); write_csv('roc_points.csv',pts,display=False)
    print('\n=== INCERTITUDE STATISTIQUE (IC 95 %) ==='); show_rows([{'Métrique':x['metrique'],'Tests':x['n'],'Événements':x['evenements'],'Borne basse':format_value('x_pct',x['IC95_bas_pct']),'Borne haute':format_value('x_pct',x['IC95_haut_pct'])} for x in intervals]); print('Sauvegardé : incertitude_statistique.csv')
    print('\n=== OBJECTIFS ==='); show_rows(conformity(m)); print('Conclusion : objectifs observés sur les données de calibration, pas sur une validation indépendante.')
    print('IC Wilson indicatifs par tentative; les captures d’une même personne sont corrélées. AUC/EER de présence en galerie, pas de vérification 1:1.')
    return m

def calibration():
    rows=scores(); ms=[metrics(rows,t) for t in SEUILS]; ok=[m for m in ms if max(m['FAR_interne_pct'],m['FAR_externe_pct'],m['FRR_pct'])<5]
    if ok:
        best=max(m['Accuracy_inscrits_pct'] for m in ok); plateau=[m for m in ok if m['Accuracy_inscrits_pct']==best]; chosen=plateau[len(plateau)//2]; rule='Règle équipe : FAR interne/externe et FRR <5%, meilleure accuracy inscrits, milieu des meilleurs seuils.'
    else:
        chosen=min(ms,key=lambda m:m['FAR_interne_pct']+m['FAR_externe_pct']+m['FRR_pct']); rule='Aucun seuil conforme; minimisation de la somme des trois erreurs.'
    write_csv('calibration.csv',ms,display=False)
    show_rows([{'Seuil':f"{m['seuil']:.2f}", **{LABELS[k]:format_value(k,m[k]) for k in ['FAR_interne_pct','FAR_externe_pct','FRR_pct','Accuracy_inscrits_pct','Accuracy_globale_pct']}} for m in ms]); print('Sauvegardé : calibration.csv (toutes les métriques)')
    orig=ROOT/'resultats/metriques.csv'; delta=[]
    if orig.exists():
        with orig.open(encoding='utf-8-sig') as f:
            for o in csv.DictReader(f):
                m=next((a for a in ms if abs(a['seuil']-float(o['seuil']))<1e-6),None)
                if m:
                    for a,b in [('precision','Accuracy_inscrits_pct'),('FAR','FAR_interne_pct'),('FRR','FRR_pct'),('FAR_imposteurs','FAR_externe_pct')]:
                        if a in o: delta.append(dict(seuil=m['seuil'],metrique=b,origine_pct=100*float(o[a]),recalcul_pct=m[b],ecart_points=m[b]-100*float(o[a])))
        write_csv('verification_calibration_equipe.csv',delta,display=False)
    diff=max((abs(d['ecart_points']) for d in delta),default=None)
    txt=f'{rule}\nSeuil recommandé sur ces données : {chosen["seuil"]:.2f}\nSeuil implémenté : {seuil():.2f}\n'+('Ecart maximal avec le CSV équipe : '+f'{diff:.4f} point(s) (arrondis possibles).\n' if diff is not None else '')+'Validation indépendante nécessaire. Aucun changement automatique du code.'
    write_text('recommandation_seuil.txt',txt); return ms,chosen

def comparaison():
    r=scores(); a,b=metrics(r,.50),metrics(r,.33); keys=[k for k in a if k.endswith('_pct')]; rows=[dict(metrique=k,seuil_050=a[k],seuil_033=b[k],variation_points=b[k]-a[k] if a[k] is not None and b[k] is not None else None) for k in keys]
    write_csv('comparaison_seuils.csv',rows,display=False); show_rows([{'Métrique':LABELS.get(x['metrique'],x['metrique']),'0.50':format_value('x_pct',x['seuil_050']),'0.33':format_value('x_pct',x['seuil_033']),'Écart (points)':f"{x['variation_points']:+.2f}" if x['variation_points'] is not None else 'N/D'} for x in rows]); print('Sauvegardé : comparaison_seuils.csv'); return rows

def erreurs():
    d=[decide(r,seuil()) for r in scores()]; rows=[r for r in d if r['resultat']!='CORRECT' or r['distance'] is None]; print('Types d’erreur :',dict(Counter(r['resultat'] for r in d))); print('Un rejet peut être dû à la distance ou à une détection non exploitable; les causes visuelles ne sont pas inférées.'); write_csv('analyse_erreurs.csv',rows,fields=list(d[0]),display=False); show_details(rows); print('Sauvegardé : analyse_erreurs.csv'); return rows

def rapidite(force=False):
    r=scores(force); vals=[x['temps_s'] for x in r if x['temps_s'] is not None]
    if not vals:
        print('Le cache équipe ne contient pas les temps. Nouvelle inférence sur les photos existantes nécessaire (aucune nouvelle capture).'); r=scores(True); vals=[x['temps_s'] for x in r if x['temps_s'] is not None]; details(display=False)
    if not vals: raise ValueError('Aucun temps mesurable.')
    m=dict(n=len(vals),min_s=min(vals),moyenne_s=statistics.mean(vals),max_s=max(vals),mediane_s=statistics.median(vals),p95_s=float(np.percentile(vals,95)),moins_2s_pct=100*sum(v<2 for v in vals)/len(vals),machine=platform.machine(),processeur=platform.processor() or platform.machine(),perimetre='détection + embedding + comparaison, hors webcam et contrôles vivacité/anti-spoofing')
    write_csv('rapidite.csv',[m],display=False)
    labels={'n':'Nombre de photos','min_s':'Temps minimal','moyenne_s':'Temps moyen','max_s':'Temps maximal','mediane_s':'Temps médian','p95_s':'95e percentile','moins_2s_pct':'Traitements en moins de 2 s'}
    show_rows([{'Indicateur':v,'Valeur':f'{m[k]:.3f} s' if k.endswith('_s') else format_value(k,m[k])} for k,v in labels.items()]); print('Périmètre : '+m['perimetre']); print('Objectif de 2 s pour le traitement : '+('ATTEINT (toutes les photos)' if m['moins_2s_pct']==100 else 'NON ATTEINT pour toutes les photos')); print('Sauvegardé : rapidite.csv'); return m

def binary_summary(rows,kind):
    real=[r for r in rows if r['categorie']=='REAL']; fake=[r for r in rows if r['categorie']=='FAKE']; nr,nf=len(real),len(fake)
    if not nr or not nf: raise ValueError('Il faut les deux catégories.')
    tp=sum(r['accepte'] for r in real); fp=sum(r['accepte'] for r in fake); fn=nr-tp; tn=nf-fp
    vr=[r for r in real if r['statut']=='ok']; vf=[r for r in fake if r['statut']=='ok']; vfp=sum(r['accepte'] for r in vf); vfn=sum(not r['accepte'] for r in vr)
    return dict(module=kind,n_REAL=nr,n_FAKE=nf,REAL_acceptes=tp,REAL_rejetes=fn,FAKE_acceptes=fp,FAKE_bloques=tn,Accuracy_operationnelle_pct=pct(rate(tp+tn,nr+nf)),Precision_REAL_pct=pct(rate(tp,tp+fp)),Recall_REAL_pct=pct(rate(tp,nr)),F1_REAL_pct=pct(rate(2*tp,2*tp+fp+fn)),taux_blocage_pct=pct(rate(tn,nf)),APCER_sur_exploitables_pct=pct(rate(vfp,len(vf))),BPCER_sur_exploitables_pct=pct(rate(vfn,len(vr))),REAL_non_exploitables=nr-len(vr),FAKE_non_exploitables=nf-len(vf),taux_rejet_REAL_operationnel_pct=pct(rate(fn,nr)))

def security(kind,force=False):
    sig=signature(kind); cache=load_json('_'+kind+'.json')
    if cache and cache.get('signature')==sig and not force: rows=cache['rows']
    else:
        from PIL import Image,ImageOps
        def read(p):
            with Image.open(p) as im:return ImageOps.exif_transpose(im).convert('RGB')
        rows=[]
        if kind=='vivacite':
            from vivacite import verifier_vivacite,SEUIL_VIVACITE
            for cat in ['vivant','ecran']:
                for j,s in enumerate(sequences(cat),1):
                    paths=[s/f'frame_{i}.jpg' for i in range(3)]
                    if not all(p.is_file() for p in paths): accepted,score,status=False,None,'sequence_incomplete'
                    else: accepted,score,status=verifier_vivacite([read(p) for p in paths]); score=float(score)
                    rows.append(dict(categorie='REAL' if cat=='vivant' else 'FAKE',tentative=j,accepte=bool(accepted and status=='ok'),score=score,statut=status,seuil=SEUIL_VIVACITE))
                    if j%10==0: print(cat,j)
        else:
            from detection import mtcnn
            from anti_spoofing import verifier_visage,SEUIL_CONFIANCE,charger_modele
            import cv2
            charger_modele()
            for cat in ['REAL','FAKE']:
                for j,p in enumerate(images(ROOT/'dataset_anti_spoofing'/cat),1):
                    im=read(p); boxes,_=mtcnn.detect(im); score=None; accepted=False; label=None
                    if boxes is None or len(boxes)==0: status='aucun_visage'
                    elif len(boxes)!=1: status='plusieurs_visages'
                    else:
                        d=verifier_visage(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR),boxes[0]); accepted=bool(d['vivant']); score=float(d['confiance']); label=d['classe_modele']; status='ok'
                    rows.append(dict(categorie=cat,tentative=j,accepte=accepted,score=score,classe_modele=label,statut=status,seuil=SEUIL_CONFIANCE))
                    if j%10==0: print(cat,j)
        if not rows: raise ValueError(f'Données absentes : {kind}')
        save_json('_'+kind+'.json',dict(signature=sig,rows=rows))
    m=binary_summary(rows,kind); write_csv(kind+'_details.csv',rows,display=False); write_csv(kind+'.csv',[{'metrique':k,'valeur':v} for k,v in m.items()],display=False)
    print('=== BILAN '+kind.upper()+' ==='); show_metrics(m); print('\nErreurs et non-exploitables :'); show_rows([{'Catégorie':r['categorie'],'Tentative':r['tentative'],'Acceptée':r['accepte'],'Score':r['score'],'Statut':r['statut']} for r in rows if r['statut']!='ok' or r['accepte']!=(r['categorie']=='REAL')]); print(f"Conclusion : {m['FAKE_bloques']}/{m['n_FAKE']} attaques bloquées ; {m['REAL_acceptes']}/{m['n_REAL']} tentatives réelles acceptées."); print('APCER/BPCER : présentations exploitables uniquement.'); print(f'Sauvegardé : {kind}.csv et {kind}_details.csv'); return m

def equite():
    d=[decide(r,seuil()) for r in scores()]; out=[]
    for typ in ['inscrit','imposteur']:
        for i in sorted({r['id_reel'] for r in d if r['groupe']==typ}):
            a=[r for r in d if r['id_reel']==i and r['groupe']==typ]; correct=sum(r['resultat']=='CORRECT' for r in a); out.append(dict(groupe=typ,participant=i,n=len(a),correctes=correct,taux_correct_pct=pct(rate(correct,len(a))),erreurs=len(a)-correct))
    write_csv('equite.csv',out,display=False); show_rows([{'Groupe':r['groupe'],'Participant':r['participant'],'Tests':r['n'],'Corrects':r['correctes'],'Taux correct':format_value('x_pct',r['taux_correct_pct']),'Erreurs':r['erreurs']} for r in out]); print('Sauvegardé : equite.csv')
    for typ in ['inscrit','imposteur']:
        a=[r for r in out if r['groupe']==typ]; vals=[r['taux_correct_pct'] for r in a]
        if vals: print(f'{typ} : meilleur {max(vals):.2f} %, plus faible {min(vals):.2f} %, écart {max(vals)-min(vals):.2f} points.'); print('Performance minimale : '+', '.join(r['participant'] for r in a if r['taux_correct_pct']==min(vals)))
    print('Analyse descriptive individuelle; aucun attribut démographique ni preuve d’absence de biais.'); return out


def graphes():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    GRAPH.mkdir(parents=True,exist_ok=True)
    r=scores(); t=seuil(); ms=[metrics(r,s) for s in SEUILS]; files=[]
    graph_key=hashlib.sha256(json.dumps({'reco':r,'seuil':t,'security':{k:load_json('_'+k+'.json') for k in ['vivacite','anti_spoofing']},'signatures':snapshot()},sort_keys=True).encode()).hexdigest()
    prior=load_json('_graphes.json') or {}
    if prior.get('key')==graph_key and prior.get('files') and all((GRAPH/f).is_file() for f in prior['files']):
        print('Graphiques déjà sauvegardés, sources inchangées.'); return prior['files']
    def save(fig,name):
        fig.tight_layout(); fig.savefig(GRAPH/name,dpi=150,bbox_inches='tight'); plt.close(fig); files.append(name)
    def line(keys,name,title):
        fig,ax=plt.subplots(figsize=(8,4.6))
        for k,label in keys: ax.plot(SEUILS,[m[k] for m in ms],label=label)
        ax.axvline(t,ls='--',color='black',label=f'Seuil actuel {t:.2f}'); ax.set(xlabel='Seuil (distance cosinus)',ylabel='Taux (%)',title=title); ax.grid(alpha=.25); ax.legend(); save(fig,name)
    line([('FAR_interne_pct','Mauvaise identification'),('FAR_externe_pct','FAR externe'),('FRR_pct','FRR'),('FNIR_pct','FNIR')],'far_frr.png','Erreurs selon le seuil')
    line([('Accuracy_inscrits_pct','Inscrits'),('Accuracy_globale_pct','Globale')],'accuracy.png','Accuracy selon le seuil')
    pts,auc,eer,n=roc(r)
    if pts:
        fig,ax=plt.subplots(figsize=(6.6,5.4)); ax.plot([p['FPR'] for p in pts],[p['TPR'] for p in pts],label=f'ROC présence (AUC = {auc:.3f})'); ax.plot([0,1],[0,1],ls=':',label='Hasard'); ax.set(xlabel='FPR : inconnus acceptés (scores valides)',ylabel='TPR : inscrits acceptés (scores valides)',title=f'ROC binaire — présence en galerie (n={n})',xlim=(0,1.02),ylim=(0,1.02)); ax.grid(alpha=.25); ax.legend(loc='lower right'); save(fig,'roc_auc.png')
    # Courbe d'identification ouverte : bonne identité, pas seulement acceptation.
    fig,ax=plt.subplots(figsize=(6.6,5.4)); all_t=[-1.0]+[math.nextafter(x,math.inf) for x in sorted({a['distance'] for a in r if a['distance'] is not None})]+[3.0]; mm=[metrics(r,s) for s in all_t]; ax.plot([m['FAR_externe_pct'] for m in mm],[m['Accuracy_inscrits_pct'] for m in mm]); m=metrics(r,t); ax.scatter([m['FAR_externe_pct']],[m['Accuracy_inscrits_pct']],label=f'Seuil {t:.2f}'); ax.set(xlabel='FPIR / FAR externe (%)',ylabel='TPIR / identifications correctes (%)',title='Identification ouverte 1:N'); ax.grid(alpha=.25); ax.legend(); save(fig,'identification_ouverte.png')
    ds=[decide(x,t) for x in r]; ids=sorted({x['id_reel'] for x in r if x['groupe']=='inscrit'}); cols=ids+[UNKNOWN]
    for include,name in [(False,'matrice_confusion_inscrits.png'),(True,'matrice_confusion_complete.png')]:
        ys=ids+([UNKNOWN] if include else []); M=np.zeros((len(ys),len(cols)),int)
        for x in ds:
            y=x['id_reel'] if x['groupe']=='inscrit' else UNKNOWN
            if y in ys: M[ys.index(y),cols.index(x['prediction'])]+=1
        fig,ax=plt.subplots(figsize=(8,6.7)); im=ax.imshow(M,cmap='Blues'); fig.colorbar(im,ax=ax,shrink=.8); ax.set_xticks(range(len(cols)),cols,rotation=45,ha='right'); ax.set_yticks(range(len(ys)),ys); ax.set(xlabel='Prédiction',ylabel='Identité réelle',title=f'Matrice de confusion — seuil {t:.2f}')
        for i in range(len(ys)):
            for j in range(len(cols)): ax.text(j,i,str(M[i,j]),ha='center',va='center',fontsize=8,color='white' if M[i,j]>M.max()/2 else 'black')
        save(fig,name)
    fig,ax=plt.subplots(figsize=(8,4.6)); vals=[[x['distance'] for x in r if x['groupe']==k and x['distance'] is not None] for k in ['inscrit','imposteur']]; merged=vals[0]+vals[1]
    if merged:
        bins=np.linspace(min(merged+[t]),max(merged+[t])+1e-6,16); ax.hist(vals,bins=bins,label=['Inscrits','Imposteurs'],alpha=.8); ax.axvline(t,ls='--',color='black',label=f'Seuil {t:.2f}'); ax.set(xlabel='Distance minimale à la galerie',ylabel='Effectif',title='Distribution des distances exploitables'); ax.legend(); save(fig,'distribution_distances.png')
    else: plt.close(fig)
    a,b=metrics(r,.50),metrics(r,.33); keys=['FAR_interne_pct','FAR_externe_pct','FRR_pct','Accuracy_inscrits_pct','Accuracy_globale_pct']; labels=['FAR int.','FAR ext.','FRR','Acc. inscrits','Acc. globale']; x=np.arange(len(keys)); fig,ax=plt.subplots(figsize=(8,4.6)); ax.bar(x-.18,[a[k] for k in keys],.36,label='0,50'); ax.bar(x+.18,[b[k] for k in keys],.36,label='0,33'); ax.set_xticks(x,labels,rotation=15); ax.set(ylabel='Taux (%)',title='Avant / après calibration',ylim=(0,105)); ax.legend(); save(fig,'comparaison_seuils.png')
    fig,ax=plt.subplots(figsize=(9,4.5)); ix=[(i, sum(x['resultat']=='CORRECT' for x in ds if x['groupe']=='inscrit' and x['id_reel']==i)/sum(x['groupe']=='inscrit' and x['id_reel']==i for x in ds)*100) for i in ids]; ax.bar([i for i,_ in ix],[a for _,a in ix]); ax.set(ylim=(0,105),ylabel='Identifications correctes (%)',title='Performance individuelle des inscrits (descriptive)'); ax.tick_params(axis='x',rotation=45); save(fig,'equite.png')
    vals=[x['temps_s'] for x in r if x['temps_s'] is not None]
    if vals:
        fig,ax=plt.subplots(figsize=(8,4.5)); ax.hist(vals,bins=15); ax.axvline(2,ls='--',color='black',label='Objectif 2 s'); ax.set(xlabel='Temps de traitement (s)',ylabel='Effectif',title='Rapidité hors webcam et contrôles de sécurité'); ax.legend(); save(fig,'rapidite.png')
    for kind in ['vivacite','anti_spoofing']:
        c=load_json('_'+kind+'.json')
        if c and c.get('signature')==signature(kind):
            q=binary_summary(c['rows'],kind); fig,ax=plt.subplots(figsize=(7,4.4)); xx=np.arange(2); ax.bar(xx-.18,[q['REAL_acceptes'],q['FAKE_acceptes']],.36,label='Acceptés'); ax.bar(xx+.18,[q['REAL_rejetes'],q['FAKE_bloques']],.36,label='Rejetés (y compris non exploitables)'); ax.set_xticks(xx,['REAL','FAKE']); ax.set(ylabel='Effectif',title=kind.replace('_',' ').capitalize()); ax.legend(); save(fig,kind+'.png')
    # Ne jamais présenter un graphique ancien comme actuel si sa source n'est plus disponible.
    for p in GRAPH.glob('*.png'):
        if p.name not in files: p.unlink()
    print('Graphiques générés :',', '.join(files)); print('Rapidité et contrôles de sécurité : graphiques disponibles après les analyses 7, 8, 9.'); return files

def menu_graphes():
    files=graphes()
    while True:
        print('\n=== GRAPHIQUES ==='); print('\n'.join(f'{i}. {f}' for i,f in enumerate(files,1))); print('0. Retour')
        s=input('Choix : ').strip()
        if s=='0': return
        if s.isdigit() and 1<=int(s)<=len(files):
            p=GRAPH/files[int(s)-1]
            if os.name=='nt': os.startfile(str(p))
            else: webbrowser.open(p.as_uri())
        else: print('Choix invalide.')

def snapshot():
    return {k:signature(k) for k in ['reco','vivacite','anti_spoofing']}

def mark_saved():
    # Provenance per output: only mark files actually written in current action (handled by menu).
    pass

def saved():
    if not OUT.exists(): print('Aucun résultat sauvegardé.'); return
    meta=load_json('_provenance.json') or {}; current=snapshot(); current_score=load_json('_scores_reco.json') or {}; score_hash=hashlib.sha256(json.dumps(current_score.get('rows',[]),sort_keys=True).encode()).hexdigest()
    files=sorted(p for p in OUT.iterdir() if p.is_file() and not p.name.startswith('_') and p.suffix in {'.csv','.txt'})
    while True:
        print('\n=== RESULTATS SAUVEGARDES ===')
        for i,p in enumerate(files,1):
            rec=meta.get(p.name,{}); stale=rec.get('signature')!=current or rec.get('score_hash')!=score_hash
            print(f'{i}. {p.name}'+(' [À actualiser]' if stale else ' [À jour]'))
        print('0. Retour'); s=input('Choix : ').strip()
        if s=='0':return
        if s.isdigit() and 1<=int(s)<=len(files):
            p=files[int(s)-1]; print(p.read_text(encoding='utf-8-sig')); print('Lecture seule : aucun recalcul.'); wait_q()
        else: print('Choix invalide.')

def bilan():
    r=scores(); m=metrics(r,seuil()); _,auc,eer,_=roc(r); m.update(AUC_presence=auc,EER_presence_pct=pct(eer)); rows=conformity(m)
    for k in ['FNIR_pct','Precision_ID_pct','Recall_ID_pct','F1_ID_pct','AUC_presence','EER_presence_pct','echec_detection_pct']:
        rows.append({'Critère':LABELS[k],'Résultat':format_value(k,m[k]),'Objectif':'—','Statut':'—'})
    vals=[x['temps_s'] for x in r if x['temps_s'] is not None]
    if vals:
        rows.append({'Critère':'Temps moyen (images seules)','Résultat':f'{statistics.mean(vals):.3f} s','Objectif':'—','Statut':'—'})
        rows.append({'Critère':'Traitements images < 2 s','Résultat':f'{sum(v<2 for v in vals)}/{len(vals)}','Objectif':'100 %','Statut':'ATTEINT' if all(v<2 for v in vals) else 'NON ATTEINT'})
    for kind in ['vivacite','anti_spoofing']:
        c=load_json('_'+kind+'.json')
        if c and c.get('signature')==signature(kind):
            a=binary_summary(c['rows'],kind); label='Vivacité' if kind=='vivacite' else 'Anti-spoofing'
            for k,n in [('Accuracy_operationnelle_pct','Accuracy'),('taux_blocage_pct','Blocage')]:
                rows.append({'Critère':f'{label} — {n}','Résultat':format_value(k,a[k]),'Objectif':'—','Statut':'—'})
    d=[decide(x,seuil()) for x in r]; extra=[{'Axe':'Calibration','Résultat':f'{len(SEUILS)} seuils étudiés (0,30–0,80)'}]
    for typ in ['inscrit','imposteur']:
        vals2=[]
        for i in sorted({x['id_reel'] for x in d if x['groupe']==typ}):
            a=[x for x in d if x['groupe']==typ and x['id_reel']==i]; vals2.append(100*sum(x['resultat']=='CORRECT' for x in a)/len(a))
        if vals2: extra.append({'Axe':'Performance individuelle — '+typ,'Résultat':f'{min(vals2):.2f} % à {max(vals2):.2f} %'})
    extra.append({'Axe':'Traçabilité','Résultat':'CSV détaillés et résultats sauvegardés'})
    def table_text(rs):
        keys=list(rs[0]); w=[max(len(k),*(len(str(x[k])) for x in rs)) for k in keys]
        return '\n'.join([' | '.join(k.ljust(z) for k,z in zip(keys,w)),'-+-'.join('-'*z for z in w)]+[' | '.join(str(x[k]).ljust(z) for k,z in zip(keys,w)) for x in rs])
    before=metrics(r,.50)['Accuracy_globale_pct']; after=metrics(r,seuil())['Accuracy_globale_pct']
    text='\n'.join(['=== BILAN TESTS & ETHIQUE ===',f'Seuil initial : 0.50 | Seuil actuel : {seuil():.2f}',f'{len(r)} tentatives de reconnaissance ; source : {r[0]["source"]}','',table_text(rows),'',table_text(extra),'',f'Accuracy globale : {before:.2f} % au seuil 0.50 et {after:.2f} % au seuil actuel.','Résultats sur les données de calibration et jeux de tests disponibles. Temps hors webcam et contrôles de sécurité.','Limites et recommandations : limites_et_ethique.txt.'])
    write_csv('bilan_final.csv',rows,display=False); write_text('bilan_final.txt',text)
    limits=['LIMITES ET ETHIQUE','Les résultats de reconnaissance proviennent de la calibration et non d’une validation indépendante. Un jeu distinct est nécessaire.','Aucun doublon exact inscription/test ne suffit à établir une indépendance complète.','Robustesse : conditions non annotées ; observations qualitatives à documenter.','Consentement, accès, conservation et effacement : vérification humaine nécessaire.','Équité : différences individuelles descriptives ; absence de biais démographiques non démontrée.','IC Wilson indicatifs : petit effectif et captures corrélées par personne.','Reconnaissance et modules de sécurité évalués séparément ; temps total webcam et sécurité non mesuré.','Blocage des photos statiques non certifié séparément si les types FAKE ne sont pas annotés.','Restreindre l’accès aux photos, embeddings et résultats ; ne pas publier les données biométriques ; prévoir un appel manuel et aucune sanction automatique.','Aucun seuil ni fichier original modifié.']
    (OUT/'limites_et_ethique.txt').write_text('\n'.join(limits)+'\n',encoding='utf-8')


def run_action(fn):
    before={p.name:p.stat().st_mtime_ns for p in OUT.glob('*') if p.is_file()} if OUT.exists() else {}
    try: return fn()
    finally:
        if OUT.exists():
            changed=[p for p in OUT.glob('*') if p.is_file() and not p.name.startswith('_') and before.get(p.name)!=p.stat().st_mtime_ns]
            if changed:
                meta=load_json('_provenance.json') or {}; sig=snapshot(); sc=load_json('_scores_reco.json') or {}; sh=hashlib.sha256(json.dumps(sc.get('rows',[]),sort_keys=True).encode()).hexdigest()
                for p in changed: meta[p.name]={'signature':sig,'score_hash':sh}
                save_json('_provenance.json',meta)


def safe(fn):
    try: return run_action(fn)
    except Exception as exc:
        print(f'Analyse non terminée : {type(exc).__name__}: {exc}')
        if isinstance(exc,ModuleNotFoundError): print('Installe les dépendances : python -m pip install -r requirements.txt')
        return None


def execute_all():
    # Rapidité avant les analyses numériques : elle peut renouveler le cache de reconnaissance.
    # En cas de dépendance absente, les analyses à partir du cache restent possibles.
    failed=[]
    for name,fn in [('Datasets',verify),('Rapidité',rapidite),('CSV',details),('Métriques',all_metrics),('Calibration',calibration),('Comparaison',comparaison),('Erreurs',erreurs),('Vivacité',lambda:security('vivacite')),('Anti-spoofing',lambda:security('anti_spoofing')),('Équité',equite),('Graphiques',graphes),('Bilan',bilan)]:
        print('\n=== '+name+' ===')
        try: run_action(fn)
        except Exception as exc: failed.append(f'{name}: {type(exc).__name__}: {exc}'); print(failed[-1])
    if failed: write_text('analyses_non_terminees.txt','Analyses non terminées :\n'+'\n'.join(failed))
    else:
        p=OUT/'analyses_non_terminees.txt'
        if p.exists(): p.unlink()
        print('Toutes les analyses numériques terminées; vérifications humaines et validation indépendante restent séparées.')


def menu_details():
    print('1. Réutiliser le cache disponible (rapide)\n2. Recalculer à partir des images (FaceNet, sans webcam)\n0. Retour'); c=input('Choix : ').strip()
    if c in ('1','2'): details(c=='2')
    elif c!='0':print('Choix invalide.')


def menu():
    os.chdir(ROOT)
    actions={1:verify,2:menu_details,3:all_metrics,4:calibration,5:comparaison,6:erreurs,7:rapidite,8:lambda:security('vivacite'),9:lambda:security('anti_spoofing'),10:equite,11:menu_graphes,12:saved,13:bilan,14:execute_all}
    labels=['Vérifier les datasets','Générer le CSV détaillé par capture','Afficher toutes les métriques','Consulter / vérifier la calibration','Comparer les seuils 0.50 et 0.33','Analyser les erreurs','Évaluer la rapidité','Évaluer la vivacité','Évaluer l’anti-spoofing','Analyser l’équité','Afficher les graphiques','Consulter les résultats sauvegardés','Générer le bilan final','Exécuter toutes les analyses']
    while True:
        print('\n===== MODULE TESTS & ETHIQUE — HORS LIGNE ====='); print('\n'.join(f'{i}. {x}' for i,x in enumerate(labels,1))); print('0. Quitter')
        try: c=input('Choix : ').strip()
        except (EOFError,KeyboardInterrupt): print('\nFin.'); return
        if c=='0':return
        if c.isdigit() and int(c) in actions:
            safe(actions[int(c)]); wait_q()
        else:print('Choix invalide.')
