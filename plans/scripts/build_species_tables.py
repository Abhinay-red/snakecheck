import json, csv, sys
OUT=sys.argv[1]
d=json.load(open('counts.json')); tax={int(k):v for k,v in json.load(open('taxa.json')).items()}
obs={int(k):v for k,v in json.load(open('observers.json')).items()}
def rank_anc(anc,rank):
    return next((a for a in anc if tax.get(a,{}).get('rank')==rank),None)
def roll(rows):
    s={}
    for x in rows:
        sid=rank_anc(x['anc'],'species')
        if sid: s[sid]=s.get(sid,0)+x['count']
    return s
india=roll(d['india']); states={k:roll(v) for k,v in d['states'].items()}
info={}
for x in d['india']:
    sid=rank_anc(x['anc'],'species')
    if sid and sid not in info:
        info[sid]={'family':tax[rank_anc(x['anc'],'family')]['name'],'genus':tax[rank_anc(x['anc'],'genus')]['name']}
# ---- venom risk ----
# risk: dangerous / mild / harmless. who: our best reading of WHO SEARO 2016 India
# Category 1/2 (NOT verified against the PDF, see plan).
WHO1={'Naja naja','Naja kaouthia','Bungarus caeruleus','Daboia russelii','Echis carinatus','Hypnale hypnale'}
WHO2_SP={'Ophiophagus hannah','Ophiophagus kaalinga','Naja oxiana','Naja sagittifera','Macrovipera lebetina','Echis sochureki'}
WHO2_GEN={'Bungarus','Trimeresurus','Craspedocephalus','Popeia','Protobothrops','Gloydius','Ovophis','Hydrophis','Microcephalophis','Laticauda','Hypnale','Viridovipera','Cryptelytrops','Peltopelor','Macrovipera'}
MILD_GEN={'Boiga','Ahaetulla','Dryophiops','Chrysopelea','Psammophis','Cerberus','Enhydris','Ferania','Fordonia','Gerarda','Homalopsis','Hypsiscopus','Gyiophis','Raclitia','Kurixalus'}
def venom(name,fam,gen):
    who='';note='';src=''
    if name in WHO1: who='1'
    elif name in WHO2_SP or (gen in WHO2_GEN and fam in ('Elapidae','Viperidae')): who='2'
    if fam=='Elapidae' or fam=='Viperidae':
        risk='dangerous'
        if gen in ('Calliophis','Sinomicrurus'):
            note='coral snake: potent venom, very few recorded bites; treat as dangerous'; who=''
        src='WHO SEARO 2016 guidelines (category not verified); Reptile Database family'
    elif gen=='Rhabdophis':
        risk='dangerous'; note='UNCERTAIN: rear-fanged keelback; R. subminiatus has caused severe/fatal bites in Asia; no WHO category'
        src='Reptile Database; case reports (verify)'
    elif gen in MILD_GEN:
        risk='mild'; note='rear-fanged, mild local symptoms only'; src='Reptile Database / Whitaker & Captain 2004'
    else:
        risk='harmless'; src='non-venomous family/genus'
    if who and risk=='dangerous' and name not in WHO1 and name not in WHO2_SP: note=(note+'; ' if note else '')+'Cat 2 assigned by genus, verify'
    return risk,who,note,src
rows=[]
for sid,c in sorted(india.items(),key=lambda kv:-kv[1]):
    t=tax[sid]; f=info[sid]['family']; g=info[sid]['genus']
    o=obs.get(sid,{})
    risk,who,note,src=venom(t['name'],f,g)
    io=o.get('india_observers',0) or 0
    nst=sum(1 for s in states.values() if s.get(sid))
    # cutoff: own class if >=150 RG observations AND >=60 distinct observers in India
    # (enough for ~100 train + frozen val/test of >=20 each split by observer)
    if c>=150 and io>=60: cls='own_class'
    elif risk=='dangerous' and c>=40 and io>=20: cls='own_class_watch'
    else: cls='other_'+('dangerous' if risk=='dangerous' else 'harmless')
    rows.append({'taxon_id':sid,'species':t['name'],'common_name':t.get('common') or '','family':f,'genus':g,
     'india_rg_obs':c,'india_observers':io,
     'telangana_rg_obs':states['Telangana'].get(sid,0),'telangana_observers':o.get('telangana_observers',0),
     'andhra_rg_obs':states['Andhra Pradesh'].get(sid,0),'andhra_observers':o.get('andhra_observers',0),
     'n_states':nst,'venom_risk':risk,'who_category_india':who,'class_decision':cls,'notes':note,'venom_source':src})
with open(OUT+'/india_species.csv','w',newline='',encoding='utf-8') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(OUT+'/venom_risk.csv','w',newline='',encoding='utf-8') as fh:
    k=['taxon_id','species','common_name','family','genus','venom_risk','who_category_india','notes','venom_source']
    w=csv.DictWriter(fh,fieldnames=k,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
# presence matrix: state x species (1 if >=1 RG obs)
sts=list(states)
with open(OUT+'/presence_by_state.csv','w',newline='',encoding='utf-8') as fh:
    w=csv.writer(fh); w.writerow(['taxon_id','species']+sts)
    for r in rows: w.writerow([r['taxon_id'],r['species']]+[states[s].get(r['taxon_id'],0) for s in sts])
import collections
print(collections.Counter(r['class_decision'] for r in rows), len(rows))
for r in rows:
    if r['class_decision'].startswith('own'): print(r['class_decision'],r['species'],r['india_rg_obs'],r['india_observers'],r['telangana_rg_obs'],r['venom_risk'],r['who_category_india'])
