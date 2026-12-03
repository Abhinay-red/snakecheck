import requests, json, time, sys
S=requests.Session(); S.headers['User-Agent']='snakecheck-planning/0.1'
API='https://api.inaturalist.org/v1'
def get(path,**p):
    for a in range(5):
        try:
            r=S.get(API+path,params=p,timeout=60)
            if r.status_code==429: time.sleep(30*(a+1)); continue
            r.raise_for_status(); time.sleep(1.1); return r.json()
        except Exception as e:
            print('retry',path,e,file=sys.stderr); time.sleep(10*(a+1))
    raise SystemExit('failed '+path)
BASE=dict(taxon_id=85553,quality_grade='research',captive='false',photos='true')
def species_counts(place):
    out=[];page=1
    while True:
        r=get('/observations/species_counts',place_id=place,per_page=500,page=page,**BASE)
        out+=r['results']
        if page*500>=r['total_results']: break
        page+=1
    return out
states=json.load(open('states.json'))
data={'india':species_counts(6681),'states':{}}
print('india',len(data['india']),flush=True)
for s in states:
    data['states'][s['state']]=[{'id':x['taxon']['id'],'name':x['taxon']['name'],'rank':x['taxon']['rank'],'anc':x['taxon']['ancestor_ids'],'count':x['count']} for x in species_counts(s['id'])]
    print(s['state'],len(data['states'][s['state']]),flush=True)
data['india']=[{'id':x['taxon']['id'],'name':x['taxon']['name'],'rank':x['taxon']['rank'],'anc':x['taxon']['ancestor_ids'],'common':x['taxon'].get('preferred_common_name'),'count':x['count']} for x in data['india']]
json.dump(data,open('counts.json','w'))
# rank lookup for ancestors (family / genus / species)
anc=sorted({a for x in data['india'] for a in x['anc']})
tax={}
for i in range(0,len(anc),30):
    r=get('/taxa/'+','.join(map(str,anc[i:i+30])),per_page=30)
    for t in r['results']: tax[t['id']]={'name':t['name'],'rank':t['rank'],'common':t.get('preferred_common_name')}
json.dump(tax,open('taxa.json','w'))
print('taxa',len(tax),flush=True)
# roll up to species
sp={}
for x in data['india']:
    sid=next((a for a in x['anc'] if tax.get(a,{}).get('rank')=='species'),None)
    if sid: sp.setdefault(sid,0); sp[sid]+=x['count']
obs={}
for sid,c in sorted(sp.items(),key=lambda kv:-kv[1]):
    row={'india_obs_check':None}
    for key,place in [('india',6681),('telangana',96902),('andhra',6810)]:
        if key!='india' and not any(sid in y['anc'] for y in data['states'][{'telangana':'Telangana','andhra':'Andhra Pradesh'}[key]]):
            row[key+'_observers']=0; continue
        if key=='india' and c<3:
            row['india_observers']=c; continue
        r=get('/observations/observers',taxon_id=sid,place_id=place,quality_grade='research',captive='false',photos='true',per_page=1)
        row[key+'_observers']=r['total_results']
    obs[sid]=row
    print(tax[sid]['name'],c,row,flush=True)
json.dump(obs,open('observers.json','w'))
print('DONE')
