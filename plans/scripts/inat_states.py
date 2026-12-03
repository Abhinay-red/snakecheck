import requests, json, time
S=requests.Session(); S.headers['User-Agent']='snakecheck-planning/0.1'
names="""Andhra Pradesh|Arunachal Pradesh|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|Himachal Pradesh|Jharkhand|Karnataka|Kerala|Madhya Pradesh|Maharashtra|Manipur|Meghalaya|Mizoram|Nagaland|Odisha|Punjab|Rajasthan|Sikkim|Tamil Nadu|Telangana|Tripura|Uttar Pradesh|Uttarakhand|West Bengal|Andaman and Nicobar|Chandigarh|Dadra and Nagar Haveli|Delhi|Jammu and Kashmir|Ladakh|Lakshadweep|Puducherry""".split('|')
res=[]
for n in names:
    r=S.get('https://api.inaturalist.org/v1/places/autocomplete',params={'q':n,'per_page':20}).json()['results']
    c=[p for p in r if 6681 in (p.get('ancestor_place_ids') or []) and p.get('admin_level') in (10,) ]
    if not c: c=[p for p in r if 6681 in (p.get('ancestor_place_ids') or []) and p['id']!=6681]
    p=c[0] if c else None
    print(n,'->',p and (p['id'],p['display_name'],p.get('admin_level')))
    if p: res.append({'state':n,'id':p['id'],'display':p['display_name'],'admin_level':p.get('admin_level')})
    time.sleep(1)
json.dump(res,open('states.json','w'),indent=1)
