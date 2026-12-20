"""Extend the three original channels to 13 <= G < 14. Archive each TAP request."""
from concurrent.futures import ThreadPoolExecutor
import os
import json
from pathlib import Path

BATCH = 'selection5_search_20261219'
OUT = Path(__file__).resolve().parents[2]/'results'/BATCH
os.environ['GAIA_SELECTION3_OUTPUT'] = str(OUT/'archive')
from scripts.search import selection3_edgeon_fetch as tap

JOIN = (' FROM gaiadr4.{} AS n JOIN gaiadr4.gaia_source AS g ON n.source_id=g.source_id'
        ' JOIN gaiadr4.ap_xp AS x ON n.source_id=x.source_id')
STARS = ('g.logg>=3.5 AND x.mass_flame>0.3 AND x.mass_flame<30 AND x.radius_flame>0.2'
         ' AND x.radius_flame<20 AND n.period>=0.5 AND n.period<3000 AND n.significance>10 AND n.gof<5')
ASTRO = ("n.solution_type IN ('Orbital','AstroSpectroSB1') AND n.inclination>70 AND n.inclination<110"
         " AND n.inclination_error<10 AND n.parallax>0 AND n.parallax/n.parallax_error>10")
RV = ("n.solution_type='SB1' AND g.parallax>0 AND g.parallax/g.parallax_error>10 AND "
      "1.036149e-7*n.semi_amplitude_primary*n.semi_amplitude_primary*n.semi_amplitude_primary"
      "*n.period*POWER(1-n.eccentricity*n.eccentricity,1.5)>0.15")
COLUMNS = ('n.source_id,n.solution_type,n.subtype,n.bit_index,n.correlations,n.period,n.period_error,'
           'n.significance,n.gof,n.parallax,n.parallax_error,n.semi_major_axis,n.semi_major_axis_error,'
           'n.inclination,n.inclination_error,n.eccentricity,n.eccentricity_error,n.t_periastron,n.t_periastron_error,'
           'n.arg_periastron,n.arg_periastron_error,n.semi_amplitude_primary,n.semi_amplitude_primary_error,'
           'n.center_of_mass_velocity,n.center_of_mass_velocity_error,g.phot_g_mean_mag,g.logg,g.ra AS source_ra,'
           'g.dec AS source_dec,g.ref_epoch,g.teff,g.tentative_parallax_bias,x.mass_flame,x.mass_flame_lower,'
           'x.mass_flame_upper,x.radius_flame,x.radius_flame_lower,x.radius_flame_upper')


def request(name, query, count=False, left=0, right=12*2**59, depth=0):
    bounds=f' AND n.source_id>={left} AND n.source_id<{right}' if depth else ''
    path=tap.OUT/(name+'.json')
    result=json.loads(path.read_text()) if path.exists() else {}
    if result.get('phase')!='ABORTED' and 'MAXREC' not in result.get('error',''):
        result=tap.query_record(name,query+bounds,{},is_count=count)
    assert result['query']==query+bounds
    if result.get('complete'):
        return [result]
    if depth<6 and (result.get('phase')=='ABORTED' or 'MAXREC' in result.get('error','')):
        mid=(left+right)//2
        return (request(name+'_a',query,count,left,mid,depth+1)+
                request(name+'_b',query,count,mid,right,depth+1))
    raise RuntimeError(name+' '+result.get('error','')[:500])


def fetch(job):
    table, kind, lo, hi = job[:4]
    if len(job)>4:lo_id=job[4]
    part = JOIN.format(tap.TABLES[table])
    name = f'{kind}_{table}_{lo}_{hi}'
    mag = f'g.phot_g_mean_mag>={lo} AND g.phot_g_mean_mag<{hi}'
    if kind=='pair':
        base = tap.BASE.format(lo=0,hi=1000).replace('g.phot_g_mean_mag<13',mag)
        return request(name, 'SELECT '+', '.join(tap.COLUMNS)+', g.ref_epoch'+JOIN.format(tap.TABLES['main'])+
                       ' JOIN gaiadr4.'+tap.TABLES[table]+' AS a ON n.source_id=a.source_id WHERE '+base+' AND '+tap.ASTRO)
    if kind=='supp_count':
        return request(name,'SELECT COUNT(*) AS source_count'+part+' WHERE '+
                       tap.BASE.format(lo=0,hi=1000).replace('g.phot_g_mean_mag<13',mag),True)
    where = ' WHERE '+STARS+' AND '+mag+' AND '+(ASTRO if kind=='astro' else RV)
    query='SELECT '+COLUMNS+part+where
    if kind=='astro' and table=='main':
        return request(name+f'_s{lo_id}',query,False,lo_id*2**59,(lo_id+2)*2**59,1)
    return request(name,query)


def run():
    jobs=[('main','pair',13,14),('supp','pair',13,14),('supp','astro',13,14),
          ('main','rv',13,14),('supp','rv',13,14),('supp','supp_count',13,14)]
    jobs += [('main','astro',13,14,i) for i in range(0,12,2)]
    with ThreadPoolExecutor(2) as pool:
        records=[r for group in pool.map(fetch,jobs) for r in group]
    assert sum(r['count'] for r in records if 'count' in r)==0, 'Check supplementary SB1 solutions'
    (OUT/'queries.json').write_text(json.dumps({r['name']:r['sha256'] for r in records},indent=2)+'\n')
    return records


if __name__=='__main__':
    run()
