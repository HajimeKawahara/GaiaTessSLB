from spx import *
def jobs():
    s=src('spxlist.xml')
    ids=sorted(set(s['obs_id']))
    for i in range(0,len(ids),65):
        selected=','.join("'"+a+"'" for a in ids[i:i+65])
        query=f"""SELECT o.collection,o.observationid,p.productid,a.uri FROM spherex.observation AS o JOIN spherex.plane AS p ON o.obsid=p.obsid JOIN spherex.artifact AS a ON p.planeid=a.planeid WHERE o.observationid IN ({selected}) AND a.producttype='science'"""
        yield f'spx_table_{i}.xml',tap(irsa,query,'votable')
def cut(url):
    return url+'?center=102.073642,-33.017858&size=0.055'
if __name__=='__main__':
    run(dict([('spx_test.fits',cut(src('spx_sample.xml')['access_url'][0])),*jobs()]),3)
