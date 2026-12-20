from acquire import *
from more import sky
def cone(t,r,sel='*'):
    return tap(heas,f"SELECT {sel} FROM {t} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},{r}))",'votable')
def svo(k):
    return 'https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID='+k
if __name__=='__main__':
    jobs={'api.html':'https://erosita.mpe.mpg.de/erodat/apis',
          'ul.html':'https://erosita.mpe.mpg.de/erodat/upperlimit/single/',
          'gclose.csv':tap(gaia,f"SELECT source_id,ra,dec,pmra,pmdec,parallax,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,blended FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.01))"),
          'allrv.csv':tap(gaia,f'SELECT * FROM gaiadr4.all_source_rvs WHERE source_id={sid}'),
          'gcone.xml':'https://gsss.stsci.edu/webservices/vo/ConeSearch.aspx?'+urlencode(dict(CAT='GALEX',RA=ra,DEC=dec,SR=.05)),
          'gsia.xml':'https://mast.stsci.edu/portal_vo/Mashup/VoQuery.asmx/SiaV1?'+urlencode(dict(MISSION='GALEX',POS=f'{ra},{dec}',SIZE=.02,FORMAT='image/fits')),
          'gmast.xml':tap('https://mast.stsci.edu/vo-tap/api/v0.1/caom/tap/sync',f"SELECT TOP 200 obs_collection,obs_id,s_ra,s_dec,t_exptime,filters FROM dbo.ObsPointing WHERE obs_collection='GALEX' AND 1=CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',{ra},{dec},1.5))",'votable'),
          'mocr.json':'https://alasky.cds.unistra.fr/MocServer/query?expr=obs_regime%3D*UV*%26dataproduct_type%3Dimage&get=record&fmt=json',
          'svo_tess.xml':svo('TESS/TESS.Red'),
          'svo_NUV.xml':svo('GALEX/GALEX.NUV'),'svo_FUV.xml':svo('GALEX/GALEX.FUV')}
    for b in 'uvgriz':jobs[f'svo_{b}.xml']=svo('SkyMapper/SkyMapper.'+b)
    for name,r in [('galexlog',2.),('swiftmastr',.6),('xmmomsuob',.5),('swuvotssob',.5),('xmmmaster',.6),('chanmaster',.5),('swuvotssc',.03),('xmmomsuss',.03),('uvotbscat',.03),('fermigbrst',.2),('fermilpsc',.25),('astrosat',.6),('hubble',.1),('xmmomcat',.02),('erass1main',.25),('erass1hard',.25)]:
        jobs[name+'.xml']=cone(name,r)
    jobs['healist2.xml']=tap(heas,"select table_name,description from TAP_SCHEMA.tables where table_name like '%astro%' or table_name like '%uvit%' or table_name like '%fermi%' or table_name like '%hubble%' or table_name like '%xmm%' or table_name like '%astros%'","votable")
    jobs['master.csv']=tap(sky,f"select object_id,raj2000,dej2000,gaia_dr3_id1,gaia_dr3_dist1,flags,ngood,class_star,u_ngood,v_ngood,u_psf,e_u_psf,v_psf,e_v_psf,g_psf,e_g_psf,r_psf,e_r_psf,i_psf,e_i_psf,z_psf,e_z_psf,ebmv_sfd,ebmv_gnilc from dr4.master where 1=contains(point('ICRS',raj2000,dej2000),circle('ICRS',{ra},{dec},2.5)) and g_psf between 11.5 and 15.4 and (g_psf-r_psf) between 0.12 and 0.6 and u_ngood>=2 and v_ngood>=2 and gaia_dr3_dist1<0.8")
    run(jobs,4)
