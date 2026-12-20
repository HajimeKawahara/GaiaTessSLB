from acquire import *
from fields import cone
from scripts.common import archive as a
def refs():
    a.RAW=R
    # Match nearby high S/N reference spectra. Use separate temperatures as controls.
    cut=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},10.0))"
    q=f"""SELECT TOP 1500 source_id,ra,dec,teff,logg,mh,bp_rp,ag,ruwe,phot_g_mean_mag,parallax,radial_velocity,radial_velocity_error,vbroad,rv_renormalised_gof,rvs_spec_sig_to_noise,rv_single_outlier_probability FROM gaiadr4.gaia_source WHERE {cut} AND phot_g_mean_mag<11.0 AND ruwe<1.3 AND logg>4.15 AND rvs_spec_sig_to_noise>75 AND radial_velocity_origin='all_source_rvs' AND radial_velocity_error<1 AND teff between 3600 and 6200 AND mh between -0.6 and 0.2"""
    print('reference rows',len(a.tap('reference',q)))
    q=f"""SELECT source_id,ra,dec,teff,logg,mh,ag,bp_rp,ruwe,phot_g_mean_mag,parallax,parallax_error,phot_variable_flag,blended FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},2.55)) AND phot_g_mean_mag between 10.5 and 15.5 AND bp_rp between 0.5 and 1.4 AND parallax>0.6"""
    print('twins',len(a.tap('twins',q,70000)))
def catalogues():
    q=json.loads((R/'wiseepoch.csv.req').read_text())['url']
    irsa='https://irsa.ipac.caltech.edu/TAP/sync'
    ipac='https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query?'
    jobs={'galah.html':'https://www.galah-survey.org/dr4/the_catalogues/',
          'mstar.xml':viz('J/ApJ/925/164',3),
          'wise_gator.csv':ipac+urlencode(dict(catalog='neowiser_p1bs_psd',spatial='Cone',objstr=pos,radius=2,radunits='arcsec',outfmt=6,selcols='ra,dec,mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,cc_flags,qual_frame,qi_fact,ph_qual,saa_sep,moon_masked')),
          'wise_l1b.csv':tap(irsa,f"SELECT ra,dec,mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,cc_flags,qual_frame,qi_fact,ph_qual,saa_sep,moon_masked FROM allsky_4band_p1bs_psd WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.0006))=1"),
          'NVSS.fits':'https://www.cv.nrao.edu/cgi-bin/postage.pl?'+urlencode(dict(Type='application/octet-stream',Equinox='2000',RA='06 48 17.67',Dec='-33 01 04.3',Size='0.40 0.40',PolType='I',Cells='15.0 15.0',MAPROJ='SIN',rotate='0.0')),
          'nvss_alt.fits':'https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl?'+urlencode(dict(Position=f'{ra},{dec}',Survey='NVSS',Coordinates='J2000',Pixels=120,Size=0.5,Return='FITS')),
          'racs_casda.xml':tap('https://casda.csiro.au/casda_vo_tools/tap/sync',f"SELECT TOP 100 obs_id,obs_collection,obs_publisher_did,filename,access_url,t_min,t_max,em_min,em_max FROM ivoa.obscore WHERE 1=CONTAINS(POINT('ICRS',{ra},{dec}),s_region) AND dataproduct_type='image' AND obs_collection LIKE '%RACS%'",'votable'),
          'ASAS.xml':viz('II/366',30),'ASASvar.xml':viz('II/366/catalog',60),'MOC_other.json':'https://alasky.cds.unistra.fr/MocServer/query?'+urlencode(dict(RA=ra,DEC=dec,SR=0.0006,get='record',fmt='json',expr='obs_regime=*UV*')),
          'xmmOMuv.xml':viz('II/370',900),'esm.json':'https://skymapper.anu.edu.au/data-release-4/',
          'irgal.xml':viz('II/367',3),
          'ngts.xml':viz('J/A+A/693/A119',10),
          'cerv.xml':viz('III/287',5),'simbad_us.csv':tap('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT main_id,otype,ra,dec FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.003))")}
    run(jobs,3)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda f:f(),[catalogues,refs]))
