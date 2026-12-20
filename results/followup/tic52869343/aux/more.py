from acquire import *
sky='https://api.skymapper.nci.org.au/public/tap/sync'
mpe='https://erosita.mpe.mpg.de/dr1/AllSkySurveyData_dr1/UpperLimitServer_dr1/'
if __name__=='__main__':
    jobs={'skyphot.csv':tap(sky,'select * from dr4.photometry where object_id=32356292'),
      'erosita.html':mpe,'healist.xml':tap(heas,"select table_name,description from TAP_SCHEMA.tables where table_name like '%galex%' or table_name like '%uvot%' or table_name like '%rass%' or table_name like '%swiftmas%' or table_name like '%xmmom%' or table_name like '%erosita%'","votable"),
      'gais.xml':viz('II/335/galex_ais',5400,**{'-out.max':100}),
      'gasc.xml':viz('II/312',300),'uvsuss.xml':viz('II/370',300),'guvcat.xml':viz('II/342',300),
      'uvot.xml':viz('II/339',300),'xmm.xml':viz('IX/68',300),'sxps.xml':viz('IX/58',300),'csc.xml':viz('IX/57',300),
      'spec.xml':viz('III/284',10),'splus.xml':viz('II/377',10),'galah.xml':viz('J/MNRAS/506/150',10),
      'simbad2.csv':tap('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT * FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.003))"),
      'cds2.xml':'https://vizier.cfa.harvard.edu/viz-bin/sed?'+urlencode({'-c':pos,'-c.rs':'3'}),
      'svo.xml':'https://svo2.cab.inta-csic.es/theory/fps/fps.php?Facility=SkyMapper',
      'galex_svo.xml':'https://svo2.cab.inta-csic.es/theory/fps/fps.php?Facility=GALEX',
      'hips_uv.json':'https://alasky.cds.unistra.fr/MocServer/query?expr=ID%3D*galex*&get=record&fmt=json',
      'mcat.json':mast('Mast.Catalogs.Galex.Cone',ra=ra,dec=dec,radius=.001),
      'galex_obs.json':mast('Mast.Caom.Filtered.Position',columns='obs_collection,obs_id,t_exptime,s_ra,s_dec,filters,obsid',filters=[dict(paramName='obs_collection',values=['GALEX'])],position=f'{ra}, {dec}, 1.5'),
      'nss_masses.csv':tap(gaia,f'SELECT * FROM gaiadr4.nss_masses WHERE source_id={sid}'),
      'rvstats.csv':tap(gaia,f'SELECT * FROM gaiadr4.vari_rad_vel_statistics WHERE source_id={sid}'),
      'gclose.csv':tap(gaia,f"SELECT source_id,ra,dec,pmra,pmdec,parallax,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,blended,non_single_star FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.01))"),
      'gclose3.xml':viz('I/355/gaiadr3',36),
      'gdr3nss.csv':tap(gaia,f"SELECT * FROM gaiadr3.nss_two_body_orbit WHERE source_id={sid}"),
      'xp4.vot':dl('MEAN_SPECTRUM_XP'),'meanrvs.vot':dl('MEAN_SPECTRUM_RVS'),'rvsepoch.vot':dl('EPOCH_SPECTRUM_RVS'),
      'rvsdouble.vot':dl('EPOCH_PARAMETERS_RVS_DOUBLE'),'ccdg.vot':dl('EPOCH_PHOTOMETRY_CCD'),'nss_flags.vot':dl('EPOCH_FLAGS_NSS')}
    run(jobs)
