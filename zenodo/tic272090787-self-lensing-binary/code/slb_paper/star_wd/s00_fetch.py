"""s00_fetch.py -- download the public DATA used by the star/white-dwarf analysis into cache/.

Everything is cached; rerunning only fetches what is missing.  One connection at a time.

Usage:  python s00_fetch.py [group ...]     groups: wd uvot filters phoenix gaia dust arxiv montreal mist asas
(the Warwick and Montreal archives are unpacked with tar into cache/wd/warwick/{grid_ir,grid_3d,he_grid} and cache/wd/tables)
"""
import os, sys, time, json
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
UA = {'User-Agent': 'astro-data-client/1.0'}
LOG = os.path.join(CACHE, 'fetch_log.txt')


def get(url, dest, timeout=600, min_size=200):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) >= min_size:
        return 'cached'
    try:
        r = requests.get(url, headers=UA, timeout=timeout, stream=True, allow_redirects=True)
        if r.status_code != 200:
            msg = 'HTTP %d' % r.status_code
        else:
            tmp = dest + '.part'
            n = 0
            with open(tmp, 'wb') as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk); n += len(chunk)
            os.replace(tmp, dest)
            msg = 'ok %d bytes' % n
    except Exception as e:  # noqa
        msg = 'FAILED %s' % (repr(e)[:150])
    with open(LOG, 'a') as f:
        f.write('%s  %s  %s\n' % (time.strftime('%Y-%m-%dT%H:%M:%S'), url, msg))
    print(url, '->', msg, flush=True)
    return msg


def g_wd():
    B = 'https://warwick.ac.uk/fac/sci/physics/research/astro/people/tremblay/modelgrids/'
    for f in ['grid_ir.tar', 'grid_3d_new_v4.tar.gz', 'he-grid_v3.tar', 'readme.txt', 'readmedb.txt', 'readme_3d.txt',
              'table_da_galex.txt', 'table_db_galex.txt', 'table_gaia_h.txt', 'table_gaia_he.txt']:
        get(B + f, os.path.join(CACHE, 'wd', 'warwick', f))


def g_montreal():
    B = 'https://www.astro.umontreal.ca/~bergeron/CoolingModels/'
    get(B + 'Tables/AllTables.tar.gz', os.path.join(CACHE, 'wd', 'AllTables.tar.gz'))
    for m in ['050', '055', '060', '065', '070']:
        for t in ['thick', 'thin']:
            get(B + 'CoolingModels/seq_%s_%s.txt' % (m, t), os.path.join(CACHE, 'wd', 'montreal_seq', 'seq_%s_%s.txt' % (m, t)))


def g_uvot():
    B = 'https://heasarc.gsfc.nasa.gov/FTP/caldb/data/swift/uvota/cpf/arf/'
    for f in ['swuw2_20041120v105.arf', 'swum2_20041120v105.arf', 'swuw1_20041120v106.arf',
              'swuuu_20041120v104.arf', 'swubb_20041120v104.arf', 'swuvv_20041120v104.arf']:
        get(B + f, os.path.join(CACHE, 'filters', f))


def g_filters():
    B = 'https://ssb.stsci.edu/trds/comp/nonhst/'
    for f in ['galex_fuv_001', 'galex_nuv_001', 'johnson_u_004', 'johnson_b_004', 'johnson_v_004', 'cousins_r_004',
              'cousins_i_004', '2mass_j_001', '2mass_h_001', '2mass_ks_001', 'wise_w1_001', 'wise_w2_001',
              'wise_w3_001', 'wise_w4_001', 'sdss_u_005', 'sdss_g_005', 'sdss_r_005', 'sdss_i_005', 'sdss_z_005',
              'gaia_g_001', 'gaia_gbp_001', 'gaia_grp_001', 'landolt_u_004', 'landolt_b_004', 'landolt_v_004']:
        get(B + f + '_syn.fits', os.path.join(CACHE, 'filters', f + '_syn.fits'))
    get('https://heasarc.gsfc.nasa.gov/docs/tess/data/tess-response-function-v2.0.csv',
        os.path.join(CACHE, 'filters', 'tess-response-function-v2.0.csv'))
    get('https://ssb.stsci.edu/trds/calspec/alpha_lyr_stis_011.fits', os.path.join(CACHE, 'filters', 'alpha_lyr_stis_011.fits'))
    get('https://ssb.stsci.edu/trds/calspec/alpha_lyr_mod_004.fits', os.path.join(CACHE, 'filters', 'alpha_lyr_mod_004.fits'))


def g_phoenix():
    B = 'https://ftp.gwdg.de/pub/misc/phoenix/HiResFITS/'
    get(B + 'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits', os.path.join(CACHE, 'phoenix', 'WAVE_PHOENIX-ACES-AGSS-COND-2011.fits'))
    for z in ['-0.0', '+0.5']:
        for t in [5300, 5400, 5500, 5600, 5700, 5800, 5900]:
            fn = 'lte%05d-4.50%s.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits' % (t, z)
            get(B + 'PHOENIX-ACES-AGSS-COND-2011/Z%s/%s' % (z, fn), os.path.join(CACHE, 'phoenix', fn))


def g_dust():
    # IRSA dust service: total line-of-sight SFD98 / SF11 reddening (an upper bound for a star at 123 pc)
    get('https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust?locstr=115.74719+-77.18865+equ+j2000',
        os.path.join(CACHE, 'ext', 'irsa_dust.xml'))


def g_arxiv():
    # paper sources, used only to check calibration coefficients / quoted numbers against the originals
    ids = {'casagrande2010': '1001.3142', 'kervella2004': 'astro-ph/0404180', 'boyajian2014': '1311.4901',
           'mucciarelli2021': '2106.03882', 'cummings2018': '1809.01673', 'curtis2020': '2010.02272',
           'eker2018': '1807.02568', 'torres2010': '0908.2624', 'angus2019': '1908.07528',
           'kruse2014': '1404.4379', 'kawahara2018': '1801.07874', 'masuda2019': '1907.07656',
           'bouma2023': '2303.08830', 'mamajek2008': '0807.1686', 'casagrande2021': '2011.02517',
           'elbadry2018_ifmr': '1805.05849', 'shahaf2024': '2309.15143', 'yamaguchi2024': '2405.06020',
           'graczyk2021': '2103.02077', 'schonrich2010': '0912.3693', 'bensby2014': '1309.2631'}
    for k, v in ids.items():
        get('https://arxiv.org/e-print/' + v, os.path.join(CACHE, 'papers', k + '.src'), timeout=120)
        time.sleep(3)


TAPS = ['https://gaia.ari.uni-heidelberg.de/tap/sync', 'https://gaia.aip.de/tap/sync',
        'https://gea.esac.esa.int/tap-server/tap/sync']


def tap(query, dest, timeout=120):
    """ADQL sync query -> CSV file.  Tries the Gaia mirrors in turn (ESA archive was unreachable on 2026-11-15)."""
    if os.path.exists(dest) and os.path.getsize(dest) > 30:
        return 'cached'
    for base in TAPS:
        try:
            r = requests.post(base, data={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': query},
                              headers=UA, timeout=timeout)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'):
                open(dest, 'w').write(r.text)
                msg = 'ok %s rows=%d' % (base, r.text.count('\n') - 1)
                break
            msg = 'HTTP %d %s' % (r.status_code, r.text[:200].replace('\n', ' '))
        except Exception as e:  # noqa
            msg = 'FAILED %s %s' % (base, repr(e)[:120])
    with open(LOG, 'a') as f:
        f.write('%s  TAP %s  %s\n' % (time.strftime('%Y-%m-%dT%H:%M:%S'), os.path.basename(dest), msg))
    print(os.path.basename(dest), msg, flush=True)
    return msg


def g_gaia():
    sid = 5213080743808714112
    out = os.path.join(CACHE, 'gaia'); os.makedirs(out, exist_ok=True)
    qs = {
        'gaia_source': "select * from gaiadr3.gaia_source where source_id=%d" % sid,
        'nss': "select * from gaiadr3.nss_two_body_orbit where source_id=%d" % sid,
        'ap': "select * from gaiadr3.astrophysical_parameters where source_id=%d" % sid,
        'gspc': "select * from gaiadr3.synthetic_photometry_gspc where source_id=%d" % sid,
        'xp_sampled': "select * from gaiadr3.xp_sampled_mean_spectrum where source_id=%d" % sid,
        # field stars for a differential look at foreground extinction (GSP-Phot A0), 2 deg, d < 300 pc
        'field': "select g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.phot_g_mean_mag, g.bp_rp, g.ruwe, "
                 "g.teff_gspphot, g.azero_gspphot, g.azero_gspphot_lower, g.azero_gspphot_upper, g.ebpminrp_gspphot "
                 "from gaiadr3.gaia_source as g "
                 "where 1=contains(point('ICRS',g.ra,g.dec),circle('ICRS',115.74719,-77.18865,2.0)) "
                 "and g.parallax>3.3 and g.parallax_over_error>20 and g.phot_g_mean_mag<14 and g.ruwe<1.4",
    }
    for k, q in qs.items():
        tap(q, os.path.join(out, k + '.csv'))


def g_mist():
    # MIST v1.2 EEP tracks (three tarballs, 330 MB in total); read by s01_mist_compact.py
    for f in ['p0.00', 'p0.25', 'p0.50']:
        fn = 'MIST_v1.2_feh_%s_afe_p0.0_vvcrit0.4_EEPS.txz' % f
        get('https://mist.science/data/tarballs_v1.2/' + fn, os.path.join(CACHE, 'mist', fn), timeout=3000)


def g_asas():
    # ASAS-3 V-band light curve (Pojmanski 2002), identifier from the star's coordinates
    get('https://www.astrouw.edu.pl/cgi-asas/asas_cgi_get_data?074259-7711.3,asas3',
        os.path.join(CACHE, 'ground', 'asas3_074259-7711.3.txt'))


GROUPS = {'wd': g_wd, 'montreal': g_montreal, 'uvot': g_uvot, 'filters': g_filters, 'phoenix': g_phoenix,
          'dust': g_dust, 'arxiv': g_arxiv, 'gaia': g_gaia, 'mist': g_mist, 'asas': g_asas}
if __name__ == '__main__':
    todo = sys.argv[1:] or list(GROUPS)
    for g in todo:
        print('==', g, flush=True)
        GROUPS[g]()
