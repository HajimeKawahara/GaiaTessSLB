"""Retrieve a bounded bright, nearly edge-on Gaia DR4 pilot sample."""
from concurrent.futures import ThreadPoolExecutor
from scripts.common.archive import tap

QUERY = '''SELECT TOP 2000 n.*, g.phot_g_mean_mag, g.bp_rp, g.teff, g.logg,
g.mh, g.ag, g.tentative_parallax_bias,
x.mass_flame, x.mass_flame_lower, x.mass_flame_upper,
x.radius_flame, x.radius_flame_lower, x.radius_flame_upper, x.flags_flame
FROM gaiadr4.{table} AS n
JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
LEFT OUTER JOIN gaiadr4.ap_xp AS x ON n.source_id = x.source_id
WHERE n.solution_type IN ('Orbital','AstroSpectroSB1')
AND n.period BETWEEN 50 AND 1000
AND n.inclination BETWEEN 80 AND 100
AND n.inclination_error < 5
AND n.significance > 10 AND n.gof < 5
AND n.parallax > 0 AND n.parallax / n.parallax_error > 10
AND g.phot_g_mean_mag < 12
ORDER BY g.phot_g_mean_mag ASC'''

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(tap, name, QUERY.format(table=table))
                for name, table in [('pilot_main', 'nss_two_body_orbit'),
                                    ('pilot_supp', 'nss_two_body_orbit_supp')]}
        for name, job in jobs.items():
            rows = job.result()
            print(name, len(rows), 'rows; TOP 2000 cap reached:', len(rows) == 2000)
