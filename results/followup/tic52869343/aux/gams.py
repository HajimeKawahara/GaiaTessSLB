"""Check public GAMS-DR4 entries against the frozen third-party rows."""
from acquire import *
end='https://tap.gams-triage.org/tap/sync'
names=['main','orbits','derived_nss']
if __name__=='__main__':
    jobs={f'gams_{v}.xml':tap(end,f"SELECT * FROM gams_dr4.{v} WHERE source_id={sid}",'votable') for v in names}
    jobs['gams_schema.xml']=tap(end,"SELECT table_name,column_name,unit,description FROM TAP_SCHEMA.columns WHERE table_name LIKE 'gams_dr4.%'",'votable')
    run(jobs,2)
