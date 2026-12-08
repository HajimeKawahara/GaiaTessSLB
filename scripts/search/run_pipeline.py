"""Supervise resumable catalogue, download, and search stages of one batch."""
import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
from scripts.common.archive import ROOT
from scripts.search.finish_sample import OUT,dump


def main():
    env=dict(os.environ)
    jobs={};handles=[]
    status={'supervisor_pid':os.getpid(),'batch':OUT.name,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stages':{},'complete':False}
    try:
        for stage in ['query','download-live','search-live']:
            log_path=OUT/(stage+'.log');log=log_path.open('a');handles.append(log)
            log.write('\nRUN '+status['started_utc']+'\n');log.flush()
            job=subprocess.Popen([sys.executable,'-m','scripts.search.finish_sample',stage],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            jobs[stage]=job;status['stages'][stage]={'pid':job.pid,'state':'running','log':str(log_path.relative_to(ROOT))}
        pending=set(jobs)
        while pending:
            for stage in list(pending):
                code=jobs[stage].poll()
                if code is None:continue
                pending.remove(stage);status['stages'][stage].update(state='finished',exit_code=code)
                if code:raise RuntimeError(f'{stage} exited with {code}')
            status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();dump(OUT/'pipeline_status.json',status)
            if pending:time.sleep(5)
        status['complete']=True
    except Exception as exc:
        status['error']=str(exc);raise
    finally:
        for job in jobs.values():
            if job.poll() is None:job.terminate()
        for handle in handles:handle.close()
        status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();dump(OUT/'pipeline_status.json',status)

if __name__=='__main__':main()
