"""Build a runnable work tree from the unpacked archive.

In the archive the scripts (code/) and the files they wrote (products/) are kept apart, and several modules carry the
absolute root of the original project, /PROJECT_ROOT.  This helper lays both out as they were on the original
disk and rewrites that root in the copied scripts, so that a stage can be rerun in place:

    python tools/make_worktree.py WORK            # WORK must not exist
    cd WORK/discovery/slb_paper/joint_v4 && python -I v08_macros.py

Layout that is created
    WORK/discovery/slb_paper/<stage>/   code/slb_paper/<stage>  +  products/slb_paper/<stage>
    WORK/discovery/gaia_tess/           code/gaia_tess          +  products/gaia_tess
    WORK/discovery/harden/...           code/upstream/harden    +  products/upstream/harden
    WORK/discovery/fetch_nss_chunks.py  code/upstream/fetch_nss_chunks.py
    WORK/ms/slb_apj/data/               products/data_behind_figures
The archive itself is not modified.  Public input data (TESS, FEROS, Gaia, model grids) are not part of the archive; the
stages that need them say so in README.txt, and inputs/ tells where each file comes from.
"""
import os, sys, shutil

OLD_ROOT = "/PROJECT_ROOT"


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # archive root (this file is in tools/)
    work = os.path.abspath(argv[1])
    if os.path.exists(work):
        sys.exit("refusing to write into an existing path: %s" % work)
    pairs = [("code/slb_paper", "discovery/slb_paper"), ("products/slb_paper", "discovery/slb_paper"),
             ("code/gaia_tess", "discovery/gaia_tess"), ("products/gaia_tess", "discovery/gaia_tess"),
             ("code/upstream/harden", "discovery/harden"), ("products/upstream/harden", "discovery/harden"),
             ("products/data_behind_figures", "ms/slb_apj/data")]
    n = 0
    for src, dst in pairs:
        s = os.path.join(here, src)
        if not os.path.isdir(s):
            sys.exit("missing %s (run this script from the unpacked archive)" % src)
        for dp, dn, fn in os.walk(s):
            rel = os.path.relpath(dp, s)
            out = os.path.normpath(os.path.join(work, dst, rel))
            os.makedirs(out, exist_ok=True)
            for f in fn:
                t = os.path.join(out, f)
                if os.path.exists(t):
                    sys.exit("name clash between code/ and products/: %s" % t)
                shutil.copy2(os.path.join(dp, f), t); n += 1
    shutil.copy2(os.path.join(here, "code/upstream/fetch_nss_chunks.py"), os.path.join(work, "discovery/fetch_nss_chunks.py")); n += 1
    m = 0
    for dp, dn, fn in os.walk(work):
        for f in fn:
            if f.endswith((".py", ".sh")):
                p = os.path.join(dp, f); s = open(p, encoding="utf-8").read()
                if OLD_ROOT in s:
                    open(p, "w", encoding="utf-8").write(s.replace(OLD_ROOT, work)); m += 1
    print("work tree: %s  (%d files copied; project root rewritten in %d scripts)" % (work, n, m))
    return work


if __name__ == "__main__":
    main(sys.argv)
