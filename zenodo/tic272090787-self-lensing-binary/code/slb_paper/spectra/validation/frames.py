"""Frame list of the validation set (ESO Phase-3 identifiers from v01_query_archive.py). Own code."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); OUT = os.path.join(HERE, "out")
SPEC = os.path.dirname(HERE)                      # the target analysis folder (read-only use)
# label: (ADP id, night, star key)
FRAMES = {
 "tauCet_a":  ("ADP.2024-01-07T13:49:12.389", 1, "tauCet"),
 "tauCet_b":  ("ADP.2024-01-07T13:49:12.391", 1, "tauCet"),
 "tauCet_c":  ("ADP.2024-01-07T13:49:12.401", 1, "tauCet"),
 "tauCet_d":  ("ADP.2024-01-07T13:49:12.403", 1, "tauCet"),
 "wd569_n1":  ("ADP.2024-01-07T13:49:12.407", 1, "wd569"),
 "wd661_n1":  ("ADP.2024-01-07T13:49:12.417", 1, "wd661"),
 "wd569_n2":  ("ADP.2024-02-15T03:39:43.369", 2, "wd569"),
 "wd661_n2":  ("ADP.2024-02-15T03:39:43.373", 2, "wd661"),
 "hd72673_a": ("ADP.2024-11-21T14:13:22.786", 3, "hd72673"),
 "hd72673_b": ("ADP.2024-11-21T14:13:22.746", 3, "hd72673"),
 "wd661_n3":  ("ADP.2024-11-21T14:13:22.792", 3, "wd661"),
 "wd569_n3":  ("ADP.2024-11-21T14:13:22.805", 3, "wd569"),
}
EXTRA = {   # velocity standards of the calibration programme 60.A-9700 on other nights of the same season (v01b_query_standards.py);
            # night code 0 = not one of the three target nights; the label carries the MJD of the local night
 "tauCet_60307":  ("ADP.2024-01-07T13:49:13.078", 0, "tauCet"),
 "tauCet_60326":  ("ADP.2024-02-15T03:39:43.175", 0, "tauCet"),
 "hd72673_60326": ("ADP.2024-02-15T03:39:43.189", 0, "hd72673"),
 "tauCet_60328":  ("ADP.2024-02-15T03:39:43.267", 0, "tauCet"),
 "hd72673_60328": ("ADP.2024-02-15T03:39:43.299", 0, "hd72673"),
 "tauCet_60332":  ("ADP.2024-02-15T03:39:43.321", 0, "tauCet"),
 "tauCet_60341":  ("ADP.2024-11-20T12:24:37.235", 0, "tauCet"),
 "hd72673_60342": ("ADP.2024-11-20T12:24:37.257", 0, "hd72673"),
 "hd72673_60381": ("ADP.2024-11-21T14:13:22.304", 0, "hd72673"),
 "hd72673_60344": ("ADP.2024-11-20T12:24:37.279", 0, "hd72673"),      # added after hd72673_60342 came out high by 0.08 km/s
}
# Gaia DR3 astrometry (epoch 2016.0; from data/cat via v02_query_catalogues.py for the programme stars; SIMBAD/Hipparcos-like values
# for the two standards are read from the Gaia rows written by v02 where available) is loaded in vcal.star_coord().
STARS = {
 "tauCet":  dict(name="tau Cet (HD 10700)", gaia=2452378776434477184),
 "hd72673": dict(name="HD 72673", gaia=5640565607657897728),
 "wd569":   dict(name="Gaia DR3 5693000492552356480", gaia=5693000492552356480),
 "wd661":   dict(name="Gaia DR3 661148268907314432", gaia=661148268907314432),
 "wd552":   dict(name="Gaia DR3 5523561142200458752", gaia=5523561142200458752),
 "target":  dict(name="TIC 272090787", gaia=5213080743808714112),
}
def frame_dir(label): return os.path.join(DATA, "eso", label)
def adp_path(label): return os.path.join(DATA, "adp", label + ".fits")
# frames whose calibration fibre carries no lamp light (second exposure of each tau Cet pair; see x01_inspect_lamp.py):
# the lamp drift of the exposure taken 2 min earlier is used.
DRIFT_FROM = {"tauCet_b": "tauCet_a", "tauCet_d": "tauCet_c", "hd72673_b": "hd72673_a"}
# frames taken on nights when the calibration-lamp flux in the second fibre was 12-35 times lower than on the target nights
# (see x01_inspect_lamp.py output and v06_weak_lamp.py): the target procedure (vcal.measure_drift) fails; the drift is estimated
# from the strong lamp lines only (vcal.measure_drift_strong) and one common drift is used for the frames of a night.
# These frames are used ONLY for the same-night velocity difference between the two standards.
WEAK_GROUP = {"tauCet_60326": "weak60326", "hd72673_60326": "weak60326", "tauCet_60328": "weak60328", "hd72673_60328": "weak60328"}
STRONG_MINUS_NORMAL_PX = 0.0231      # bias of the strong-line estimator on 8 normal frames (mean; v06_weak_lamp.py); sd 0.003 px
