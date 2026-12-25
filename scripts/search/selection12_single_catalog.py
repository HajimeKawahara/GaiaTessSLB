"""Build the Selection 1 and 2 event catalog from archived judgments and new diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from astropy.table import Table
from scripts.search.selection12_single_images import read, events, OUT, CAT
from scripts.search.selection3_review import write_table

TRACKS = Path(__file__).with_name("selection12_single_tracks.csv")
KNOWN = {"272090787", "382044802"}
PENDING = {
    "S1-0758": "The broad excess has a weak core and changing sky. The source of the residual remains uncertain.",
    "S1-0779": "A weak short peak is present in multiple extractions. No stable image localization is available.",
    "S1-2304": "The brief central peak could be a flare. The light curve and images do not establish its origin.",
    "S1-2309": "Background and neighboring flux vary during the broad feature. A target contribution remains possible.",
    "S1-2431": "The positive core persists in the aperture. The apparent motion is too weak for a secure track.",
    "S2-0052": "The target brightens during strong image changes at a nearby star. Its contribution remains uncertain.",
    "S2-0178": "A weak diffuse residual persists at lower amplitude in the new aperture. Its physical origin is uncertain.",
}
REPEAT = {"S1-1005", "S1-1007", "S1-1388", "S1-1389", "S2-0013"}
NAMES = {
    "GAP": "A gap or segment transition distorts the local baseline.",
    "SHIFT": "The original review identified opposing image residuals or an extraction change.",
    "SKY": "The sky or extended structure changes across the image.",
    "COLUMN": "A stripe in the image extends across several pixels.",
    "COMMON": "Several targets show a simultaneous change in flux.",
    "OFF": "The difference signal is strongest away from the target.",
    "REDUCTION": "The signal depends on the light-curve extraction.",
    "DIP": "A neighboring dip can bias the quadratic baseline.",
    "VAR": "The peak lies in broader or recurrent variability.",
    "SPIKE": "A few cadences dominate the excursion.",
    "ASYM": "The light curve is asymmetric or flare-like.",
    "SHAPE": "The light curve contains complex structure beyond the selected peak.",
    "TIMING": "The original timing screen left the photometric cause undetermined.",
    "TRACK": "A moving or displaced residual was suspected in the earlier inspection.",
}


def original_pattern(r):
    category = r["vetting_category"].lower().replace("_", " ")
    more = (r.get("morphology_note", "") or r.get("reason", "")).lower()
    if category in ("not supported by gaia and morphology", "image artifact or not reproduced",
                    "baseline step or variable shape"):
        category = more
    for pattern, keys in [
        ("TIMING", ("orbital timing", "orbital mismatch")),
        ("DIP", ("eclips", "deep dip", "deep-dip", "broad dimming", "deep minimum")),
        ("COLUMN", ("column", "stripe")),
        ("COMMON", ("common", "simultaneous")),
        ("TRACK", ("moving", "crossing")),
        ("OFF", ("off-target", "spatial mismatch", "displaced", "neighbor contamination")),
        ("SHIFT", ("dipole", "image motion", "image shift", "image shape")),
        ("SKY", ("background", "extended image", "gradient", "extended spatial")),
        ("SPIKE", ("outlier", "cadence")),
        ("ASYM", ("flare", "asymmetric brightening", "asymmetric pulse")),
        ("GAP", ("gap", "step", "settling", "discontinuity", "segment", "ramp", "boundary", "edge")),
        ("REDUCTION", ("correction", "processed-flux", "aperture", "extraction", "independently")),
        ("VAR", ("variab", "recurr", "modulation", "oscillation")),
    ]:
        if any(k in category for k in keys):
            return pattern
    return "SHAPE"


def number(v):
    return float(v) if v not in (None, "") else np.nan


def classify(r, m, track):
    """Conservative event labels. No cut based solely on sky position, orbit or coverage."""
    rid = r["review_id"]
    if r["vetting_category"] == "candidate":
        assert r["tic_id"] == "272090787"
        return "SLB_recovery", "SLB", "One of four recurrent positive pulses in the recovered SLB5 system."
    if r["tic_id"] in KNOWN:
        return "other_on_SLB", original_pattern(r), "Separate trigger on an SLB host. Kept outside the FP list to avoid accidental host exclusion."
    if rid in PENDING:
        return "unresolved", "OPEN", PENDING[rid]
    if track == "clear":
        return "FP", "MOVE", "A compact residual moves across the stamp near the trigger. The track can contaminate the aperture or its background."
    if track == "possible":
        return "likely_FP", "TRACK", "Changing residuals suggest motion. The individual frames do not establish a continuous track."
    if rid in REPEAT:
        return "FP", "DIP", "The nominal repetition screen selects shoulders of deep minima. See the masked fits and individual cycles in repeat_check.pdf."
    if m["image_status"] == "invalid_norm":
        return "likely_FP", "REDUCTION", "An extraction problem was suspected. The new sky-subtracted aperture has a nonpositive baseline and gives no reliable amplitude."
    if rid == "S1-0199":
        return "unresolved", "TIMING", "Every in-pulse image has quality bit 128. Timing tension alone leaves the excess unclassified."
    assert r["vetting"] != "retained", rid
    pat = original_pattern(r)
    def n(k):
        return number(m.get(k))
    a = n("prepared_ppm")
    b = n("aperture_ppm")
    fixed = n("fixed_sky_ppm")
    strict = m["image_status"]=="strict"
    missing_peak = strict and a>0 and max(b, fixed) < .25*a
    reversed_fit = missing_peak and max(b, fixed)<0
    opposite = strict and n("core_high")>5 and n("core_low") < -5
    displaced = strict and n("max_dist_pix")>2 and n("positive_fraction")<.20 and n("stamp_high")>6
    shared = m["controls_pos"] >= 4 and m["controls_pos"] >= .35*m["controls_n"]
    close = n("edge_days") < max(.2, float(r["duration_days"]))
    dip = n("dip_ppm") > max(3000, 2*abs(a))
    aux = any(abs(n(k))>7 for k in ("cx_snr","cy_snr","background_snr"))
    correction = a>0 and n("sap_ppm") < 0
    if pat == "DIP" and dip and n("ratio") <= .5 and n("masked_snr") <= 3 and n("masked_bins") > 0:
        return "FP", pat, f"Masking the deep minimum reduces the fitted excess from {a:.0f} to {n('masked_ppm'):.0f} ppm (local S/N {n('masked_snr'):.1f})."
    if shared and (close or opposite or aux or missing_peak or pat=="COMMON"):
        return "FP", "COMMON", f"{m['controls_pos']} of {m['controls_n']} comparison stars exceed +3 in local S/N at the same center and width."
    if (opposite and (missing_peak or aux or pat in ("OFF","SHIFT","REDUCTION","SKY","COLUMN","GAP"))) and pat!="DIP":
        return "FP", "COLUMN" if pat=="COLUMN" else "SHIFT", "The aperture contains strong positive and negative pixel residuals. " + (
            "The positive peak weakens or reverses in both aperture fits." if missing_peak else
            "The excursion coincides with a centroid or background change." if aux else NAMES[pat])
    if displaced and (missing_peak or aux or pat in ("OFF","SKY","COLUMN","REDUCTION")):
        return "FP", pat if pat in ("COLUMN","SKY") else "OFF", f"The brightest fitted pixel lies {n('max_dist_pix'):.1f} pixels away. Less than 20% of positive difference flux falls inside the aperture."
    if missing_peak and (correction or reversed_fit and (close or aux) or pat in ("REDUCTION","OFF","SHIFT","SKY","COLUMN")):
        return "FP", "REDUCTION", f"Two aperture fits give {b:.0f} and {fixed:.0f} ppm against {a:.0f} ppm in prepared flux. " + (
            "The SAP fit is negative." if correction else "The trigger coincides with an observing boundary." if close else
            "Background or centroid fits also respond." if aux else NAMES[pat])
    if pat == "GAP" and close and (aux or missing_peak or correction):
        return "FP", pat, "The reviewed baseline change lies beside a break or edge. " + (
            "A centroid or background fit also responds." if aux else "The peak is suppressed in both apertures." if missing_peak else "The SAP fit changes sign.")
    if pat == "SPIKE" and n("peak_share") > .65 and missing_peak:
        return "FP", pat, "One bin carries most of the positive residual and both image extractions suppress the signal."
    if pat == "DIP" and dip:
        if not n("masked_bins"):
            return "likely_FP", pat, "A nearby low state complicates the baseline. No bins passed the deep-dip mask."
        if not np.isfinite(n("masked_snr")):
            return "likely_FP", pat, "The brightening adjoins a deep minimum. Masking it leaves insufficient coverage for a decisive refit."
        return "likely_FP", pat, f"The low state may bias the fit. A positive residual survives the mask (local S/N {n('masked_snr'):.1f})."
    if pat in ("TIMING","SHAPE") and (opposite or missing_peak or displaced or shared):
        pat = "SHIFT" if opposite else "REDUCTION" if missing_peak else "OFF" if displaced else "COMMON"
        note = {"SHIFT":"Opposite-sign core residuals suggest image motion.",
                "COMMON":"Several simultaneous comparison fits suggest a shared disturbance.",
                "OFF":"The strongest positive pixel lies outside the aperture.",
                "REDUCTION":"Both aperture fits are much smaller than the prepared-flux fit."}[pat]
        return "likely_FP", pat, note + " The cause remains uncertain."
    if pat == "TIMING" or (pat=="SHAPE" and r["vetting"]=="not retained"):
        return "unresolved", pat, NAMES[pat] + " No secure alternative is assigned."
    return "likely_FP", pat, NAMES[pat] + " Additional evidence is inconclusive."


def table():
    from scripts.search.selection12_single_repeat import short_check
    checks = []
    notes = {x["review_id"]:x for x in read(Path(__file__).with_name("selection12_single_notes.csv"))}
    stats = {r["review_id"]:r for r in read(OUT/"photometry.csv")}
    pix = {r["review_id"]:r for r in read(OUT/"images.csv")}
    dips = {r["review_id"]:r for r in read(CAT/"dip_check.csv")}
    tracks = {r["review_id"]:r for r in read(TRACKS)}
    star = {r["source_id"]:r for r in read(OUT/"stars.csv")}
    meta = {r["label"]:r for r in read(OUT/"sectors.csv")}
    cf = defaultdict(list)
    for x in read(OUT/"controls.csv"):
        cf[x["review_id"]].append(float(x["snr"]))
    rows = []
    for e in events():
        rid, sid = e["review_id"], e["source_id"]
        s, m = star[sid], meta[e["label"]]
        assert stats[rid]["event_id"] == pix[rid]["event_id"] == e["event_id"]
        if rid in tracks:
            assert tracks[rid]["event_id"] == e["event_id"], rid
        v = np.array(cf[rid])
        measured = {**dips.get(rid, {}), **stats[rid], **pix[rid], "controls_n":len(v),
                    "controls_pos":int(sum(v>3)), "controls_neg":int(sum(v< -3))}
        label, pattern, evidence = classify(e, measured, tracks.get(rid,{}).get("track"))
        sel = e["selection"]
        seq = int(rid.split("-")[1])-1
        volume = seq//600+1
        r = dict(review_id=rid, selection=sel, tic_id=e["tic_id"], gaia_dr4_source_id=sid,
                 sector=int(e["sector"]), camera=int(m["camera"]), ccd=int(m["ccd"]),
                 center_btjd=round(float(e["center_btjd"]),8), duration_days=round(float(e["duration_days"]),7),
                 disposition=label, pattern=pattern, evidence=evidence,
                 atlas=f"S{sel}_atlas_{volume}.pdf", page=seq%600//3+1, slot=seq%3+1,
                 prior_decision=e["vetting"], prior_category=e["vetting_category"],
                 batch=e["batch"], product=m["provenance"], flux_column=m["flux_column"],
                 bin_min=round(float(m["search_bin_days"])*1440,3),
                 ra_deg=float(s["ra"]), dec_deg=float(s["dec"]), orbit=s["solution_type"],
                 period_days=float(s["period_days"]), inclination_deg=number(s["inclination_deg"]),
                 inclination_error_deg=number(s["inclination_error_deg"]),
                 score=round(float(e["score"]),4), search_ppm=round(float(e["amplitude_ppm"]),2),
                 image_status=measured["image_status"])
        for k in ("prepared_ppm prepared_snr sap_ppm sap_snr aperture_ppm fixed_sky_ppm edge_days "
                  "dip_ppm peak_share background_snr cx_snr cy_snr offset_pix positive_fraction "
                  "max_delta_eps max_dist_pix min_delta_eps min_dist_pix core_high core_low stamp_high stamp_low "
                  "other_max_snr impact_median").split():
            r[k]=number(measured.get(k))
        for k in ("controls_n controls_pos controls_neg cycles orbit_rows branches usable_n contact_n").split():
            r[k]=int(measured[k])
        for k in ("n_early","n_late","sky_pixels"):
            r[k]=number(measured.get(k))
        r.update(repeat_flag=measured["repeat_flag"]=="True", event_id=e["event_id"],
                 lc_uri=m["uri"], cutout_url=measured.get("cutout_url",""))
        if label == "unresolved" or (label == "likely_FP" and pattern == "VAR"):
            q = short_check(e, r)
            checks.append(q)
            if q["passes"]:
                r.update(disposition="FP", pattern="VAR", evidence=(
                    f"At {q['trial_days']:.4f} d, {q['other_positive']} of {q['other_fits']} other phase-aligned fits reach +3. "
                    f"The Gaia period is {r['period_days']:.2f} d."))
        if rid in notes:
            note = notes.pop(rid)
            assert r["disposition"] == "unresolved" and r["event_id"] == note["event_id"]
            r.update({k: note[k] for k in ("disposition","pattern","evidence")})
        rows.append(r)
    assert not notes
    write_table(CAT/"short_check.csv",checks)
    return rows


if __name__ == "__main__":
    CAT.mkdir(exist_ok=True,parents=True)
    rows = table()
    assert len(rows)==len({r["event_id"] for r in rows})==3310
    for s in (1,2):
        group = [x for x in rows if x["selection"]==s]
        fp = [r for r in group if r["disposition"]=="FP"]
        assert not {r["tic_id"] for r in fp}&KNOWN
        print("Selection", s, len(group), Counter(r["disposition"] for r in group),len({r["tic_id"] for r in fp}),"FP targets")
        print(Counter(x["pattern"] for x in fp),Counter(x["image_status"] for x in group))
        write_table(CAT/f"S{s}_false_positives.csv",fp)
    write_table(CAT/"review.csv",rows)
    write_table(CAT/"false_positives.csv",[r for r in rows if r["disposition"]=="FP"])
    Table(rows=rows).write(CAT/"review.fits",overwrite=True)
    write_table(CAT/"pairs.csv",read(OUT/"pairs.csv"))
