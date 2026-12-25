"""Make a short English companion to the web page, using the saved figures."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DEST = Path(__file__).resolve().parents[3] / 'catalogs/tic274625582/pulse'
NAVY, TEAL, GREY = '#162f49', '#006e69', '#405971'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42})


def text(x, y, label, size=10, color=NAVY, bold=False, align='left'):
    return plt.gcf().text(x/612, 1-y/792, label, color=color, fontsize=size, ha=align,
                          va='top', fontweight='bold' if bold else 'normal', linespacing=1.45)


def sheet(page, title):
    f = plt.figure(figsize=(8.5,11), facecolor='white')
    text(38,30,'GAIA DR4   /   TESS     •     SELECTION 6',9,TEAL,True)
    text(574,30,'TIC 274625582     /     SLC',9,TEAL,True,'right')
    text(38,56,title,21,NAVY,True)
    text(38,754,'Gaia DR4 1419782601691058304     ·     25 December 2026',8,GREY)
    text(574,754,f'{page}   /   3',9,TEAL,True,'right')
    for y in (45,741):
        f.add_artist(mpl.lines.Line2D([38/612,574/612],[1-y/792]*2, lw=.6, color='#abc2c7'))
    return f


def plot(name, y, width=536):
    image = plt.imread(DEST/(name+'.png'))
    height = width*image.shape[0]/image.shape[1]
    ax = plt.gcf().add_axes([(612-width)/1224, 1-(y+height)/792, width/612, height/792])
    ax.imshow(image, interpolation='none')
    ax.axis('off')


def save(pdf, f):
    pdf.savefig(f)
    plt.close(f)


def main():
    with (DEST/'positions.csv').open() as src:
        rows = list(csv.DictReader(src))
    assert [r['sector'] for r in rows if r['inside_p95']=='0']==['26','57']
    meta = {'CreationDate':None, 'Title':'TIC 274625582 | Pulse positions and TESS photometry'}
    with PdfPages(DEST/'tic274625582_en.pdf', metadata=meta) as pdf:
        f = sheet(1,'TIC 274625582   ·   Pulse positions')
        text(38,99,'All 12 visits show a positive fitted pulse at the TESS-selected timing. A white dwarf could\nproduce this brightening by gravitational lensing. The source of the light remains uncertain.',11)
        for x, title, value in [(38,'Period','40.755636 d'),(190,'Fitted peak','+318 ± 58 ppm'),
                                (344,'Duration','6.87 h'),(462,'WD mass','0.600 M☉')]:
            text(x,153,title,9,GREY)
            text(x,168,value,12,TEAL,True)
        text(38,194,'The mass assumes a dark companion crossing the center of a 0.968 M☉, 1.282 R☉ star.',9,GREY)
        plot('274625582-field',225)
        text(38,425,'Fig. 1    2MASS J field and offsets from the out-of-pulse position',11,TEAL,True)
        text(38,447,'North is up and east is right. The bar spans one TESS pixel (21″). Outlined markers show the\n12 measured offsets. Dots show 804 artificial pulses, 67 per sector. The last panel enlarges the\ncentral 70″. The reference fit uses a 2.5-pixel radius to isolate the target from a bright field star.\nThe excess fits search the full 9 × 9 detector stamp.',10)
        text(38,527,'What can the images distinguish?',13,NAVY,True)
        text(38,553,'Ten offsets lie within the 95th percentile of the corresponding artificial pulse offsets. The two\nexceptions are Sectors 26 and 57. In Sector 57 the fit reached the stamp boundary. Two close\nneighbors at 8.33″ and 11.15″ remain unresolved in the TESS photometry.',10)
        text(38,618,'The offsets in Sectors 23, 57 and 84 point toward a brighter star near the edge of the stamps.\nOmitting these sectors at fixed timing gives +282 ± 65 ppm. This check uses the same data\nas the original search and cannot confirm the source independently.',10)
        text(38,690,'The injection percentiles describe the scatter of the position measurements. They do not measure the\nprobability that a pulse is spurious. The self-lensing candidate classification remains provisional.',9,GREY)
        save(pdf,f)
        f = sheet(2,'The pulse and the secondary eclipse')
        text(38,99,'The orbit places the opposite conjunction 20.39 days after the pulse, at phase 0.50037.\nThe pixel fit gives −9 ± 62 ppm at that time. No secondary eclipse is detected.',11)
        plot('conjunctions',153)
        text(38,540,'Fig. 2    Local light curves at the two conjunctions',11,TEAL,True)
        text(38,563,'Shading marks the predicted windows. Pale points show sector means in one-hour bins. Dark\npoints show their mean and standard error. We removed a local linear trend from each visit and\nfitted four field components in the pixel reduction. The two simple aperture photometry (SAP)\nproducts share TESS exposures with the pixel fit. Gaps and quality flags affect the coverage.',10)
        text(38,650,'The peak on page 1 uses the original pulse template at 12 visits. These local profiles require\nadditional baseline coverage and use half-hour samples from the separate pixel and aperture\nchecks. Each pair of panels shares a vertical scale.',10,GREY)
        save(pdf,f)
        f = sheet(3,'Orbital phase and individual offsets')
        plot('sap_phase',96)
        text(38,329,'Fig. 3    Simple aperture photometry over the full orbit',11,TEAL,True)
        text(38,352,'Phase zero is the pulse at BTJD 835.67467. We removed one linear trend per sector and averaged\n17 sectors in 220 phase bins. QLP and TESS-SPOC supply 17,101 and 16,327 half-hour samples.',9.5)
        text(38,402,'Table 1    Measured offsets and artificial pulse scatter',11,TEAL,True)
        columns = [(79,'Sector'),(179,'BTJD'),(245,'East (″)'),(318,'North (″)'),(390,'Offset (″)'),(465,'95th (″)'),(570,'Coverage')]
        for x,key in columns:
            text(x,428,key,9,GREY,True,'right')
        for i,r in enumerate(rows):
            line = [r['sector'], f"{float(r['center_btjd']):.5f}",
                    *(f"{float(r[k]):.2f}".replace('-', '−') for k in
                      ('east_arcsec','north_arcsec','radius_arcsec','injection_p95_arcsec')),
                    'Supplementary' if r['supplemental']=='1' else 'Standard']
            for (x,_),value in zip(columns,line):
                text(x,447+17*i,value,9,NAVY,r['inside_p95']=='0','right')
        text(38,671,'Bold rows exceed the sector’s 95th percentile. Supplementary injections reproduce gaps in the data.\nBTJD is BJD (TDB) minus 2,457,000. The selected period differs from the Gaia-only prediction.\nData sources include Gaia DR4, OpenOrbit v2.4, TESS, QLP, TESS-SPOC and 2MASS via CDS.',9,GREY)
        save(pdf,f)


if __name__ == '__main__':
    main()
