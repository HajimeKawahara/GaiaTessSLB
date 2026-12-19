"""Build the site from the dated MCEG catalog and the observation plots."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pages import generate
from snapshot import RELEASE

project = 'Gaia DR4 – TESS pulse search'
release = RELEASE
version = release.rsplit('.',1)[0]
language = 'en'
html_theme = 'basic'
templates_path = ['_templates']
html_static_path = ['_static']
exclude_patterns = ['_build','_generated','README.md']
html_copy_source = False
html_show_sourcelink = False
html_show_sphinx = False
html_use_index = False
html_permalinks = False


def setup(app):
    app.connect('builder-inited',generate)
