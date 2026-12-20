"""Download the public release as data. Never run third-party programs."""
from acquire import *
repo='Belzedar94/tess-gaia-dr4-double-self-lensing-candidates'
if __name__=='__main__':
    run({'skydex.html':'https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates',
         'skydex-release.json':f'https://api.github.com/repos/{repo}/releases/tags/v1.0.0',
         'skydex-tree.json':f'https://api.github.com/repos/{repo}/git/trees/v1.0.0?recursive=1',
         'skydex-v1.0.0.zip':f'https://codeload.github.com/{repo}/zip/refs/tags/v1.0.0'},2)
