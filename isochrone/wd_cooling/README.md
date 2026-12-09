# 伴星白色矮星の冷却年齢

各図は左が TIC 272090787、右が TIC 382044802。横軸は WD の冷却年齢、縦軸は WD の有効温度で、全パネルの表示範囲をそろえた。

| 図 | 観測点の横座標 | PNG | PDF |
|---|---|---|---|
| 補正なし | 主星の等時線年齢 | [PNG](WD_cooling_uncorrected.png) | [PDF](WD_cooling_uncorrected.pdf) |
| 補正あり | 主星の等時線年齢 − WD 前駆星の寿命 | [PNG](WD_cooling_corrected.png) | [PDF](WD_cooling_corrected.pdf) |

| 天体 | 等時線年齢（Gyr） | 前駆星の初期質量（M☉） | 前駆星寿命（Gyr） | 補正後の点（Gyr） | 観測中心質量・温度でのトラック冷却年齢（Gyr） | 図 |
|---|---:|---:|---:|---:|---:|---|
| TIC 272090787 | 3.67［1.01, 8.19］ | 1.85 | 1.59 | 2.08 | 0.98–1.07 | [PNG](TIC272090787_cooling.png) · [PDF](TIC272090787_cooling.pdf) |
| TIC 382044802 | 2.40［1.99, 2.78］ | 5.32 | 0.103 | 2.30 | 1.10–1.30 | [PNG](TIC382044802_cooling.png) · [PDF](TIC382044802_cooling.pdf) |

曲線間の範囲は WD の質量・温度を中心値に固定して求めた。TIC 272090787 の冷却曲線は 8735 K で約1 Gyrに集まり、前駆星の補正を含めた年齢幅に入る。TIC 382044802 の中心温度 12695 K では3系列とも補正点より若い。温度を下側の 10433 K にすると、同じ中心質量で Montréal 厚水素層は 2.00 Gyr、BaSTI は 2.50 Gyr になる。[モデル別の数値表](cooling_ages.csv)

## 冷却曲線と質量幅

各線は指定された中心 WD 質量における C/O 核の3系列。Montréal は Bédard et al. (2020) の厚い水素層（質量比 10⁻⁴）と薄い水素層（10⁻¹⁰）。BaSTI-IAC は Salaris et al. (2022) の水素大気、Cassisi et al. (2007) の熱伝導不透明度、配布系列 Z02 を用いた。各天体の帯は Montréal 厚水素層で WD 質量を指定値の ±1σ の範囲で動かしたときに曲線が通る範囲。TIC 382044802 についても核組成は C/O に固定した。[Montréal の進化系列](https://www.astro.umontreal.ca/~bergeron/CoolingModels/) · [BaSTI-IAC 配布元](http://basti-iac.oa-abruzzo.inaf.it/wdmodels.html) · [Salaris et al. 2022](https://doi.org/10.1093/mnras/stab3359)

各質量の冷却分枝で log(有効温度) に対して log(冷却年齢) を線形補間し、同じ有効温度で log(冷却年齢) を WD 質量に対して線形補間した。曲線は各配布元の冷却時計を使い、外挿は行わない。

## 観測点と前駆星補正

WD の温度と質量には指定値を用いた。主星の等時線年齢は、各天体の MIST フィットで得た4チェーン × 5000個の同時事後サンプルから年齢を取り出した。縦の誤差棒は指定された非対称誤差、補正なしの図の横の誤差棒は等時線年齢の16–84パーセンタイル。[WD の入力値](inputs/companions.csv) · [年齢サンプルの出典とチェックサム](inputs/age_sources.csv)

補正ありの図の点は **主星の年齢中央値 − 中心 WD 質量から求めた前駆星寿命**。Cummings et al. (2018, 式4–6) の MIST 版初期–最終質量関係を逆算し、MIST v1.2（[Fe/H] = 0、[α/Fe] = 0、初期回転率 0.4）の前主系列から post-AGB の最高温度までの年齢を前駆星寿命とした。終端が最高温度に達していないトラックを除き、残る質量格子間で log(初期質量)–log(寿命) を補間した。この補正は単独星相当の進化を仮定する。連星相互作用・合体、初期–最終質量関係の散布や係数誤差は含めていない。[Cummings et al. 2018](https://arxiv.org/abs/1809.01673) · [MIST](https://mist.science/model_grids.html) · [使用した寿命表](inputs/progenitor_lifetimes.csv)

補正ありの横誤差棒は、WD 質量のガウス誤差と主星の年齢事後分布から独立にサンプリングし、年齢差の16–84パーセンタイルを取ったもの。年齢と WD 質量の共分散は不明なのでゼロとした。経験式と寿命表の両方の範囲に入った標本は TIC 272090787 で94.9%、TIC 382044802 で98.9%。TIC 272090787 の差の中央値と区間は **1.50［−1.52, 6.18］Gyr** で、採用標本の32.7%で前駆星寿命が系の年齢を超える。負の差も区間の計算に含め、対数軸の左に出る下端を矢印で示した。TIC 382044802 の差は **2.30［1.88, 2.68］Gyr**。[全分位点と採用範囲](age_comparison.csv)

## 再現

このディレクトリで `python compare_cooling.py` を実行すると同梱の入力だけで補正前後の比較図・各天体の図（PNG・PDF）と2枚の数値表を生成する。使用環境は Python 3.12、NumPy 2.5.3、pandas 3.0.6、Matplotlib 3.11.2。元モデルの再取得・表抽出は `python prepare_models.py /tmp/wd-model-cache`。配布アーカイブの URL と SHA-256 はスクリプトに記録した。[作図コード](compare_cooling.py) · [モデル取得・抽出コード](prepare_models.py)
