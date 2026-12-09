# TIC 272090787 の主星の等時線フィット

Gaia DR4 RVS の分光温度、表面 [Fe/H] の弱い制約、2MASS の Ks、Gaia DR4 の連星視差を用いた jaxstar.mistfit（MIST v1.2）の結果。主星が Ks の光を支配すると仮定した。[実行済みノートブック](TIC272090787.ipynb)

## 入力と誤差

- **分光**　Gaia RVS（GSP-Spec）較正温度 **5588 ± 100 K**（外部誤差）を採用。カタログの16–84%区間は 5568–5618 K。表面 [Fe/H] は合意した **+0.50 ± 0.50 dex** のガウス尤度とした。これは金属過剰側を緩く優先する近似で、RVS の鉄組成は +0.446［−0.225, +0.474］dex。較正済み [M/H] は +0.301 dex で、RV の金属量フラグ `vradM = 2` は Medium Quality 基準を外れる。RVS の log g は図中の比較値に用いた。[対象行](inputs/gaia_dr4.csv) · [Gaia の品質フラグ](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu8par/sec_cu8par_apsis/ssec_cu8par_apsis_gspspec.html)
- **視差**　Gaia DR4 `gaia_source` の代表値は約79.57日周期の位置天文解 `Orbital` と一致する。`parallax − tentative_parallax_bias` = 8.084252 − (−0.058549) = **8.142801 ± 0.006051 mas**。ゼロ点を固定し、軌道解の形式誤差を用いた。[NSS の各軌道解](inputs/nss_orbit.csv) · [Gaia の補正規約](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html)
- **Ks**　2MASS J07425931−7711196 の **8.999 ± 0.019 mag**（測光品質 AAA）は TIC とも一致する。Gaia XP の小さな減光補正 A_Ks = 0.004 mag を固定し、フィットには **8.995 ± 0.019 mag** を使用した。XP 由来の温度・金属量は尤度に含めていない。[2MASS 原典](inputs/twomass.tsv) · [TIC 照合](inputs/tic.csv)
- **モデル**　MIST v1.2（回転率0.4、太陽スケールの組成、UBVRIplus）の同梱グリッドを使用。年齢 0.01–13.8 Gyr、初期 [Fe/H] は −1.0～+0.5 dex、EEP は 202–600。表面 [Fe/H] にガウス尤度、初期 [Fe/H] に上限がかかる。開始値は +0.25 dex。格子の SHA-256、質量と距離の prior、NUTS 設定は notebook と実行記録に保存した。[実行記録](posterior/run.json)

## 光度曲線・RV フィットで主星の質量・半径・有効温度を事前分布として使う場合の推奨値

| 主星の量 | MIST 中央値［16–84%］ | 推奨する独立ガウス prior（平均 ± 1σ） |
|---|---:|---:|
| 現在質量 (M☉) | 0.949［0.877–0.999］ | **0.95 ± 0.08** |
| 半径 (R☉) | 0.906［0.896–0.918］ | **0.91 ± 0.04** |
| 有効温度 (K) | 5558［5456–5656］ | **5588 ± 100** |

表の推奨幅は系統差を見込んだ総誤差。質量・半径には、MIST の68%区間の広い側と、外部精度の目安（質量5%、半径4%）の大きい方を使い、0.01太陽単位に切り上げた。今回は質量の幅を MIST 区間、半径の幅を外部精度が決める。温度には RVS の観測値と採用した外部誤差を用いる。[Tayar et al. 2022](https://doi.org/10.3847/1538-4357/ac4bbc) · [推奨 prior の CSV](posterior/lc_rv_priors.csv)

MIST 内の相関は ρ(M, R) = +0.03、ρ(M, Teff) = −0.20、ρ(R, Teff) = −0.71。独立ガウスは系統差込みの概算で、MIST 内の相関は NetCDF の同一サンプルの `star_mass`、`radius`、`teff` で扱える。[同時事後サンプル](posterior/posterior.nc)

## 金属量への感度と比較

表面 [Fe/H] の事後分布は **+0.050［−0.146, +0.220］dex** で、観測と等時線を合わせて得た値。鉄組成の尤度を外して他の条件をそろえた再フィットでは、質量中央値は **0.949 → 0.921 M☉**、半径は **0.9064 → 0.9053 R☉**、年齢は **3.67 → 5.17 Gyr**。主結果の年齢区間も 1.01–8.19 Gyr と広い。[両フィットの分位点](experiments/feh_sensitivity/comparison.csv) · [制約を外したチェーン](experiments/feh_sensitivity/posterior/posterior.nc)

Gaia FLAME（XP）の質量は 1.031［0.999–1.060］M☉、半径は 0.939［0.918–0.956］R☉。NSS が等時線推定（IsocLum_A0map）から採用した主星質量は 0.851［0.794–0.915］M☉。[Gaia FLAME の対象行](inputs/gaia_dr4.csv) · [NSS の対象行](inputs/nss_masses.csv)

主フィットは4チェーン × 5000サンプル、発散0、主要量の最大 R̂ = 1.0069、最小 bulk ESS = 937。グリッド上で抽出した5領域すべてにチェーンが到達した。[全分位点](posterior/intervals.csv) · [収束診断](posterior/diagnostics.json) · [等時線図](isochrones.png) · [corner](corner.png) · [trace](trace.png) · [モード探索](mode_check.png)

## 再現

Python 3.12 の環境で `python -m pip install -r requirements.txt` を実行し、その環境のカーネルで直下の notebook を上から実行する。既定では同梱チェーンから図表を再生成する。NUTS を再実行するには最初のセルの `output` に新しいディレクトリを指定する。鉄組成の感度比較は `python experiments/feh_sensitivity/run.py` で再生成できる。公開カタログのスナップショット、Gaia の ADQL、MAST のリクエスト、VizieR の照会 URL、MIST グリッドを同梱した。[入力](inputs/) · [依存環境](requirements.txt)
