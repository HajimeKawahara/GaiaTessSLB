# TIC 382044802 の主星の質量・半径・温度

GALAH DR4 の分光測定、2MASS の Ks、Gaia DR4 の連星解の補正視差を使った MIST v1.2 等時線フィット。白色矮星の Ks 光は無視できると仮定した。[実行済みノートブック](TIC382044802.ipynb)

## 入力と誤差

- **GALAH DR4 allstar** の Teff = 6523 ± 100 K、表面 [Fe/H] = −0.053 ± 0.10 dex を使用した。この星のカタログ誤差は 67 K、0.057 dex。GALAH と FGK ベンチマーク星・APOGEE との温度差はそれぞれ +21 ± 92 K、−8 ± 78 K なので、温度への追加ゼロ点補正は 0 K とし、個々の星の外部誤差を 100 K とした。[Fe/H] の外部散布は 0.061–0.067 dex で、解析法への依存も見込んで 0.10 dex を採用した。視差情報を使う GALAH log g は図中の比較値とした。[Buder et al. 2025, §6.2](https://doi.org/10.1017/pasa.2025.26) · [GALAH 入力行](inputs/galah_allstar.csv)
- **Gaia DR4** の位置天文・分光連星解（AstroSpectroSB1）に `parallax − tentative_parallax_bias` を適用した。4.259170 − (−0.058951) = **4.318121 ± 0.005590 mas**。1σ は軌道解の形式誤差で、暫定ゼロ点は固定した。[Gaia の補正規約](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html) · [Gaia 入力行](inputs/gaia_dr4.csv)
- **2MASS** の Ks = 8.947 ± 0.023 mag に GALAH の A_Ks = 0.000 mag を適用した。参考に Gaia GSP-Phot の A_Ks は 0.0051 mag。[2MASS 照合](inputs/tic_crossmatch.tsv)

## 光度曲線・RV フィットで主星の質量・半径・有効温度を事前分布として使う場合の推奨値

| 主星の量 | MIST 中央値［16–84%］ | 推奨する独立ガウス prior（平均 ± 1σ） | 誤差の根拠 |
|---|---:|---:|---|
| 現在質量 (M☉) | 1.321［1.289–1.361］ | **1.32 ± 0.07** | 主系列星・準巨星での進化モデル間差の目安約5%を採用。 |
| 半径 (R☉) | 1.601［1.579–1.624］ | **1.60 ± 0.06** | 半径の外部較正精度約4%を参考に、総幅を3.75%とした。 |
| 有効温度 (K) | 6528［6429–6633］ | **6523 ± 100** | GALAH の観測温度と冒頭の外部比較に基づく。 |

推奨幅は系統差を見込んだ**総誤差**。半径の幅には、角直径とボロメトリックフラックスの較正に由来する文献の目安を使った。光度一定なら 100 K は半径の約3.1%に相当し、採用した 0.06 R☉ とも整合する。[Tayar et al. 2022](https://doi.org/10.3847/1538-4357/ac4bbc) · [推奨 prior の CSV](posterior/lc_rv_priors.csv)

MIST 内での相関係数は ρ(M, R) = −0.37、ρ(M, Teff) = +0.54、ρ(R, Teff) = −0.62。モデル間の系統差の相関は未較正なので、上表では独立ガウスで近似する。MIST 内の相関を扱いたい場合は、保存したチェーンの同じ行から `star_mass`、`radius`、`teff` を取り出す。いずれの使い方でも、元の4観測量はこの制約に含まれている。[同時事後サンプル](posterior/posterior.nc)

## 結果と再現

4チェーン × 5000サンプル、発散0、主要量の最大 R̂ は 1.0011 未満。年齢は 2.40［1.99–2.78］Gyr。チェーンが訪れなかった 16–18 Myr の領域は、同じモデルを全事前範囲で独立に積分して確認した。100 Myr 未満の事後確率は約0.004%。[全分位点](posterior/intervals.csv) · [収束診断](posterior/diagnostics.json) · [積分の検算](experiments/mistfit_mode_check/replicates.csv)

Gaia DR4 の NSS 主星質量は 1.317［1.234–1.399］M☉、FLAME（XP）の半径は 1.608［1.553–1.669］R☉ で、いずれも今回の MIST 区間と重なる。NSS の主星質量も等時線推定を用いている。[Gaia のカタログ値](inputs/gaia_dr4.csv)

**図**　[等時線](isochrones.png) · [corner](corner.png) · [trace](trace.png) · [モード探索](mode_check.png)

Python 3.12 の解析環境で `python -m pip install -r requirements.txt` を実行し、その環境を Jupyter のカーネルに選んでノートブックを上から実行する。既定では同梱のチェーンから表と図を生成する。NUTS から再計算するには、最初のセルで `output` を新しい空ディレクトリに設定する。入力行・照会文・MIST グリッドはリポジトリに同梱した。[実行設定](posterior/run.json) · [入力ファイル](inputs/) · [旧フィットの退避先](archive/2026-12-08_galah_parallax/)
