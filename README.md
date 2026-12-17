# CaCE再現実験および独自指標の研究

**Siriusハッカソン版**　[現地の実行手順・実測結果](docs/sirius.md) ｜ 高負荷版は `--sirius` でColored-MNIST × ResNet-100を選択。独自二乗指標は保留。

**BARS基本版**　BARS画像で全結合3層を学習し、同じ形状を赤と緑で推論します。逐次版とバッチ版を比較し、クラス0の有限標本GT-CaCEと性能をJSONに出力します。論文の実験条件の完全再現は未達です。

[実行手順](#使い方) ・ [仕様](specs/inference.md) ・ [数式](formal/metrics.md) ・ [設計判断](docs/adr.md) ・ [測定結果](docs/benchmark.md) ・ [レビュー](docs/review.md)

## 概要
このリポジトリは、[CaCE原論文](https://arxiv.org/abs/1907.07165)で定義されているCaCEの計算指標の再現および利用しやすいようアプリケーション化を行うリポジトリである。
また、CaCEを基にした独自指標についての研究も行う。

### CaCEとは
以下は文献[1, Section 3, p. 3]および文献[1, Section 3.1, p. 3,4]を要約したものである。

CaCEとは分類モデルが実際に利用している概念を特定するための指標であり、絶対値が大きいほど影響度が高い。
特定の概念に介入し、分類器の出力ベクトルの期待値の差を調べる。BARSでは文献[1] §5に従い、全標本でクラス0（水平）の予測確率を使う。

例として画像分類を基にする。

このとき、CaCEの計算式は以下である。
#### 扱う概念が二値で表される場合

$CaCE(C_n,f) = E_g[f(I)|do(C_n=1)] - E_g[f(I)|do(C_n=0)]$

- $I$：画像 
- $C_n$：インデックス$n$の概念
- $g$：概念などから画像が生成される過程
- $f$：利用する分類モデル 
- $do(C_n=k)$：$C_n$の値を指定した値$k$に変更する操作（介入）
- $E_g[f(I)|do(C_n=k)]$：介入後の画像分布におけるモデル出力の平均

#### 扱う概念がN-wayカテゴリカル概念変数で表される場合
この場合、正負の影響が相殺され、絶対値が小さくなってしまう場合もある。

$CaCE(C_0, f, b) = \frac{1}{N}\sum\limits_{n\in{\{N\}}\backslash\{b\}}(E_g[f(I)|do(C_0=n)] - E_g[f(I)|do(C_0=b)])$

- $b$：概念の基準となる値

補足：N-wayカテゴリカル概念変数はN種類の値のいずれかを取る変数。多値版は今後の対象。

### 再現の対象・範囲
まず、画像の生成過程を直接制御できるデータを対象に、GT-CaCE(データ生成過程に正確に介入できる際に算出されたCaCE)の計算とその性質の検証を行う。具体的な再現の対象は以下である。

1. BARSによる交絡の有無の比較(文献[1, Section 3.2])
2. BARSによる交絡度合いの変更(文献[1, Section 5.1])
3. Colored-MNIST[2]による多値概念の評価(文献[1, Section 5.2])
4. 正の因果効果の診断(文献[1, Section 5.5])
5. 因果効果がない場合の診断(文献[1, Section 5.5])
6. 分類器の複雑さによる比較(文献[1, Section 5.2])
7. COCO-Miniplaces(BAM dataset[3]を基にしたデータ)による高次元画像の評価(文献[1, Section 5.3])

VAE-CaCE(介入を生成モデルを用いて近似して算出したCaCE)は本段階の再現対象に含めない。直接介入が難しいデータでは、計算されたCaCEはあくまで推定値となってしまい推定誤差の検証が必要となる点や画像生成モデルが実際の生成過程を正しく近似できているかという点を考慮しなければならないためである。そのため、まずGT-CaCEのみを検証する。

### 独自指標とは

以下の二乗式は研究案で、原論文のCaCEとは区別する。初版では算出しない。特に二値の平均差を二乗しても、平均時に生じた標本間の相殺は解消できない。

CaCEでは扱う概念の影響度を、正負を考慮して扱っているため判断への影響度が打ち消されてしまい、判断にとても影響しているはずの概念のCaCEの値が打ち消されてしまうことがあると考えられている。
そのため、扱うCaCEの各概念の値毎の値を二乗することで、単純に大きさのみで比較できる手法を提案する

##### 扱う概念が二値で表される場合

$CaCE(C_n,f) = (E_g[f(I)|do(C_n=1)] - E_g[f(I)|do(C_n=0)])^2$

##### 扱う概念がN-wayカテゴリカル概念変数で表される場合

$CaCE(C_0, f, b) = \frac{1}{N}\sum\limits_{n\in{\{N\}}\backslash\{b\}}(E_g[f(I)|do(C_0=n)] - E_g[f(I)|do(C_0=b)])^2$


## 使い方

**データ復元**　リポジトリ直下で下記のPYTHONPATHを設定後、`python -m cace.prepare` でMNISTテスト画像を取得する。持ち込み先では `python -m cace.prepare --check` で検査する。BARSと着色画像、モデル重みは各実行時に生成される。参考JPEGはローカル資料。詳細は[持ち込み準備](docs/sirius.md)。

GitHub Actionsはpushとpull requestで、Linux CPU版とWindows CUDA版のPython依存関係を解決し、PyPIの既知の脆弱性情報と照合する。検出または監査失敗で該当ジョブが失敗する。Siriusの施設提供ROCm、OSパッケージ、GPUドライバー、Leanはこの監査の範囲外。

2026-12-14の固定一覧 `requirements.txt` の事前監査では、`torch 2.8.0`、`filelock 4.2.4`、`setuptools 78.1.0` に計44件の報告があった（同一IDの重複を含むツール出力）。現在のCPU・CUDAプロファイルでは3パッケージの固定版を更新済み。過去の性能値は旧環境の記録。

ルートで実行。Linux CPU用の例（Python 3.12、Leanはelanでlean-toolchainを使用）。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
export PYTHONPATH=src OMP_NUM_THREADS=1
lake build
python tests/conformance/check.py
python -m unittest discover -s tests -v
python -m cace
```

現在のWindows CUDA 13.0版は新しいターゲットディレクトリに構築する。Pythonのパスは手元の3.12に合わせる。

```powershell
$py = "$env:APPDATA\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
uv --no-cache --system-certs pip install --index-strategy unsafe-best-match --target .deps-cu130 --python $py -r requirements-cuda.txt
$env:PYTHONPATH=".deps-cu130;src"
$env:OMP_NUM_THREADS="1"
& $py -m unittest discover -s tests -v
& $py -m cace --device cuda
& $py -m cace.prepare
& $py -m cace --device cuda --sirius --pairs 64 --batch 128
```

実測環境はWindowsの仮想環境ランチャーとLeanが起動できず、Python本体と .deps を直接使用。Lean検査はWSL上でリポジトリ直下から `lake build && PYTHONPATH=src python3 tests/conformance/check.py` を実行。NumPy未導入の警告が出るが計算にNumPyは使わない。

出力の `batch.cace` が緑平均−赤平均、`max_abs` が全画像・両クラスの最大絶対誤差。GPUの選び方と測定範囲は[ベンチマーク](docs/benchmark.md)を参照。

## フォルダ構成

```
CaCE-reproduction
├── README.md
├── specs/   機能ごとの仕様書
├── formal/  数理的妥当性の確認・元論文との比較
├── src/　　 ソースコードファイル　
├── tests/　 テスト
├── docs/    specsにいれるもの以外の書類
├── .github/
```

## 参考資料・データ・モデル
BARSのほか、性能測定用にMNISTテスト画像を着色し、独自構成のResNet-100を使用可能。以下の外部データ・モデルは将来計画を含む。
### 論文
[1] Yash Goyal, Amir Feder, Uri Shalit, Been Kim, ["Explaining Classifiers with Causal Concept Effect (CaCE)"](https://arxiv.org/abs/1907.07165v2), arXiv:1907.07165v2, 2019. (CaCE原論文)

[2] Byungju Kim, Hyunwoo Kim, Kyungsu Kim, Sungjin Kim, Junmo Kim, ["Learning Not to Learn: Training Deep Neural Networks with Biased Data"](https://arxiv.org/abs/1812.10352v2), arXiv:1812.10352v2, 2018. (Colored Mnist原論文)

[3] Mengajiao Yang, Been Kim, ["Benchmarking Attribution Methods with Relative Feature Importance"](https://arxiv.org/abs/1907.09701v2), arXiv:1907.09701v2, 2019. (BAMの提案論文)

#### BibTeX
<details>
<summary>BibTeXを閲覧する</summary>

```bibtex
@article{DBLP:journals/corr/abs-1907-07165,
  author       = {Yash Goyal and
                  Amir Feder and
                  Uri Shalit and
                  Been Kim},
  title        = {Explaining Classifiers with Causal Concept Effect (CaCE)},
  journal      = {CoRR},
  volume       = {abs/1907.07165},
  year         = {2019},
  url          = {https://doi.org/10.48550/arXiv.1907.07165},
  doi          = {10.48550/ARXIV.1907.07165},
  eprinttype   = {arXiv},
  eprint       = {1907.07165},
  timestamp    = {Thu, 01 Oct 2026 11:05:49 +0200},
  biburl       = {https://dblp.org/rec/journals/corr/abs-1907-07165.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}

@article{DBLP:journals/corr/abs-1812-10352,
  author       = {Byungju Kim and
                  Hyunwoo Kim and
                  Kyungsu Kim and
                  Sungjin Kim and
                  Junmo Kim},
  title        = {Learning Not to Learn: Training Deep Neural Networks with Biased Data},
  journal      = {CoRR},
  volume       = {abs/1812.10352},
  year         = {2018},
  url          = {https://doi.org/10.48550/arXiv.1812.10352},
  doi          = {10.48550/ARXIV.1812.10352},
  eprinttype   = {arXiv},
  eprint       = {1812.10352},
  timestamp    = {Thu, 01 Oct 2026 11:13:49 +0200},
  biburl       = {https://dblp.org/rec/journals/corr/abs-1812-10352.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}

@article{DBLP:journals/corr/abs-1907-09701,
  author       = {Mengjiao Yang and
                  Been Kim},
  title        = {{BIM:} Benchmarking Attribution Methods with Relative Feature Importance},
  journal      = {CoRR},
  volume       = {abs/1907.09701},
  year         = {2019},
  url          = {https://doi.org/10.48550/arXiv.1907.09701},
  doi          = {10.48550/ARXIV.1907.09701},
  eprinttype   = {arXiv},
  eprint       = {1907.09701},
  timestamp    = {Thu, 01 Oct 2026 11:05:47 +0200},
  biburl       = {https://dblp.org/rec/journals/corr/abs-1907-09701.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```

</details>

### 利用したデータ
MNIST画像の入手手順と検証値は[実行ガイド](docs/sirius.md)を参照。
詳細は`specs\datasets.md`に記載する
- Colored Mnist
  - 関連論文：[2]
  - 入手先：
  - 取得方法：
  - 取得日：

- BAM
  - 関連論文：[3]
  - 入手先：
  - 取得方法：
  - 取得日：

### 利用したモデル

通常のBARSでは全結合3層分類器を学習する。Sirius向けのColored-MNISTでは固定初期重みのResNet-100で推論性能を測る。モデル構成、学習条件、原論文との差分は [モデル仕様](specs/models.md) を参照。

## Leanで実行結果を検査する

上記の環境設定後、リポジトリ直下で実行する。Pythonのテストにも、指定版のLeanと `lake build` が必要。

```sh
lake build
python -m cace --pairs 33 --batch 7 --evidence run.evidence.json
lake env lean --run formal/Verify.lean run.evidence.json
lake env lean --run formal/Verify.lean summary docs/results/cpu.json
```

新規の `*.evidence.json` に各方式の最終出力の全クラスをFP32ビット列で保存する。出力先は毎回変え、共有・コミットしない。検査はファイルを複数指定できる。エラーは非ゼロ終了。成功時の表示は次の通り。

|表示|意味|
|---|---|
|FULL|逐次とバッチの全件を照合。最適化版がある場合はそれも検査|
|PARTIAL|バッチ・最適化版の全件を集計し、逐次は表示された対数のみ照合|
|SUMMARY ONLY|既存JSONの件数・平均差・誤差・時間等の整合性のみ。確率を復元した検証はできない|
|K3 consistent, I1=true/false|K3の個別測定で再計算と記録が一致。false は精度不合格であり採用不可|

K3の `python -m scripts.campaign` は計測区間外に検査ファイルを自動出力する。正常完走時は5設定×2方式×3出力と、探索後・融合・Graphの計10方式×2順序で計50ファイル。中間探索と各反復すべての出力は含まない。出力分の保存容量と総実行時間が増える。Leanは回収後の手元で実行する。

[定理](formal/Verifier.lean) の accept_iff は差のリストとCaCE差の分子を受け取り、整数判定がI1の両条件と同値であることを証明する。agrees_iff は報告値との許容差1e-12を検査する。 [検証器](formal/Verify.lean) はFP32を共通分母 2^149 の整数に復号し、赤・緑ごとの第0クラスの和からCaCEを計算する。報告値は小数点以下100桁まで扱う。入力JSONの真正性、復号器・集計実装全体と仕様の対応、GPUが指定の重みで実際に計算したことは証明の対象外。

### K3の探索とプロファイルを手元のLeanで検証する

下記の `DIR` を回収した campaign ディレクトリに置き換える。コマンドと保証範囲は[検証手順](docs/verification.md)を参照。

```sh
lake build
lake env lean --run formal/Audit.lean history DIR
lake env lean --run formal/Audit.lean profile DIR/profile-4096-fusion.trace.json
```

## ハッカソン当日の準備

[持ち込みZIPの作成、プロファイリング、性能比較](docs/field.md) を参照。
