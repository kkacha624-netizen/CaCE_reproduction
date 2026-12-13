# Siriusで初めに動かすもの

[CaCE §5.2](https://arxiv.org/pdf/1907.07165)で検討されたColored-MNIST × ResNet-100を使用。COCO-Miniplacesより素材が小さく、オフラインの計算ノードでも実画像を使える。今回の目的は推論性能の比較。MNISTの先頭64件を赤・緑にした128枚、固定初期値の100層、10出力という暫定条件で、原論文の学習・色分布・多値CaCEの再現は含めない。

## 持ち込み準備

ネット接続のある端末のリポジトリ直下で実行。データはGit対象外。施設の手順で圧縮ファイルを計算環境の data/ に配置する。

```bash
export PYTHONPATH=src
python -m cace.prepare
python -m cace.prepare --check
```

Windows PowerShellでは最初に `$env:PYTHONPATH="src"` を設定する。Python 3.12標準ライブラリだけで[公開MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz)を取得し、検証後に保存する。取得先ではハードリンク対応のファイルシステムを使う。再実行時は既存ファイルを検査して再利用する。破損時は別の空ディレクトリを `--data-dir` で指定する。持ち込み後は計算ノードで `--check` によりオフライン検査できる。
期待値は `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6`。実行時にも照合する。2026-12-13取得。

## 単一MI300Aの割当後

施設指定のROCm版PyTorchを有効化する。PyTorchのデバイス名はcuda。まず小規模で動作を確認し、次に同一モデル・入力で16/32/64/128を測る。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
python -m cace --device cuda --sirius --pairs 5 --batch 3 --repeat 1
bash scripts/sirius.sh data
```

スクリプトはHIPを確認し、実行ごとに runs/ に新規ディレクトリを作る。失敗時は途中で停止。入力・モデルのハッシュが一致する場合のみ一覧を表示する。割当、モジュール名、データ転送方法は現地の指示を優先する。

## 組み合わせの変更

```bash
python -m cace --dataset bars --model mlp --red 0.9 0.1
python -m cace --dataset bars --model resnet100 --pairs 17 --batch 7
python -m cace --dataset colored-mnist --model mlp --pairs 17 --batch 7
python -m cace --dataset colored-mnist --model resnet100 --pairs 64 --batch 128
```

GPUでは各行に `--device cuda` を追加する。最後の組み合わせが `--sirius`。外部データの場所は `--data-dir`。旧 `--heavy` は過去の幅4096 MLP専用。学習ありは通常のBARS × MLPのみ。その他のcaceはクラス0の数値検査に限定する。差し替えは [workloads.py](../src/cace/workloads.py) のloadとbuildで行い、推論・計測・集計を共用する。

## RTX 5070 Tiでの検証（12月13日）

PyTorch 2.8.0+cu128、FP32、seed 42。各1回準備後3回の中央値。同期・出力検査込み、転送と前処理を除く。全確率と診断値の逐次版との差を絶対誤差1e-5で検査した。

|実行記録|条件|結果|
|---|---|---|
|[32](sirius/sirius32.json)・[128](sirius/sirius128.json)|Colored-MNIST × ResNet-100、64対|2,471・11,754枚/秒。両実行の最大確率差は2.24e-8以下|
|[MLP](sirius/digit-mlp.json)・[ResNet](sirius/bars-resnet.json)|他の2組、17対、バッチ7|端数を含むGPU実行|
|[等比](sirius/equal.json)・[偏りあり](sirius/fixed.json)|BARS × MLP、512対、赤128/128枚と230/26枚|クラス0の緑−赤は +0.000074 と −0.187178|

バッチ32測定中はCPUテスト等と重なり、逐次速度も約67〜113枚/秒と変動。速度比や最適値の主張には再測定が必要。学習結果は単一seed。旧データの無作為抽選と今回の固定件数で学習標本が変わる。Sirius上の動作・性能は未検証。

## 12月13日レビュー後の再測定

基準コミット `7fda04d`。CPUは `python -m pip install -r requirements-cpu.txt`、Windows CUDAは `python -m pip install -r requirements-cuda.txt`。Siriusは施設提供のROCm版PyTorchを使用し、上記スクリプトでHIP・GPUを確認する。施設の実バージョンは初回実行のJSONで確認する。GPU割当条件とドライバーはジョブ記録に添える。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
python -m cace --sirius --device cuda --pairs 17 --batch 7 --repeat 2 --order batch-first
BATCHES="128 256 512" bash scripts/sirius.sh data --mode benchmark --pairs 1024 --check-pairs 8 --warmup 5 --repeat 15
```

第1引数はデータディレクトリ、以降はCLIオプション。既定compareは全件を照合し逐次・バッチ両方を測る。benchmarkは逐次推論を計時外で先頭8対（既定、8対未満なら全件）に限定。最終試行の対応行でmax_absとeffect_errorを計算し、checked_pairsに検査数を記録。batch.caceは全件で算出。計時はモデル、softmax、連結、有限値検査、同期を含み、生成、転送、集計を除く。callsは1試行あたりのモデル呼び出し数。

RTX 5070 Ti、ドライバー621.01。CPUテスト終了後、同一Pythonプロセスで[全17対](recheck/compare.json)を確認後、各条件を順番に測定した。3条件で入力・重みのハッシュ一致。全件確認と各部分確認の最大確率差はいずれも約1.49e-8。

|バッチ|呼び出し数|枚/秒（時間中央値から換算）|時間の母標準偏差÷中央値|
|---|---:|---:|---:|
|[128](recheck/128.json)|16|11,937|8.05%|
|[256](recheck/256.json)|8|16,857|4.29%|
|[512](recheck/512.json)|4|21,574|1.73%|

単一デバイス、固定順の結果。Siriusの速度と最適バッチサイズは現地で再評価する。

### 依存関係の更新（12月14日）

CPU・CUDAはtorch 2.13.0、filelock 4.5.3、setuptools 84.1.0に固定。Windows CUDAはcu130。過去の測定値は当時の環境を記録しており、スループット比較ではPyTorchとGPUランタイムの版もそろえる。

Siriusでは施設提供のROCm PyTorchを使用する。PyTorch公式は2.13.0のLinux向けROCm 7.1・7.2ビルドを案内している。施設のドライバーとMI300Aへの対応を確認し、施設指定の組み合わせで選定する。CPU・CUDA向けrequirementsをROCm環境に適用するとtorchのビルドが置き換わるため、施設環境でHIPを確認してから既存の動作確認コマンドを実行する。CIの監査はCPU・CUDAの解決結果を対象とし、施設提供パッケージの監査・実機実行は別途確認する。[PyTorch公式配布一覧](https://pytorch.org/get-started/previous-versions/)
