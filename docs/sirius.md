# Siriusで初めに動かすもの

[CaCE §5.2](https://arxiv.org/pdf/1907.07165)で検討されたColored-MNIST × ResNet-100を使用。COCO-Miniplacesより素材が小さく、オフラインの計算ノードでも実画像を使える。今回の目的は推論性能の比較。MNISTの先頭64件を赤・緑にした128枚、固定初期値の100層、10出力という暫定条件で、原論文の学習・色分布・多値CaCEの再現は含めない。

## 持ち込み準備

ネット接続のある端末のリポジトリ直下で実行。データはGit対象外。施設の手順で圧縮ファイルを計算環境の data/ に配置する。

```bash
mkdir -p data
curl -fLsS https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz -o data/t10k-images-idx3-ubyte.gz
sha256sum data/t10k-images-idx3-ubyte.gz
```

Windowsでは `curl.exe` と `Get-FileHash data/t10k-images-idx3-ubyte.gz` を使用。期待値は `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6`。実行時にも照合する。2026-12-13取得。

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
