# Sirius 実験手順

## 持ち込み

[施設での準備](sirius.md)に従い、施設のROCm版PyTorchと割り当てられた単一MI300Aを使う。ZIPにはコード、仕様、テスト、測定JSON、HTML、MNISTテスト画像、VERSION、SHA-256一覧を含める。PythonとPyTorchは実行先で用意する。配布用ZIPは手元のリポジトリ直下で、復元済みデータとコミット済みファイルから作成する。

```bash
export PYTHONPATH=src
python -m cace.prepare --check
python -m cace.bundle --output sirius-kit.zip
```

計算環境に転送し、新規ディレクトリに展開する。

```bash
unzip sirius-kit.zip -d experiment
cd experiment
sha256sum -c CHECKSUMS.sha256
export PYTHONPATH=src OMP_NUM_THREADS=1
python -m cace.prepare --check
python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())'
python -m cace --sirius --device cuda --pairs 17 --batch 7 --repeat 2
```

## 最適化前後の測定

```bash
BATCHES="128 256 512" bash scripts/sirius.sh data --mode benchmark --pairs 1024 --check-pairs 8 --warmup 5 --repeat 15
```

スクリプトが表示する runs/ 以下の保存先を記録する。1回に1つの変更を適用し、同じ条件で再測定する。ZIP展開後に手で編集した場合、VERSIONは元の版を指すので差分と変更名を別途記録する。ジョブID、ドライバー、割当条件を実験ノートに残す。

## プロファイリング

```bash
mkdir -p runs
python -m cace --sirius --device cuda --pairs 64 --batch 128 --mode benchmark --trace runs/trace.json
```

計時完了後、別の1試行でtorch.profilerを起動する。Chrome Trace対応ビューアでtransfer（入力配置）、predict（全層・softmax・連結・有限値検査）、sync（明示同期）、readback（CPU回収）、contrast（クラス0の集計）を検索する。predict内の畳み込み、BatchNorm、ReLU、加算はATenイベントを参照。有限値検査にも同期が含まれる。CPU区間とGPUカーネルは重なるため単純加算できない。GPUイベントの取得可否はランタイム・権限に依存する。トレースには端末固有情報が含まれ得るので手元で扱う。出力は新規パスを指定する。

## 結果比較

```bash
python -m cace.report --baseline docs/rtx213 --output baseline.html
python -m cace.report --baseline docs/recheck --candidate docs/rtx213 --batches 128 256 512 --output versions.html
```

現地では各ディレクトリを対応する測定先に置き換える。Python標準ライブラリで完結し、生成HTMLはオフラインで閲覧できる。benchmark形式だけを集計し、両側のバッチ集合を照合する。比較対象には同じ入力・モデルのハッシュ、画像数、データ型、検査数、反復・準備回数が必要。シリアライズの版差でもハッシュは変わり得る。誤差欄は各環境内の逐次版との比較であり、異なるGPU間の全要素の一致は別途検証する。旧版との比較にはライブラリ更新、測定順、機器状態の影響を含む。

## 12月14日　4項目の準備

[全9条件](rtx213.html) ｜ [旧環境との共通3条件](versions.html) ｜ [元JSON](rtx213/)

Windows 11、RTX 5070 Ti、ドライバー621.01、Python 3.12.15、PyTorch 2.13.0+cu130。既存版99805a5の推論コードを読み込んだ同じプロセスで128、512、32、256、16、1024、64、8、1の順に実行した。CPUテストとプロファイラは別の時間帯に実行した。デスクトップ共用環境で外部負荷は制御していない。最大速度は256の22,636枚/秒。単一順序での結果であり、機器間比較には再計測が必要。

各条件はColored-MNIST × ResNet-100、FP32、seed 42、1,024対、ウォームアップ5回、15試行。各条件で先頭8対を逐次照合した。最大確率差は2.24e-8以下。全件の逐次照合は別途compareで行う。

GPUトレースは上記64対、バッチ128で取得。5つのCPU区間、GPUカーネル649件、転送4件を確認。aten::conv2dとaten::batch_normは各99件。トレースのCPU時間は計装負荷を含む。生トレースはローカルのruns/に保存する。
