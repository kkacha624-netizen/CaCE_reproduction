# BARS 推論ベースライン　2026-12-12

旧版の記録。旧件数抽選はコミット 0029a29 で再現可能。現在の固定件数版とSirius向けの手順は[こちら](sirius.md)。以下の --heavy は旧MLP比較用。例えば旧偏りあり結果は現在の既定値では再現しない。

Windows、Python 3.12.15、PyTorch 2.8.0+cu128、RTX 5070 Ti、ドライバー621.01。CPU演算は1スレッド。seed 42。各行のリンク先に全試行の秒数、入力と重みのSHA-256、条件、両色の平均、誤差を保存した。

|実行|枚数|バッチ|逐次 枚/秒|バッチ 枚/秒|バッチのピーク bytes|最大確率差|
|---|---:|---:|---:|---:|---:|---:|
|[CPU 偏りあり](results/cpu.json)|1024|128|32,000|498,612|対象外|1.19e-7|
|[GPU 等確率](results/balanced.json)|1024|128|9,444|882,530|13,774,848|8.15e-10|
|[GPU 偏りあり](results/biased.json)|1024|128|9,512|814,638|13,774,848|2.79e-9|
|[GPU 高負荷](results/heavy.json)|8192|128|8,795|421,716|118,750,720|2.98e-8|
|[GPU 高負荷](results/heavy512.json)|8192|512|9,019|576,090|131,330,560|5.96e-8|

高負荷の入力・重みのハッシュは両行で一致した。128から512に増やすとスループットは約1.37倍、ピーク割当は約12.6 MB増えた。全5件で逐次版とのCaCE絶対差は最大4.63e-9。高負荷版は未学習なのでその値は数値一致の検査にだけ使う。

学習ありでは、水平・垂直各256枚中の赤は等確率指定で112・130枚、0.9/0.1指定で218・30枚。GPUのクラス0の効果は順に +0.000112、−0.085947。後者は赤平均0.556438、緑平均0.470491。単一seedの簡易生成器による結果で、交絡の一般的な効果や論文表の再現を示すものではない。

## 測定手順

各方式を1回ウォームアップし、逐次→バッチの順で各3回測定。全画像数を壁時計時間の中央値で割った。GPU同期、Python呼び出し、softmax、出力連結・有限性検査を含む。学習、生成、デバイスへの事前配置、結果のCPU転送と指標集計は除外。ピークはPyTorchの最大割当量で、常駐入力とモデルを含む。デバイス全体の使用量や予約済みメモリは含めない。短時間の測定で、他プロセスやクロックの影響を分離していない。

READMEの環境で以下を実行し、標準出力を新規ファイルに保存する。エラー時は記録を採用しない。

```bash
python -m cace
python -m cace --device cuda --red 0.5 0.5
python -m cace --device cuda
python -m cace --device cuda --heavy --pairs 4096
python -m cace --device cuda --heavy --pairs 4096 --batch 512
```

## Siriusでの初回確認（未実施）

[イベント案内](https://www.ccs.tsukuba.ac.jp/hackathon261216/)を参照。利用許可のある計算ノードで施設指定のROCm対応PyTorchを使用。Windows用依存一覧は適用しない。ジョブ投入・モジュール名は施設の案内を優先する。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1
python -c 'import torch; print(torch.__version__,torch.version.hip,torch.cuda.get_device_name()); assert torch.version.hip and torch.cuda.is_available()'
python -m unittest discover -s tests -v
python -m cace --device cuda --pairs 33 --batch 7
for b in 64 128 256 512 1024; do
  python -m cace --device cuda --heavy --pairs 4096 --batch "$b" --repeat 10 || exit 1
done
```

ROCm版でもPyTorchのデバイス指定は cuda。hip欄と機器名を確認する。同一機内で比較し、入力・モデルのハッシュが違う場合は条件を調べる。ハッシュ対象はtorch.save形式なので直列化の違いでも変化しうる。デバイス間の全要素一致は別途検証が必要。次は計測順を交替し、プロファイラで行列積・起動・同期の寄与を切り分ける。
