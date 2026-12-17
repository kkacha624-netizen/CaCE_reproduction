# 実行結果の独立検証

指定版のLeanでリポジトリ直下から `lake build` を実行する。各コマンドは不整合があれば非ゼロ終了する。実行環境の真正性やGPU命令は検査していない。出力・トレースは手元だけに置く。

## Greedy

```sh
lake env lean --run formal/Audit.lean history DIR
lake env lean --run formal/Audit.lean decisions DIR
```

DIR は K3 の campaign ディレクトリ。通常は history を使う。decisions は出力未保存の旧K3やデバッグ用で、精度の申告値から合否を再計算する。K2は探索規則が異なるため対象外。

[Replay.lean](../formal/Replay.lean) は search-history.json と chosen.json を読み、基準、後段34層、17ブロック、追加3周以内を再現する。3計測の中央値と記録msを照合してから記録ms順で比較する。初回合格候補は同時間なら元の順序を保ち、既採用層と交わらない上位8件までを追加する。時間が同じ場合は現状維持。各周の候補列・早期停止・履歴長・最終採用行を検査する。roundBest は各周の評価済み合格候補について最小時間を保証する。未評価の組合せや未知の入力への最適性は含まない。

最終ベンチマークは search.json に保存する。旧版で search.json に method と first を含む測定行があり、search-history.json がない場合は、次の手順で連番の trials/*.evidence.json 内に残る trial から履歴を復元する。既存ファイルは上書きしない。連番の欠落や参照の不足があれば回収元を再確認する。復元だけでは合格を意味しない。

```sh
python -m scripts.recover_history DIR
lake env lean --run formal/Audit.lean history DIR
```

旧版の search.json が phase と keys を持つ本来の履歴なら、Leanはそのまま読み込める。

history はさらに trials/serial.evidence.json と連番の各出力を照合する。1試行につき3回中最後の2万行×10クラスを保存。最大差、平均絶対差、CaCEとその誤差、I1の合否を再計算する。検索基準はFP32。全BF16候補が不合格でも履歴自体は合格し得る。最終ベンチマークは別途 Verify.lean で検査する。試行間のファイル書き込みは計測外だが温度等への影響はあり得る。

## GPUトレース

```sh
lake env lean --run formal/Audit.lean aggregate X.trace.json
lake env lean --run formal/Audit.lean profile X.trace.json X.isolated.json
lake env lean --run formal/Audit.lean pipeline profile-4096-fusion.json
```

aggregate は独立したJSONを標準出力に1行ずつ出す。profile は指定ファイルごとに X.json の trace または isolated と比較する。単独再取得がない場合は X.trace.json だけを指定する。PythonはGPU環境での速報集計を継続し、Leanは手元で生イベントを再集計する。

[Profile.lean](../formal/Profile.lean) はCPU注釈、畳み込み件数と入力サイズ、GPUカーネル数、ストリーム数、名前別・種類別の回数と累積時間、稼働時間と内部空白を求める。GPUの開始時刻が推論開始以上、同期終了未満のイベントを全長で数える。CPU注釈がなければ単一のGPU推論注釈に限定する。単独取得は全カーネルが対象。missing は比較が一致しても実測成功ではない。層別External idの対応とGraphの速度判定は対象外。

時刻は十進整数で扱い出力はmsで小数9桁まで。旧集計の大きな絶対時刻とbinary64の丸めを考慮し、稼働・空白時間は (件数+1)×2 ns、最大空白・推論区間は4 ns、それ以外は0.00000001 msまで許容。件数は完全一致。sweepInvariant が証明するのは区間追加時に「稼働＋空白＝全幅」が保存されること。トレースの完全性や集計器全体の証明ではない。

pipeline は独立に計時した5回のGPUイベントと15回の転送・推論・読み戻し・集計・総時間の各中央値を出力する。各回の区間の和を検査し、profile-4096-NAME.json と同じフォルダに NAME-profile.json がある場合にその6指標を比較する。コンパイラやプロファイラの影響が異なるため、トレース時間と通常計時の中央値を同一視しない。

## FP32

[Verifier.lean](../formal/Verifier.lean) の decode_iff は32ビット整数の全域で、decode が k を返すことと binary32Spec の同値を示す。符号1ビット、指数8ビット、仮数23ビット。±0を0とし、非正規数は f、正規数は k×2^(150−e)=(2^23+f)×2^149 を満たす。値は k/2^149。負の非ゼロ、1超、無限、NaNは受理しない。Pythonのビット列抽出やJSON処理はこの定理に含まれない。

## 今後の候補

1. FP32復号後の行列から差分リスト・クラス0の和までを定理で接続し、赤緑の取違えや部分抽出を検査する。
2. 試行ごとの検査ファイルから最終CSV、速度比、順序別中央値、Graphの損益分岐を再構成し、欠測を明示する。
3. CPUの畳み込みとGPUカーネルの対応を独立検査し、重複IDや部分欠測を区別する。
4. データ生成から入力順序・色変換・正規化を検査する。
