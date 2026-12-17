# 03 最後のバッチを目で確かめる

[README](../../README.md) の pairs=33、batch=7 を題材に、各バッチの開始と終了を半開区間で表示する小さな CLI を作る。実際のエンジンとの一致は未証明とする。

1. Bounds.lean で自然数 n と正の幅 b、開始位置 s < n に対し、終了位置 e = min (s+b) n が s < e かつ e ≤ n を満たすことを証明する。lake env lean practice/03-batches/Bounds.lean で確認する。
2. Lean の #eval で (33,7)、割り切れる (14,7)、幅が大きい (3,7)、空の (0,7) の区間列を出し、照合用に残す。
3. test_batches.py に幅ゼロでのエラー終了と標準出力の照合を書く。次に batches.py を実装し python practice/03-batches/batches.py 33 7 を試す。最後は [28,33) になる。
4. python -m unittest discover -s practice/03-batches で確認する。一区間の証明と、列全体に欠落や重複がないことの違いを説明できれば完了。

<details><summary>ヒント</summary>

Lean では omega を試す。列の生成には List.range n から b の倍数だけを選ぶ方法がある。Python は range の第3引数を使う。終了位置を切り詰め忘れると、どの入力がバグを見逃すだろうか。
</details>
