# 01 実験条件を一行で読む

[CPU 集計例](../../docs/results/cpu.json) の options を開き、比較したい三項目を探す。集計値の正しさは判定しない。

1. test_show.py に unittest で、正常な辞書と batch が欠けた辞書のテストを書く。後者では欠けたキー名が分かる例外を期待する。
2. show.py に辞書を受け取る format_options とファイルを読む main を分けて実装する。
3. python -m unittest discover -s practice/01-options を実行する。次に python practice/01-options/show.py docs/results/cpu.json で「device=cpu pairs=512 batch=128」と出れば完了。

<details><summary>ヒント</summary>

json.load と pathlib.Path.open を使う。必須キーは角括弧で読む。get で欠損を None にした場合、どのテストが失敗するか試そう。テストから import したときに main が走らないようにする。
</details>
