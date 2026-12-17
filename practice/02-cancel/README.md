# 02 逆向きのペアで相殺する

[CaCE.lean](../../formal/CaCE.lean) の delta を読み、(2,5) と (5,2) の差を手で足す。Cancel.lean に次の命題を書き、まず未解決のゴールを見る。

~~~lean
import CaCE
open CaCE

example (xs : List Row) : total (xs ++ xs.map Prod.swap) = 0 := by
  skip
~~~

空リストと負の値を含む例を #eval で調べてから、任意のリストについて証明する。lake env lean practice/02-cancel/Cancel.lean が sorry なしで通り、整数の証明から FP32 の丸めについて何が言えないか説明できれば完了。

<details><summary>ヒント</summary>

#check CaCE.split と #check CaCE.reverseSign で等式の向きを見る。rw で外側の連結から順に書き換え、残った整数式に omega を試す。
</details>
