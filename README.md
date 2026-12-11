# CaCE再現実験および独自指標の研究

## 概要
このリポジトリは、[CaCE原論文](https://arxiv.org/abs/1907.07165)で定義されているCaCEの計算指標の再現および利用しやすいようアプリケーション化を行うリポジトリである。
また、CaCEを基にした独自指標についての研究も行う。

### CaCEとは
以下は文献[1, Section 3, p. 3]および文献[1, Section 3.1, p. 3,4]を要約したものである。

CaCEとは分類モデルが実際に利用している概念を特定するための指標であり、絶対値が大きいほど影響度が高い。
特定の概念の状態を固定し、モデルの正解ラベルの予測確率の差で確認する。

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

補足：N-wayカテゴリカル概念変数とは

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

CaCEでは扱う概念の影響度を、正負を考慮して扱っているため判断への影響度が打ち消されてしまい、判断にとても影響しているはずの概念のCaCEの値が打ち消されてしまうことがあると考えられている。
そのため、扱うCaCEの各概念の値毎の値を二乗することで、単純に大きさのみで比較できる手法を提案する

##### 扱う概念が二値で表される場合

$CaCE(C_n,f) = (E_g[f(I)|do(C_n=1)] - E_g[f(I)|do(C_n=0)])^2$

##### 扱う概念がN-wayカテゴリカル概念変数で表される場合

$CaCE(C_0, f, b) = \frac{1}{N}\sum\limits_{n\in{\{N\}}\backslash\{b\}}(E_g[f(I)|do(C_0=n)] - E_g[f(I)|do(C_0=b)])^2$


## 使い方
実装に合わせて追記予定

## フォルダ構成
実装に合わせて追記予定

## 参考資料・データ・モデル
実装に合わせて追記予定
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