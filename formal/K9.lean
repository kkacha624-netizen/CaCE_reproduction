import K8
namespace K9

def misses (xs : List Nat) := (xs.filter (· ≥ 190000000)).length
theorem rate (xs : List Nat) :
    100 * misses xs ≤ xs.length ↔ 99 * xs.length ≤ 100 * (xs.length - misses xs) := by
  have h : misses xs ≤ xs.length := List.length_filter_le _ _
  omega

def goal (p q r bad n : Nat) :=
  decide (p < 185000000 ∧ q < 187000000 ∧ r < 190000000 ∧ 100*bad ≤ n ∧ n > 0)
theorem goal_iff (p q r : Nat) (xs : List Nat) :
    goal p q r (misses xs) xs.length = true ↔
      p < 185000000 ∧ q < 187000000 ∧ r < 190000000 ∧
      99*xs.length ≤ 100*(xs.length-misses xs) ∧ xs.length > 0 := by
  simp [goal, rate]

theorem rank (n : Nat) (h : 0 < n) :
    ∀ p ∈ [50,95,99], K4.rankIndex n p < n ∧
      K4.rankIndex n p * 100 < n*p ∧ n*p ≤ (K4.rankIndex n p+1)*100 := by
  intro p hp
  simp at hp
  unfold K4.rankIndex
  rcases hp with rfl | rfl | rfl <;> omega

theorem faster (a b : Nat) :
    b < a ↔ 0 < (a:Int) - b := by omega

-- A 32x32 grid of 8x8 tiles, masked to 28x28.
def coord (tile lane : Nat) := (tile/4*8+lane/8,tile%4*8+lane%8)
theorem cover (y x : Nat) (hy : y < 28) (hx : x < 28) :
    y/8*4+x/8 < 16 ∧ coord (y/8*4+x/8) (y%8*8+x%8) = (y,x) := by
  simp [coord]
  omega
theorem unique (a b i j : Nat) (hi : i < 64) (hj : j < 64)
    (e : coord a i = coord b j) : a=b ∧ i=j := by
  simp [coord] at e
  omega
theorem interior (a i d : Nat) (hi : i < 64) (hd : d < 9)
    (h : 1 ≤ a/4 ∧ a/4 ≤ 2 ∧ 1 ≤ a%4 ∧ a%4 ≤ 2) :
    let p := coord a i
    1 ≤ p.1+d/3 ∧ p.1+d/3 ≤ 28 ∧ 1 ≤ p.2+d%3 ∧ p.2+d%3 ≤ 28 := by
  simp [coord]
  omega

theorem pack (o c d : Nat) (ho : o < 16) (hc : c < 16) (hd : d < 9) :
    let i := (d*16+c)*16+o
    i < 2304 ∧ (i%16*16+i/16%16)*9+i/256 = (o*16+c)*9+d := by
  dsimp
  omega

theorem weighted (a b c d : Nat) (h : a ≤ c) (k : b ≤ d) :
    4*a+b ≤ 4*c+d := by omega
example : 16*5=80 ∧ 2*16*5=160 ∧ 6*2*51=612 ∧
    K4.rankIndex 612 99=605 := by decide
example : goal 182124000 184028000 186178000 0 612 = true := by decide
example : goal 182124000 184028000 186178000 7 612 = false := by decide
end K9
