import Checks
namespace K4

structure Point where
  ids : List Nat
  ns : Nat
  prob : Int
  effect : Int
  passed : Bool
  deriving Inhabited

def eligible (p : Point) := p.passed && !p.ids.isEmpty
def dominates (a b : Point) : Bool :=
  a.ns ≤ b.ns && a.prob ≤ b.prob && a.effect ≤ b.effect &&
    (a.ns < b.ns || a.prob < b.prob || a.effect < b.effect)

def frontier (ps : List Point) :=
  let good := ps.filter eligible
  good.filter fun b => !(good.any fun a => dominates a b)

theorem frontier_iff (ps : List Point) (b : Point) :
    b ∈ frontier ps ↔ b ∈ ps ∧ eligible b = true ∧
    ∀ a ∈ ps, eligible a = true → dominates a b = false := by
  simp [frontier, List.mem_filter, List.any_eq_true, and_assoc]
  intro _
  exact and_comm

theorem transitive (a b c : Point)
    (ab : dominates a b = true) (bc : dominates b c = true) :
    dominates a c = true := by
  simp [dominates] at *
  omega

def ranked (ps : List Point) := ps.mergeSort (fun a b => a.ns ≤ b.ns)
def keep (n : Nat) (ps : List Point) := (ranked (frontier ps)).take n

theorem beamBound (n : Nat) (ps : List Point) : (keep n ps).length ≤ n := by
  simp [keep]
  omega

theorem beamValid (n : Nat) (ps : List Point) (b : Point) (h : b ∈ keep n ps) :
    eligible b = true := by
  have m : b ∈ ranked (frontier ps) := List.mem_of_mem_take h
  have k : b ∈ frontier ps := by simpa [ranked] using m
  exact ((frontier_iff ps b).mp k).2.1

theorem budget (r parents moves : Nat) (hr : r ≤ 2) (hp : parents ≤ 4)
    (hm : moves ≤ 8) : 52 + r * (parents * moves) ≤ 116 := by
  have h := Nat.mul_le_mul hr (Nat.mul_le_mul hp hm)
  omega

-- Weighted sum over 9 offsets and 16 channels, exact integer arithmetic.
def channelDot (patch weight : Nat → Int) :=
  ((List.range 16).map fun c => patch c * weight c).sum

theorem appendSum (a b : List Int) : (a ++ b).sum = a.sum + b.sum := by
  induction a with
  | nil => simp
  | cons i xs ih => simp [ih, Int.add_assoc]

theorem convAsDots (x w : Nat → Nat → Int) (offsets : List Nat) :
    (offsets.flatMap fun d => (List.range 16).map fun c => x d c * w c d).sum =
    (offsets.map fun d => channelDot (x d) (fun c => w c d)).sum := by
  induction offsets with
  | nil => rfl
  | cons d ds ih => simp only [List.flatMap_cons, appendSum, List.map_cons, List.sum_cons, ih]; rfl

theorem tap (d : Nat) (hd : d < 9) :
    d / 3 < 3 ∧ d % 3 < 3 ∧ d / 3 * 3 + d % 3 = d := by omega

theorem tileIndex (p t : Nat) (hp : p < 784) (ht : t = 64 ∨ t = 128) :
    p / t < (784 + t - 1) / t ∧ p % t < t ∧ (p / t) * t + p % t = p := by
  rcases ht with rfl | rfl <;> omega

theorem uniqueOutput (a b i j t : Nat) (ht : t = 64 ∨ t = 128)
    (hi : i < t) (hj : j < t) (eq : a*t+i = b*t+j) : a = b ∧ i = j := by
  rcases ht with rfl | rfl <;> omega

theorem address (n c y x : Int) (hn : 0 ≤ n ∧ n < 4096) (hc : 0 ≤ c ∧ c < 16)
    (hy : 0 ≤ y ∧ y < 28) (hx : 0 ≤ x ∧ x < 28) :
    0 ≤ (n*16+c)*784+y*28+x ∧ (n*16+c)*784+y*28+x < (n+1)*12544 ∧
    (n+1)*12544 < 2147483648 := by omega

theorem weightAddress (out c d : Nat) (ho : out < 16) (hc : c < 16) (hd : d < 9) :
    (out*16+c)*9+d < 2304 := by omega

def rankIndex (n pct : Nat) := (n*pct+99)/100-1
theorem nearest (n pct : Nat) (hn : 0 < n) (hp : 0 < pct) (hm : pct ≤ 100) :
    rankIndex n pct < n ∧ rankIndex n pct * 100 < n*pct ∧
    n*pct ≤ (rankIndex n pct + 1)*100 := by
  have pos := Nat.mul_pos hn hp
  have le := Nat.mul_le_mul_left n hm
  unfold rankIndex
  omega
example : [50,95,99].map (rankIndex 51) = [25,48,50] := by decide

theorem target (total stage targetTime num den : Int) :
    (total-stage)*num + stage*den < targetTime*num ↔
    (total-targetTime)*num < stage*(num-den) := by
  simp only [Int.sub_mul, Int.mul_sub]
  omega

example : (212788-200000)*6 < (86470 : Int)*(6-5) := by decide

#print axioms frontier_iff
#print axioms convAsDots

theorem pad (x : Int → Int → Int) (y z : Int)
    (h : y < 0 ∨ 28 ≤ y ∨ z < 0 ∨ 28 ≤ z) :
    (if 0 ≤ y ∧ y < 28 ∧ 0 ≤ z ∧ z < 28 then x y z else 0) = 0 := by
  split <;> first | omega | rfl

theorem pairImproves (a b x y : Nat) (h : x < a) (k : y < b) :
    max x y < max a b := by omega

theorem outlier (t m : Nat) : 10*t > 11*m ↔ t > (11*m)/10 := by omega

theorem selectionLimit (ps : List Point) : (keep 8 ps).length + 2 ≤ 10 := by
  have h := beamBound 8 ps
  omega

example : (4096 : Nat) * 16 * 784 = 51380224 := by decide
example : (3616 : Nat) * 16 * 784 = 45359104 := by decide

def improves (baseline variant : Nat) (ok : Bool) :=
  ok && variant < baseline

theorem stable_iff (b₁ b₂ x₁ x₂ : Nat) (p q : Bool) :
    (improves b₁ x₁ p && improves b₂ x₂ q) = true ↔
      p = true ∧ q = true ∧ x₁ < b₁ ∧ x₂ < b₂ := by
  simp [improves, and_assoc, and_left_comm, and_comm]

theorem candidateKey (i : Nat) (h : i < 34) :
    35 ≤ 35 + i/2 ∧ 35 + i/2 ≤ 51 ∧
    (35+i/2-35)*2+i%2 = i := by omega
end K4
