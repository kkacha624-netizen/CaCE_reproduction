import K4

namespace K5

def grid := [32,64,128,256].flatMap fun t =>
  [2,4,8].flatMap fun w => [1,2,3].map fun s => [t,w,s]

example : grid.length * 2 = 72 := by decide
example : grid.Nodup := by decide
example : 20000 / 4096 = 4 ∧ 20000 % 4096 = 3616 := by decide

theorem cover (p t : Nat) (hp : p < 784) (ht : t ∈ [32,64,128,256]) :
    p/t < (784+t-1)/t ∧ p%t < t ∧ (p/t)*t + p%t = p := by
  simp at ht
  rcases ht with rfl | rfl | rfl | rfl <;> omega

theorem unique (a b i j t : Nat) (ht : t ∈ [32,64,128,256])
    (hi : i < t) (hj : j < t) (h : a*t+i = b*t+j) : a=b ∧ i=j := by
  simp at ht
  rcases ht with rfl | rfl | rfl | rfl <;> omega

theorem invariantSum (x w : Nat → Nat → Int) (p t : Nat)
    (hp : p < 784) (ht : t ∈ [32,64,128,256])
    (atPos : Nat → Nat → Nat → Int) (hx : x = atPos p) :
    ((List.range 9).flatMap fun d => (List.range 16).map fun c =>
      atPos (p/t*t+p%t) d c * w c d).sum =
    ((List.range 9).map fun d => K4.channelDot (x d) (fun c => w c d)).sum := by
  rw [(cover p t hp ht).2.2, ← hx]
  exact K4.convAsDots x w _

def score (full tail : Nat) := 4*full + tail

theorem weighted (a b c d : Nat) :
    score a b < score c d ↔ a+a+a+a+b < c+c+c+c+d := by
  unfold score
  omega

def winner (xs : List Nat) := xs.min?

theorem minimum (xs : List Nat) (t : Nat) :
    winner xs = some t ↔ t ∈ xs ∧ ∀ s ∈ xs, t ≤ s := by
  exact List.min?_eq_some_iff Nat.le_refl (fun a b => by omega) (fun a b c => by omega)

theorem prefixIndex (i : Nat) (hi : i < 32) :
    3+i/2 < 19 ∧ (3+i/2-3)*2+i%2=i ∧ (3*(i%2)=0 ∨ 3*(i%2)=3) := by omega

def parent (p q : Bool) (ids : List Nat) :=
  p && q && !ids.isEmpty && ids.length ≤ 8 && ids.all (· < 34)

theorem parent_iff (p q : Bool) (ids : List Nat) :
    parent p q ids = true ↔ p = true ∧ q = true ∧ ids ≠ [] ∧ ids.length ≤ 8 ∧
      ∀ i ∈ ids, i < 34 := by simp [parent, and_assoc]

-- Nonnegative integer error units, with supplied local bounds.
def bound (e : Nat) (layers : List (Nat × Nat)) : Nat :=
  layers.foldl (fun a l => l.1*a+l.2) e

theorem propagation (a b : Nat) (ls : List (Nat × Nat)) (h : a ≤ b) :
    bound a ls ≤ bound b ls := by
  induction ls generalizing a b with
  | nil => exact h
  | cons l ls ih => exact ih _ _ (Nat.add_le_add_right (Nat.mul_le_mul_left l.1 h) _)

theorem residual (e f l eps : Nat) (h : f ≤ l*e+eps) :
    e+f ≤ (1+l)*e+eps := by rw [Nat.add_mul, Nat.one_mul]; omega

theorem target (ns : Nat) : ns < 200000000 ↔ 100000*ns < 20000*1000000000 := by omega
#print axioms invariantSum
#print axioms minimum
def picks := [[2,16,17,18,19],[2,6,7,16,17],[2,9,16,17],[2,3,16,17],[2,16,17],[2],[3],[10]]

def moves (ps : List (List Nat)) : List (List Nat) :=
  let raw := ps.flatMap fun p =>
    let adds := [[0,1],[4,5],[14,15],[20,21],[22,23],[16,17,20],[10],[3]] ++ ps
    (adds.map (p ++ ·)) ++ (p.map (fun i => p.erase i)) ++
      (p.map (fun i => p.erase i ++ [(i+2)%34]))
  (raw.map (fun ids => ids.eraseDups.mergeSort)).eraseDups.filter
    (fun ids => parent true true ids && !picks.contains ids)

theorem moveValid (ps : List (List Nat)) (ids : List Nat) (h : ids ∈ moves ps) :
    ids ≠ [] ∧ ids.length ≤ 8 ∧ ∀ i ∈ ids, i < 34 := by
  unfold moves at h
  have g := List.mem_filter.mp h
  have k := g.2
  simp only [Bool.and_eq_true] at k
  exact ((parent_iff _ _ _).mp k.1).2.2

example : parent true true [2,3,16,17,18,19] = true := by decide
end K5
