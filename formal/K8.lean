import K7
namespace K8

-- One image, flattened spatial index s.
def swap (x width height : Nat) := x%width*height+x/width
theorem layout (c s C S : Nat) (hc : c < C) (hs : s < S) :
    swap (swap (c*S+s) S C) C S = c*S+s := by
  obtain ⟨a,b⟩ := K6.bijection c s S hs
  obtain ⟨d,e⟩ := K6.bijection s c C hc
  simp only [swap,a,b,d,e]

theorem trim {α β : Type} (f : α → β) (xs tail : List α) :
    ((xs ++ tail).map f).take xs.length = xs.map f := by simp
example : 4096*4+3616 = 20000 ∧ 3616+480 = 4096 := by decide

theorem counts (chunks : List (List Nat)) :
    K6.exceeding chunks.flatten = (chunks.map K6.exceeding).sum := by
  induction chunks with
  | nil => rfl
  | cons x xs ih => simp [K6.exceeding] at * <;> omega

def winner (xs : List Nat) := xs.foldr min 1000000000000
theorem meets (xs : List Nat) (t : Nat) (h : t ≤ 1000000000000) :
    winner xs < t ↔ ∃ x ∈ xs, x < t := by
  induction xs with
  | nil => simp [winner, Nat.not_lt.mpr h]
  | cons a xs ih =>
    change min a (winner xs) < t ↔ _
    rw [show min a (winner xs) < t ↔ a < t ∨ winner xs < t by omega, ih]
    simp

def repeatPass (xs : List Nat) := xs.length == 6 && xs.all (· < 190000000)
theorem repeatPass_iff (xs : List Nat) :
    repeatPass xs = true ↔ xs.length = 6 ∧ ∀ x ∈ xs, x < 190000000 := by
  simp [repeatPass]

theorem stable (a b x y : Int)
    (gap : (x-a).natAbs + (y-b).natAbs < (a-b).natAbs) :
    (a < b ∧ x < y) ∨ (b < a ∧ y < x) := by omega

-- Sum of squared deviations scaled by n² when n = length and m = sum.
theorem centered (xs : List Int) (n m : Int) :
    ((xs.map fun x => (n*x-m)*(n*x-m))).sum =
    n*n*(xs.map fun x => x*x).sum - 2*n*m*xs.sum + (xs.length:Int)*m*m := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons,ih,List.length_cons,Int.natCast_add,Int.natCast_one]
    simp only [Int.sub_mul,Int.mul_sub,Int.add_mul,Int.mul_add,Int.one_mul]
    simp only [show (2:Int) = 1+1 by decide, Int.add_mul, Int.one_mul]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    omega
end K8
