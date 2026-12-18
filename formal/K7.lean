import K6
namespace K7
set_option maxRecDepth 4096
set_option exponentiation.threshold 2048

-- Exact arithmetic, BN scale already computed.
theorem residual (z m a b skip : Int) :
    max 0 (skip + ((z-m)*a+b)) = max 0 (z*a+(b-m*a)+skip) := by
  rw [Int.sub_mul]
  omega

def diff (p : Int × Int) := p.2-p.1
theorem aggregate (xs : List (Int × Int)) :
    (xs.map diff).sum = (xs.map Prod.snd).sum - (xs.map Prod.fst).sum := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons, ih, diff]
    omega

theorem blocks (parts : List (List Int)) :
    (parts.map List.sum).sum = parts.flatten.sum := by
  induction parts with
  | nil => rfl
  | cons p ps ih => simp only [List.map_cons,List.sum_cons,List.flatten_cons,K4.appendSum,ih]

theorem pairChunk (i : Nat) (h : i < 10000) :
    i+10000 < 20000 ∧ (i+10000)/4096 < 5 ∧
    (i+10000)/4096*4096+(i+10000)%4096=i+10000 ∧ i/4096 < 5 := by omega

theorem chunk (i : Nat) (h : i < 20000) :
    i/4096 < 5 ∧ i%4096 < (if i/4096 = 4 then 3616 else 4096) ∧
    i/4096*4096+i%4096=i := by split <;> omega

-- Stream order and event waits are hypotheses, not GPU semantics.
theorem safeReuse (copyStart ready compute finish : Nat → Nat)
    (waitCopy : ∀ j, copyStart j ≤ ready j ∧ ready j ≤ compute j)
    (waitRead : ∀ j, finish j ≤ copyStart (j+2))
    (ordered : ∀ i j, i ≤ j → copyStart i ≤ copyStart j)
    (i j : Nat) (earlier : i < j) (same : i%2 = j%2) :
    finish i ≤ copyStart j ∧ ready j ≤ compute j := by
  exact ⟨Nat.le_trans (waitRead i) (ordered _ _ (by omega)),(waitCopy j).2⟩

theorem signStable (v x : Int) (bound : (x-v).natAbs < v.natAbs) :
    (0 < v ↔ 0 < x) ∧ (v < 0 ↔ x < 0) := by omega

theorem orderStable (a b x y : Int)
    (gap : (x-a).natAbs + (y-b).natAbs < a-b) : y < x := by omega

def allPass (ps : List Bool) := !ps.isEmpty && ps.all id
theorem all_iff (ps : List Bool) :
    allPass ps = true ↔ ps ≠ [] ∧ ∀ p ∈ ps, p = true := by simp [allPass]

def coverage (count busy event : Nat) :=
  decide (500 ≤ count ∧ 0 < event ∧ 8*event ≤ 10*busy ∧ 10*busy ≤ 12*event)
theorem coverage_iff (n b e : Nat) :
    coverage n b e = true ↔ 500 ≤ n ∧ 0 < e ∧ 8*e ≤ 10*b ∧ 10*b ≤ 12*e := by simp [coverage]

-- Finite binary64 in units of 2^-1074, including subnormal and signed zero.
def magnitude (e f : Nat) := if e=0 then f else (2^52+f)*2^(e-1)
def decode64 (v : Nat) : Option Int :=
  let e := v / 2^52 % 2048
  let n := Int.ofNat (magnitude e (v%2^52))
  if v ≥ 2^64 ∨ e=2047 then none else some (if v ≥ 2^63 then -n else n)

theorem decodeFields (s e f : Nat) (hs : s < 2) (he : e < 2047) (hf : f < 2^52) :
    decode64 ((s*2048+e)*2^52+f) =
      some (if s=1 then -(Int.ofNat (magnitude e f)) else Int.ofNat (magnitude e f)) := by
  unfold decode64
  have a := K6.bijection (s*2048+e) f (2^52) hf
  have b := K6.bijection s e 2048 (by omega)
  simp only [a.1,a.2,b.2]
  split
  · omega
  split <;> split <;> first | rfl | omega

example : decode64 0x3ff0000000000000 = some ((2^1074 : Nat)) := by decide
example : decode64 0xbff0000000000000 = some (-Int.ofNat (2^1074)) := by decide
example : decode64 0x7ff0000000000000 = none := by decide
example : decode64 1 = some 1 := by decide

def close64 (x num : Int) (pairs : Nat) :=
  decide (0 < pairs ∧ (x*pairs - num*(2^925 : Nat)).natAbs*10^12 ≤ pairs*(2^1074 : Nat))
theorem tolerance (x num : Int) (n : Nat) :
    close64 x num n = true ↔ 0 < n ∧
    (x*n-num*(2^925 : Nat)).natAbs*10^12 ≤ n*(2^1074 : Nat) := by unfold close64; exact decide_eq_true_iff
example : 149 + 925 = 1074 := by decide
example : close64 ((2^1074 : Nat)) (10000*2^149) 10000 = true := by decide
example : close64 0 (10000*2^149) 10000 = false := by decide

#print axioms decodeFields
#print axioms safeReuse
end K7
