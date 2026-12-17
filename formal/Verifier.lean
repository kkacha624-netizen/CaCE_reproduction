import CaCE
import Lean.Data.Json

namespace Verify

def unit : Nat := 2^149

-- Nonnegative binary32 values up to 1. Both signed zeros are accepted.
def decode (bits : Nat) : Option Nat :=
  if bits == 2147483648 then some 0
  else if bits > 1065353216 then none
  else if bits < 8388608 then some bits
  else some ((8388608 + bits % 8388608) * 2^(bits / 8388608 - 1))

example : decode 1065353216 = some unit := by decide
example : decode 1056964608 = some (unit / 2) := by decide
example : decode 1 = some 1 := by decide
example : decode 2139095040 = none := by decide
example : decode 2143289344 = none := by decide

def maximum (ds : List Nat) (start : Nat) := ds.foldl max start

theorem maximum_le (ds : List Nat) (start bound : Nat) :
    maximum ds start ≤ bound ↔ start ≤ bound ∧ ∀ d ∈ ds, d ≤ bound := by
  induction ds generalizing start with
  | nil => simp [maximum]
  | cons d ds ih =>
    change maximum ds (max start d) ≤ bound ↔ _
    rw [ih]
    have h : max start d ≤ bound ↔ start ≤ bound ∧ d ≤ bound := by omega
    simp [h, and_assoc]

def accept (n : Nat) (ds : List Nat) (delta : Int) : Bool :=
  decide (0 < n ∧ maximum ds 0 ≤ unit / 100000 ∧ delta.natAbs * 100000 ≤ unit * n)

theorem accept_iff (n : Nat) (ds : List Nat) (delta : Int) :
    accept n ds delta = true ↔
    0 < n ∧ (∀ d ∈ ds, d * 100000 ≤ unit) ∧ delta.natAbs * 100000 ≤ unit * n := by
  simp only [accept, decide_eq_true_eq, maximum_le, Nat.zero_le, true_and]
  simp only [Nat.le_div_iff_mul_le (by decide : 0 < 100000)]

theorem repeatPairs (xs : List CaCE.Row) :
    CaCE.total (xs ++ xs) = 2 * CaCE.total xs := by
  rw [CaCE.split]
  omega

theorem greenIndex (pairs checked i : Nat) (hi : i < checked) (h : checked ≤ pairs) :
    pairs + i < pairs * 2 ∧ checked + i < checked * 2 := by omega

example : accept 1 [unit / 100000] 0 = true := by decide
example : accept 1 [unit / 100000 + 1] 0 = false := by decide
example : accept 1 [0] (unit : Int) = false := by decide

def agrees (reported numerator : Int) (denominator : Nat) : Bool :=
  decide (denominator > 0 ∧
    (reported * denominator - numerator * 10^100).natAbs ≤ denominator * 10^88)

theorem agrees_iff (reported numerator : Int) (denominator : Nat) :
    agrees reported numerator denominator = true ↔
    denominator > 0 ∧
    (reported * denominator - numerator * 10^100).natAbs * 10^12 ≤ denominator * 10^100 := by
  simp only [agrees, decide_eq_true_eq]
  have h : denominator * 10^100 = denominator * 10^88 * 10^12 := by
    rw [Nat.mul_assoc]
  rw [h]
  omega

example : agrees (10^88) 0 1 = true := by decide +kernel
example : agrees (10^88 + 1) 0 1 = false := by decide +kernel

#print axioms agrees_iff
#print axioms accept_iff
-- Binary32 probability domain. Encoding fields have widths 1, 8 and 23.
def pack (s e f : Nat) := s * 2147483648 + e * 8388608 + f

def allowed (s e f : Nat) : Prop :=
  (e = 0 ∧ f = 0) ∨ (s = 0 ∧ (e < 127 ∨ (e = 127 ∧ f = 0)))

theorem fields (b : Nat) (h : b < 2^32) :
    let s := b / 2147483648
    let e := b / 8388608 % 256
    let f := b % 8388608
    s < 2 ∧ e < 256 ∧ f < 8388608 ∧ pack s e f = b := by
  dsimp [pack]
  omega

theorem domain (s e f : Nat) (hs : s < 2) (he : e < 256) (hf : f < 8388608) :
    (decode (pack s e f)).isSome = true ↔ allowed s e f := by
  unfold decode pack allowed
  simp only [beq_iff_eq]
  split
  · simp only [Option.isSome_some, true_iff]
    omega
  · split
    · simp
      omega
    · split <;> simp <;> omega

theorem tiny (f : Nat) (hf : f < 8388608) : decode (pack 0 0 f) = some f := by
  simp [pack, decode, hf, show f ≠ 2147483648 by omega,
    show ¬f > 1065353216 by omega]

theorem normal (e f : Nat) (he : 0 < e) (hf : f < 8388608)
    (ha : allowed 0 e f) :
    ∃ k, decode (pack 0 e f) = some k ∧
      k * 2^(150-e) = (8388608 + f) * unit := by
  unfold allowed at ha
  have hb : pack 0 e f ≤ 1065353216 := by unfold pack; omega
  have hl : 8388608 ≤ pack 0 e f := by unfold pack; omega
  have hq : pack 0 e f / 8388608 = e := by unfold pack; omega
  have hr : pack 0 e f % 8388608 = f := by unfold pack; omega
  refine ⟨(8388608 + f) * 2^(e-1), ?_, ?_⟩
  · simp [decode, show pack 0 e f ≠ 2147483648 by omega,
      Nat.not_lt.mpr hb, Nat.not_lt.mpr hl, hq, hr]
  · rw [Nat.mul_assoc, ← Nat.pow_add, show e-1+(150-e) = 149 by omega]
    rfl

example : decode (pack 1 0 0) = some 0 := by decide
example : decode (pack 0 127 1) = none := by decide

def binary32Spec (s e f k : Nat) : Prop :=
  allowed s e f ∧
  (if e = 0 then k = f else k * 2^(150-e) = (8388608 + f) * unit)

theorem decode_iff (b k : Nat) (h : b < 2^32) :
    decode b = some k ↔ binary32Spec (b / 2147483648) (b / 8388608 % 256)
      (b % 8388608) k := by
  obtain ⟨hs, he, hf, eq⟩ := fields b h
  conv => lhs; rw [← eq]
  generalize b / 2147483648 = s at *
  generalize b / 8388608 % 256 = e at *
  generalize b % 8388608 = f at *
  have hd := domain s e f hs he hf
  unfold binary32Spec
  by_cases ha : allowed s e f
  · simp only [ha, true_and]
    by_cases hz : e = 0
    · subst e
      simp only [if_pos rfl]
      by_cases pos : s = 0
      · rw [pos, tiny f hf]
        simp [eq_comm]
      · have h1 : s = 1 := by omega
        have h0 : f = 0 := by unfold allowed at ha; omega
        rw [h1, h0, show decode (pack 1 0 0) = some 0 by decide]
        simp [eq_comm]
    · have pos : s = 0 := by unfold allowed at ha; omega
      subst s
      obtain ⟨v,hv,hm⟩ := normal e f (by omega) hf ha
      rw [hv, if_neg hz, ← hm, Nat.mul_right_cancel_iff (by exact Nat.pow_pos (by decide))]
      simp [eq_comm]
  · have hn := mt hd.mp ha
    cases ho : decode (pack s e f) <;> simp_all

-- A sorted sweep adds only the part beyond the previous covered end.
def extra (stop left right : Int) := max 0 (right - max left stop)
def idle (stop left : Int) := max 0 (left - stop)

theorem extension (stop left right : Int) (h : left ≤ right) :
    extra stop left right + idle stop left = max stop right - stop ∧
    0 ≤ extra stop left right ∧ extra stop left right ≤ right-left := by
  unfold extra idle
  omega

theorem sweepInvariant (first stop busy gaps left right : Int)
    (inv : busy + gaps = stop-first) (h : left ≤ right) :
    (busy + extra stop left right) + (gaps + idle stop left) =
    max stop right - first := by
  have hd := (extension stop left right h).1
  omega

theorem historyBound (s p r w : Nat) (hs : s ≤ 34) (hp : p ≤ 17)
    (hr : r ≤ 3) (hw : w ≤ 8) : 1 + (s+p+r*w) ≤ 76 :=
  Nat.add_le_add_left (CaCE.K3.searchBound s p r w hs hp hr hw) 1

#print axioms normal
#print axioms decode_iff
#print axioms domain
#print axioms sweepInvariant
theorem centerIndex (k : Nat) : (2*k+1)/2 = k ∧ (2*k+1)-1-k = k := by omega

theorem pipelineSum (a b c d e : Int) :
    (b-a) + (c-b) + (d-c) + (e-d) = e-a := by omega

example : (15 : Nat)/2 = 7 ∧ (5 : Nat)/2 = 2 := by decide
end Verify
