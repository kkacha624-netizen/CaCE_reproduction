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
end Verify
