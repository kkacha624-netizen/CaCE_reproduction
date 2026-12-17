import Std
namespace CaCE
abbrev Row := Int × Int

def delta (r : Row) := r.2 - r.1
def total (xs : List Row) := (xs.map delta).sum

theorem paired (xs : List Row) :
    total xs = (xs.map Prod.snd).sum - (xs.map Prod.fst).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons, delta] at *
    omega

theorem split (xs ys : List Row) : total (xs ++ ys) = total xs + total ys := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, List.cons_append, List.map_cons, List.sum_cons] at *
    omega

theorem unchanged (xs : List Int) : total (xs.map fun x => (x,x)) = 0 := by
  rw [paired]
  simp [List.map_map, Function.comp_def]

theorem reverseSign (xs : List Row) : total (xs.map Prod.swap) = - total xs := by
  rw [paired, paired]
  simp [List.map_map, Function.comp_def]
  change (xs.map Prod.fst).sum - (xs.map Prod.snd).sum = _
  omega

#print axioms paired
#print axioms split
#print axioms unchanged
#print axioms reverseSign
theorem foldedChannel (a w x b m t : Int) :
    a * (w * x + b - m) + t = a * w * x + (a * (b - m) + t) := by
  rw [Int.add_sub_assoc, Int.mul_add, Int.mul_assoc, Int.add_assoc]

theorem compileSaving (n b c d : Int) :
    d + n * c < n * b ↔ d < n * (b - c) := by
  rw [Int.mul_sub]
  omega

example : (12 : Int) + 4 * 30 < 4 * 34 := by decide

theorem kernelSpan (start stop covered : Int) :
    covered + (stop - start - covered) = stop - start := by omega

example : (101 : Int) * 100 ≤ 100 * 101 ∧ 102 * 100 > 100 * 101 := by decide

theorem greenOffset (n m i : Nat) (h : m ≤ n) :
    n + i - (n - m) = m + i := by omega

example : 20000 % 8192 = 3616 := by decide

theorem beforeGpuAnnotation (start kernel gpuStart stop : Int)
    (h : start ≤ kernel) (k : kernel < gpuStart) (g : gpuStart ≤ stop) :
    start ≤ kernel ∧ kernel < stop := by omega

example : 20000 = 4 * 4096 + 3616 := by decide

theorem mappedOffset (base i : Nat) : base + 4 * i - base = 4 * i := by omega

theorem layerIndex (chunk layer : Nat) (h : layer < 99) :
    (chunk * 99 + layer) % 99 = layer := by omega

example : (1 + (16 + 16 + 17) * 2) * 5 = 495 := by decide

end CaCE

