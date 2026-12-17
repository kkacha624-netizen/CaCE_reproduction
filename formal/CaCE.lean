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

namespace K3

-- Fixed observations, in arbitrary integer units (including exact dyadic scales).
structure Trial where
  prob : Nat
  effect : Nat
  elapsed : Nat

def valid (limit : Nat) (a : Trial) : Prop :=
  a.prob ≤ limit ∧ a.effect ≤ limit

def pick (limit : Nat) (a b : Trial) : Trial :=
  if b.prob ≤ limit ∧ b.effect ≤ limit ∧ b.elapsed < a.elapsed then b else a

theorem step (limit : Nat) (a b : Trial) (ha : valid limit a) :
    valid limit (pick limit a b) ∧
    (pick limit a b = a ∨ (pick limit a b).elapsed < a.elapsed) := by
  unfold pick
  split
  · rename_i h
    exact ⟨⟨h.1, h.2.1⟩, Or.inr h.2.2⟩
  · exact ⟨ha, Or.inl rfl⟩

theorem best (limit : Nat) (xs : List Trial) (a : Trial) (ha : valid limit a) :
    valid limit (xs.foldl (pick limit) a) ∧
    (xs.foldl (pick limit) a).elapsed ≤ a.elapsed ∧
    ∀ b ∈ xs, valid limit b → (xs.foldl (pick limit) a).elapsed ≤ b.elapsed := by
  induction xs generalizing a with
  | nil => simp [ha]
  | cons b xs ih =>
    have hab := step limit a b ha
    obtain ⟨ok, le, rest⟩ := ih (pick limit a b) hab.1
    rw [List.foldl_cons]
    refine ⟨ok, Nat.le_trans le ?_, ?_⟩
    · rcases hab.2 with h | h
      · exact Nat.le_of_eq (congrArg Trial.elapsed h)
      · exact Nat.le_of_lt h
    · intro c hc good
      rcases List.mem_cons.mp hc with h | h
      · subst c
        apply Nat.le_trans le
        unfold pick
        unfold valid at good
        split <;> omega
      · exact rest c h good

theorem searchBound (singles pairs rounds width : Nat)
    (hs : singles ≤ 34) (hp : pairs ≤ 17) (hr : rounds ≤ 3) (hw : width ≤ 8) :
    singles + pairs + rounds * width ≤ 75 := by
  have h := Nat.mul_le_mul hr hw
  omega

-- Pointwise semantics for any fixed normalization, addition and activation.
theorem residualFusion {α : Type} (bn : Nat → α → α) (add : α → α → α)
    (relu : α → α) (x skip : Nat → α) (i : Nat) :
    let normalized := fun j => bn j (x j)
    let summed := fun j => add (skip j) (normalized j)
    relu (summed i) = relu (add (skip i) (bn i (x i))) := by rfl

theorem channelBound (i spatial channels : Nat) (hc : 0 < channels) :
    (i / spatial) % channels < channels := Nat.mod_lt _ hc

theorem tile (i : Nat) : i % 256 + 256 * (i / 256) = i ∧ i % 256 < 256 := by
  omega

theorem tailMask (i n : Nat) (h : i < n) :
    i / 256 < (n + 255) / 256 := by omega

-- FP32 activations only. Two removed intermediate writes and reads.
theorem traffic (n : Nat) (h : 0 < n) :
    4 * (2*n + 3*n + 2*n) = 4 * (3*n) + 16*n ∧ 12*n < 28*n := by omega

theorem launches (rest : Nat) : rest + 49*5 < rest + 3*49*5 := by omega

theorem roofline (compute memory fusedCompute fusedMemory launch : Nat)
    (hc : fusedCompute ≤ compute) (hm : fusedMemory ≤ memory) (hl : 0 < launch) :
    max fusedCompute fusedMemory + launch < max compute memory + 3*launch := by
  have h : max fusedCompute fusedMemory ≤ max compute memory := by omega
  omega

theorem graphBreakEven (setup direct replay repeats : Nat) (h : replay ≤ direct) :
    setup + repeats * replay < repeats * direct ↔ setup < repeats * (direct - replay) := by
  rw [Nat.mul_sub]
  have le := Nat.mul_le_mul_left repeats h
  omega

theorem fixedReplay {α β : Type} (predict replay : α → β) (x : α)
    (stable : replay x = predict x) (n : Nat) :
    List.replicate n (replay x) = List.replicate n (predict x) := by rw [stable]

theorem exhausted (limit : Nat) (xs : List Trial) (a : Trial) (ha : valid limit a)
    (stop : xs.foldl (pick limit) a = a) :
    ∀ b ∈ xs, valid limit b → a.elapsed ≤ b.elapsed := by
  have h := (best limit xs a ha).2.2
  rw [stop] at h
  exact h

theorem uniqueLane (block lane : Nat) (h : lane < 256) :
    (256 * block + lane) / 256 = block ∧ (256 * block + lane) % 256 = lane := by
  omega

theorem nchw (n c spatial channels offset : Nat) (hc : c < channels)
    (ho : offset < spatial) :
    ((n * channels + c) * spatial + offset) / spatial % channels = c := by
  rw [Nat.mul_comm (n * channels + c), Nat.mul_add_div (by omega : 0 < spatial),
    Nat.div_eq_of_lt ho, Nat.add_zero, Nat.mul_comm n, Nat.mul_add_mod,
    Nat.mod_eq_of_lt hc]

example : 16 * 20000 * (16 * (16*28*28) + 16 * (32*14*14) + 17 * (64*7*7))
    = 113397760000 := by decide

theorem allBlocks {α : Type} (original fused : Nat → α → α)
    (eq : ∀ k x, original k x = fused k x) (blocks : List Nat) (x : α) :
    blocks.foldl (fun y k => original k y) x = blocks.foldl (fun y k => fused k y) x := by
  have e : original = fused := funext fun k => funext (eq k)
  rw [e]

theorem graphChunks {α β : Type} (forward replay : α → List β)
    (chunks : List α) (stable : ∀ x ∈ chunks, replay x = forward x) :
    chunks.flatMap replay = chunks.flatMap forward := by
  induction chunks with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.flatMap_cons]
    rw [stable x (by simp), ih (fun y hy => stable y (by simp [hy]))]

end K3
end CaCE

