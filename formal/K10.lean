import K9
namespace K10

def bad (xs : List Nat) (t : Nat) := (xs.filter (· ≥ t)).length

theorem rate (xs : List Nat) (t : Nat) :
    100 * bad xs t ≤ xs.length ↔ 99 * xs.length ≤ 100 * (xs.length - bad xs t) := by
  have h : bad xs t ≤ xs.length := List.length_filter_le _ _
  omega

def pass (xs : List Nat) (p q r : Nat) (acc challenge : Bool) :=
  acc && !xs.isEmpty && if challenge then
    decide (p < 175000000 ∧ q < 180000000 ∧ r < 180000000 ∧
      100*bad xs 180000000 ≤ xs.length ∧ bad xs 190000000 = 0)
  else decide (p < 180000000 ∧ q < 185000000 ∧ r < 190000000 ∧
      100*bad xs 190000000 ≤ xs.length)

theorem pass_iff (xs : List Nat) (p q r : Nat) (a c : Bool) :
    pass xs p q r a c = true ↔ (a = true ∧ xs ≠ []) ∧
      (if c then p < 175000000 ∧ q < 180000000 ∧ r < 180000000 ∧
        99*xs.length ≤ 100*(xs.length-bad xs 180000000) ∧ bad xs 190000000 = 0
      else p < 180000000 ∧ q < 185000000 ∧ r < 190000000 ∧
        99*xs.length ≤ 100*(xs.length-bad xs 190000000)) := by
  cases c <;> simp [pass,rate]

theorem combine (x y : List Nat) (t : Nat) :
    bad (x++y) t = bad x t + bad y t := by simp [bad]

theorem pooledRate (parts : List (List Nat)) (t : Nat)
    (h : ∀ xs ∈ parts, 100 * bad xs t ≤ xs.length) :
    100 * bad parts.flatten t ≤ parts.flatten.length := by
  induction parts with
  | nil => simp [bad]
  | cons xs rest ih =>
    simp only [List.forall_mem_cons] at h
    specialize ih h.2
    rw [List.flatten_cons,combine,List.length_append]
    omega

def bin (d : Nat) :=
  if d*10000000 ≤ Verify.unit then 0 else if d*1000000 ≤ Verify.unit then 1
  else if d*100000 ≤ Verify.unit then 2 else 3
theorem bins (d : Nat) : bin d < 4 ∧ (bin d = 3 ↔ K6.bad d = true) := by
  simp only [bin,K6.bad,decide_eq_true_eq]
  repeat' first | omega | split

-- Flatten positions across images to eliminate padded lanes at both batch sizes.
theorem compact (n : Nat) (hn : n=4096 ∨ n=3616) :
    n*784%128 = 0 ∧ n*392%64 = 0 ∧ n*16*784 < 2^31 := by omega
theorem unflatten (n p : Nat) (h : p < n*784) :
    p/784 < n ∧ p%784/28 < 28 ∧ (p/784*28+p%784/28)*28+p%28=p := by omega
theorem offset (n c y x : Nat) (hn : n < 4096) (hc : c < 16) (hy : y < 28) (hx : x < 28) :
    ((n*16+c)*784+y*28+x)*4+3 < 2^31 := by omega
theorem pair (n p : Nat) (h : p < n*784) :
    p/2 < n*392 ∧ (p/2)%14*2+p%2=p%28 ∧ p/2/14=p/28 ∧
    p/2*2+p%2=p := by omega
theorem taps (x : Nat) (h : x < 14) :
    2*x+1 < 28 ∧ (2*x+1:Int)-1=2*x ∧ (2*x+1:Int)+1=2*x+2 := by omega
theorem altPack (c o d : Nat) (hc : c < 16) (ho : o < 16) (hd : d < 9) :
    let j := (d*16+o)*16+c
    j < 2304 ∧ (j/16%16*16+j%16)*9+j/256 = (o*16+c)*9+d := by
  dsimp
  omega

theorem snoc (l : List Int) (a : Int) : (l++[a]).sum = a+l.sum := by
  induction l with
  | nil => simp
  | cons b xs ih => simp [ih, Int.add_left_comm]

theorem revSum (x : List Int) : x.reverse.sum = x.sum := by
  induction x with
  | nil => rfl
  | cons a l ih => simp [List.reverse_cons,snoc,ih,Int.add_comm]

theorem reversePairs (r g : List Int) :
    g.reverse.sum-r.reverse.sum = g.sum-r.sum := by simp [revSum]
example : bad [179999999,180000000,190000000] 180000000 = 2 := by decide
example : 6*2*51=612 ∧ 100*6 ≤ 612 ∧ 100*7 > 612 := by decide
end K10
