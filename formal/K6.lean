import K5
namespace K6

-- Row-major flattening, also used for batch/spatial and tile/lane pairs.
theorem bijection (i j w : Nat) (hj : j < w) :
    (i*w+j)/w=i ∧ (i*w+j)%w=j := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
  simp

theorem cover (p n w : Nat) (hp : p < n) (hw : 0 < w) :
    p/w*w + p%w = p ∧ p%w < w ∧ p/w ≤ (n-1)/w := by
  exact ⟨by rw [Nat.mul_comm, Nat.div_add_mod], Nat.mod_lt p hw, by apply (Nat.le_div_iff_mul_le hw).mpr; have h := Nat.div_mul_le_self p w; omega⟩

theorem split (x y h : Nat) :
    ¬(0 < y ∧ y+1 < h ∧ 0 < x ∧ x+2 < h) ↔
    y=0 ∨ y+1 ≥ h ∨ x=0 ∨ x+2 ≥ h := by omega

theorem interior (x y h r s : Int) (hr : 0 ≤ r ∧ r < 3) (hs : 0 ≤ s ∧ s < 4)
    (hi : 0 < y ∧ y+1 < h ∧ 0 < x ∧ x+2 < h) :
    0 ≤ y+r-1 ∧ y+r-1 < h ∧ 0 ≤ x+s-1 ∧ x+s-1 < h := by omega

theorem leftRight (x : Nat) (hx : x < 28) :
    x/2 < 14 ∧ (x=x/2*2 ∨ x=x/2*2+1) := by omega

theorem addr (b c y x C H : Nat) (hb : b < 4096) (hc : c < C)
    (hy : y < H) (hx : x < H)
    (sh : (C=16 ∧ H=28) ∨ (C=32 ∧ H=14) ∨ (C=64 ∧ H=7)) :
    ((b*C+c)*H+y)*H+x < 2147483648 ∧ ((b*C+c)*H+y)*H+x < (b+1)*C*H*H := by
  rcases sh with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> omega

theorem packed (d c o C : Nat) (hd : d < 9) (hc : c < C) (ho : o < C)
    (h : C=16 ∨ C=32 ∨ C=64) :
    (d*C+c)*C+o < 9*C*C ∧ ((d*C+c)*C+o)/C/C=d ∧
      ((d*C+c)*C+o)/C%C=c ∧ ((d*C+c)*C+o)%C=o := by
  rcases h with rfl | rfl | rfl <;> omega

theorem correlation (x w : Nat → Nat → Int) (taps : List Nat) (C : Nat) :
    (taps.flatMap fun d => (List.range C).map fun c => x d c * w c d).sum =
    (taps.map fun d => ((List.range C).map fun c => x d c * w c d).sum).sum := by
  induction taps with
  | nil => rfl
  | cons d ds ih => simp only [List.flatMap_cons,K4.appendSum,List.map_cons,List.sum_cons,ih]

def dot3 (a b c u v w : Int) := a*u+b*v+c*w
theorem reuse (x : Nat → Int) (p : Nat) (u v w : Int) :
    (dot3 (x p) (x (p+1)) (x (p+2)) u v w,
     dot3 (x (p+1)) (x (p+2)) (x (p+3)) u v w) =
    ((fun i => dot3 (x i) (x (i+1)) (x (i+2)) u v w) p,
     (fun i => dot3 (x i) (x (i+1)) (x (i+2)) u v w) (p+1)) := by rfl

theorem affine (z mean scale bias : Int) :
    max 0 ((z-mean)*scale+bias) = max 0 (z*scale+(bias-mean*scale)) := by
  rw [Int.sub_mul]; omega

example : 2*4096*16*28*28*4 = 411041792 := by decide
example : 2*16 + (2*16-1) + (2*17-1) = 96 := by decide
example : 2*2*2*2 = 16 := by decide

def bad (d : Nat) := decide (100000*d > Verify.unit)
def exceeding (ds : List Nat) := (ds.filter bad).length

theorem exceeds_iff (ds : List Nat) :
    exceeding ds > 0 ↔ ∃ d ∈ ds, Verify.unit < 100000*d := by
  induction ds with
  | nil => simp [exceeding]
  | cons d ds ih =>
    unfold exceeding at *
    by_cases h : Verify.unit < 100000*d
    · simp [List.filter,bad,h]
    · simp [List.filter,bad,h] at *


theorem images_iff (xs : List (List Nat)) :
    (xs.filter (fun ds => decide (exceeding ds > 0))).length = 0 ↔
    ∀ ds ∈ xs, ∀ d ∈ ds, 100000*d ≤ Verify.unit := by
  simp [List.filter_eq_nil_iff, show ∀ ds, (exceeding ds > 0) = _ from
    fun ds => propext (exceeds_iff ds)]

theorem identical (a b : List (List Nat)) : (a == b) = true ↔ a=b := by simp

theorem goal (a b : Nat) :
    max a b < 200000000 ↔ 100000*a < 20000*1000000000 ∧
      100000*b < 20000*1000000000 := by omega

theorem traffic (layers pixels : Nat) :
    4*(layers*pixels) + 4*(layers*pixels) = 8*(layers*pixels) := by omega
#print axioms correlation
#print axioms images_iff
theorem passes (ds : List Nat) : exceeding ds = 0 ↔
    ∀ d ∈ ds, 100000*d ≤ Verify.unit := by
  rw [show exceeding ds = 0 ↔ ¬exceeding ds > 0 by omega, exceeds_iff]
  simp

theorem selection (xs : List (Nat × Nat)) (v : Nat) :
    K5.winner (xs.map fun p => K5.score p.1 p.2) = some v ↔
    (∃ p ∈ xs, 4*p.1+p.2 = v) ∧ ∀ p ∈ xs, v ≤ 4*p.1+p.2 := by
  rw [K5.minimum]
  simp only [K5.score, List.mem_map]
  apply and_congr_right
  intro _
  constructor
  · exact fun h p hp => h _ ⟨p,hp,rfl⟩
  · rintro h _ ⟨p,hp,rfl⟩
    exact h p hp

theorem unique (i j a b w : Nat) (hj : j < w) (hb : b < w)
    (h : i*w+j = a*w+b) : i=a ∧ j=b := by
  have k := bijection i j w hj
  rw [h] at k
  have l := bijection a b w hb
  omega

theorem twoD (p : Nat) (hp : p < 392) :
    p/14 < 28 ∧ (p%14)*2+1 < 28 ∧ p/14*14 + p%14 = p := by omega

example : (203974-200000)*106 < (79953 : Int)*(106-100) := by decide

def coords (tile lane side : Nat) :=
  (tile/4*8+lane/4, tile%4*8+2*(lane%4)+side)

theorem pairCoverage (y x : Nat) (hy : y < 28) (hx : x < 28) :
    let tile := y/8*4+x/8
    let lane := y%8*4+x%8/2
    tile < 16 ∧ lane < 32 ∧ coords tile lane (x%2) = (y,x) := by
  simp [coords]
  omega

theorem pairUnique (a b l m i j : Nat) (hl : l < 32) (hm : m < 32)
    (hi : i < 2) (hj : j < 2) (same : coords a l i = coords b m j) :
    a = b ∧ l = m ∧ i = j := by
  simp [coords] at same
  omega

theorem unmasked (tile lane : Nat) (hl : lane < 32)
    (inside : 0 < tile/4*8 ∧ tile/4*8+8 < 28 ∧ 0 < tile%4*8 ∧ tile%4*8+8 < 28) :
    let p := coords tile lane 0
    0 < p.1 ∧ p.1+1 < 28 ∧ 0 < p.2 ∧ p.2+2 < 28 := by
  simp [coords]
  omega

theorem pairStore (tile lane : Nat) :
    (coords tile lane 0).2 < 28 ↔ (coords tile lane 1).2 < 28 := by
  simp [coords]
  omega
end K6
