import Checks
open Lean Verify
namespace Replay

abbrev Keys := List String

def initial : List Keys :=
  let pairs := (List.range 17).map fun i => [s!"{35+i}.path.0", s!"{35+i}.path.3"]
  pairs.flatten.map (fun k => [k]) ++ pairs

structure Entry where
  keys : Keys
  row : Json
  time : Int
  valid : Bool

def entry (rows : Array Json) (i : Nat) (phase : String) (keys : Keys) : Check Entry := do
  let some j := rows[i]? | throw s!"missing trial {i}"
  requireOk (j.getObjValD "phase" == .str phase && j.getObjValD "keys" == toJson keys)
    s!"trial {i}: unexpected phase or layers"
  let times ← (← (← j.getObjVal? "seconds").getArr?).mapM decimal
  requireOk (times.size == 3 && times.all (· > 0)) "expected three positive timings"
  let ms ← number j "ms"
  requireOk (ms > 0) "nonpositive median"
  near ms (1000 * (times.qsort (· < ·))[1]!) s!"trial {i}: median"
  let p ← number j "max_abs"
  let e ← number j "effect_error"
  let m ← number j "mean_abs"
  requireOk (0 ≤ m && m ≤ p && p ≤ ten && e ≥ 0 && e ≤ 2*ten) "error range"
  let valid := decide (p * 100000 ≤ ten ∧ e * 100000 ≤ ten)
  requireOk (j.getObjValD "passed" == .bool valid) s!"trial {i}: I1"
  return ⟨keys, j, ms, valid⟩

def pick (a b : Entry) := if b.valid && b.time < a.time then b else a

theorem roundBest (a : Entry) (xs : List Entry) (ha : a.valid = true) :
    (xs.foldl pick a).valid = true ∧ (xs.foldl pick a).time ≤ a.time ∧
    ∀ b ∈ xs, b.valid = true → (xs.foldl pick a).time ≤ b.time := by
  induction xs generalizing a with
  | nil => simp [ha]
  | cons b xs ih =>
    have h : (pick a b).valid = true ∧ (pick a b).time ≤ a.time ∧
        (b.valid = true → (pick a b).time ≤ b.time) := by
      unfold pick
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      split
      · rename_i h
        exact ⟨h.1, Int.le_of_lt h.2, fun _ => Int.le_refl _⟩
      · rename_i h
        exact ⟨ha, Int.le_refl _, fun hb => Int.le_of_not_gt (fun lt => h ⟨hb,lt⟩)⟩
    obtain ⟨ok,le,rest⟩ := ih (pick a b) h.1
    rw [List.foldl_cons]
    refine ⟨ok, Int.le_trans le h.2.1, ?_⟩
    intro c hc good
    rcases List.mem_cons.mp hc with rfl | mem
    · exact Int.le_trans le (h.2.2 good)
    · exact rest c mem good

def replay (rows : Array Json) (chosen : Json) : Check Unit := do
  requireOk (rows.size ≥ 52 && rows.size ≤ 76) "history length"
  let base ← entry rows 0 "base" []
  requireOk base.valid "invalid baseline"
  let mut first := #[]
  for keys in initial do
    first := first.push (← entry rows (first.size+1) "initial" keys)
  let mut current := first.toList.foldl pick base
  let ranked := (first.toList.filter (·.valid)).mergeSort (fun a b => a.time ≤ b.time)
  let mut pos := first.size + 1
  for step in [:3] do
    let options := ranked.filter fun r => r.keys.all (fun k => !current.keys.contains k)
    let mut trials := #[]
    for r in options.take 8 do
      let candidate ← entry rows pos s!"add{step}" (current.keys ++ r.keys)
      trials := trials.push candidate
      pos := pos + 1
    let best := trials.toList.foldl pick current
    if best.time == current.time then break
    current := best
  requireOk (rows.size == pos) "unexpected trials after stopping"
  requireOk (current.row == chosen) "chosen.json differs from replay"

def read (path : System.FilePath) : IO Json := do
  unless ← path.pathExists do throw (IO.userError s!"REJECT missing {path}")
  let .ok j := Json.parse (← IO.FS.readFile path) | throw (IO.userError s!"REJECT JSON {path}")
  return j

def checkIO {α : Type} (context : String) (v : Check α) : IO α :=
  match v with
  | .ok a => pure a
  | .error msg => throw (IO.userError s!"REJECT {context}: {msg}")

def historyName := "search-history.json"
example : historyName ≠ "search.json" := by decide

def verifyHistory (dir : System.FilePath) (full : Bool) : IO Unit := do
  let path := dir / historyName
  let source ← if ← path.pathExists then pure path else pure (dir / "search.json")
  let rows ← checkIO "history" (← read source).getArr?
  let chosen ← read (dir / "chosen.json")
  checkIO "history" (replay rows chosen)
  if full then
    let root := dir / "trials"
    let ref ← checkIO "reference" (readMatrix (← read (root / "serial.evidence.json")) 10000 10)
    for row in rows, i in [:rows.size] do
      let data ← read (root / s!"{i}.evidence.json")
      checkIO s!"trial {i}" do
        requireOk (data.getObjValD "trial" == row) "wrong trial"
        let x ← readMatrix (← data.getObjVal? "output") 10000 10
        let ok ← compareRows ref x row
        requireOk (row.getObjValD "passed" == .bool ok) "exact I1"
        ratio row "cace" (effectNum x) (unit*10000)
        let mut total := 0
        for a in ref, b in x do
          for p in a, q in b do total := total + (Int.ofNat p - q).natAbs
        ratio row "mean_abs" total (unit*200000)
  let label := if full then "FULL HISTORY" else "DECISIONS ONLY"
  IO.println s!"{label} trials={rows.size} chosen={chosen.getObjValD "keys"}"

end Replay
