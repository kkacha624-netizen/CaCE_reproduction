import Verifier
open Lean Verify

abbrev Check := Except String
abbrev Matrix := Array (Array Nat)
def ten : Int := 10^100

def requireOk (ok : Bool) (msg : String) : Check Unit :=
  if ok then pure () else throw msg

def decimal (j : Json) : Check Int := do
  let d ← j.getNum?
  requireOk (d.exponent ≤ 100) "decimal precision"
  return d.mantissa * 10^(100-d.exponent)

def number (j : Json) (key : String) : Check Int := do
  decimal (← j.getObjVal? key)

def countOf (j : Json) (key : String) : Check Nat := do
  (← j.getObjVal? key).getNat?

def near (a b : Int) (key : String) : Check Unit :=
  requireOk ((a-b).natAbs ≤ 10^88) key

def ratio (j : Json) (key : String) (num : Int) (den : Nat) : Check Unit := do
  let actual ← number j key
  requireOk (agrees actual num den) key

def readMatrix (j : Json) (pairs classes : Nat) : Check Matrix := do
  let rows ← j.getArr?
  requireOk (pairs > 0 && rows.size == 2*pairs && classes ≥ 2) "row count"
  rows.mapM fun row => do
    let vals ← row.getArr?
    requireOk (vals.size == classes) "class count"
    let probs ← vals.mapM fun v => do
      let some p := decode (← v.getNat?) | throw "invalid binary32"
      requireOk (p ≤ unit) "probability out of range"
      pure p
    let s := probs.foldl (· + ·) 0
    requireOk ((Int.ofNat s - unit).natAbs * 100000 ≤ unit) "probability sum"
    return probs

def sums (x : Matrix) : Int × Int :=
  let n := x.size / 2
  let total := fun (a : Matrix) => a.foldl (fun t row => t + Int.ofNat row[0]!) (0 : Int)
  (total (x.extract 0 n), total (x.extract n x.size))

def effectNum (x : Matrix) : Int := (sums x).2 - (sums x).1

def sample (x : Matrix) (k : Nat) : Matrix :=
  let n := x.size / 2
  x.extract 0 k ++ x.extract n (n+k)

def compareRows (a b : Matrix) (j : Json) (pre := "") : Check Bool := do
  requireOk (a.size == b.size) "comparison size"
  let n := a.size / 2
  let mut ds := []
  for ra in a, rb in b do
    requireOk (ra.size == rb.size) "class mismatch"
    for x in ra, y in rb do
      ds := (Int.ofNat x - y).natAbs :: ds
  let delta := effectNum a - effectNum b
  ratio j (pre ++ "max_abs") (maximum ds 0) unit
  ratio j (pre ++ "effect_error") delta.natAbs (unit*n)
  return accept n ds delta

def checkMeans (x : Matrix) (j : Json) : Check Unit := do
  let (r,g) := sums x
  let d := unit * (x.size/2)
  ratio j "red_mean" r d
  ratio j "green_mean" g d
  ratio j "cace" (g-r) d

def timing (j : Json) (images reps : Nat) : Check Unit := do
  let t ← (← (← j.getObjVal? "seconds").getArr?).mapM decimal
  requireOk (reps > 0 && t.size == reps && t.all (· > 0)) "timing samples"
  let sorted := t.qsort (· < ·)
  let twice := sorted[(reps-1)/2]! + sorted[reps/2]!
  let speed ← number j "images_s"
  requireOk (speed > 0 && (speed * twice - 2 * images * ten * ten).natAbs * 10000000
    ≤ (twice * ten).natAbs) "throughput"
  near ((← number j "green_mean") - (← number j "red_mean")) (← number j "cace") "means"

def summary (r : Json) : Check Unit := do
  let opts ← r.getObjVal? "options"
  let n ← countOf opts "pairs"
  let images ← countOf r "images"
  let reps ← countOf opts "repeat"
  requireOk (n > 0 && images == 2*n) "images"
  for key in ["max_abs", "effect_error"] do
    let err ← number r key
    requireOk (0 ≤ err && err*100000 ≤ ten) key
  let batch ← r.getObjVal? "batch"
  timing batch images reps
  if opts.getObjValD "mode" == Json.str "benchmark" then
    let k ← countOf r "checked_pairs"
    let b ← countOf opts "batch"
    requireOk (k > 0 && k ≤ n && b > 0 && (← countOf batch "calls") == (images+b-1)/b)
      "benchmark counts"
  else
    let serial ← r.getObjVal? "serial"
    timing serial images reps
    near ((← number serial "cace") - (← number batch "cace")).natAbs
      (← number r "effect_error") "effect_error"

def verifyFile (j : Json) : Check String := do
  if j.getObjValD "schema" == Json.str "k3-v1" then
    let n ← countOf j "pairs"
    let c ← countOf j "classes"
    requireOk (n == 10000 && c == 10) "K3 dimensions"
    let a ← readMatrix (← j.getObjVal? "serial") n c
    let b ← readMatrix (← j.getObjVal? "output") n c
    let claim ← j.getObjVal? "claim"
    ratio claim "cace" (effectNum b) (unit*n)
    let ok ← compareRows a b claim
    requireOk (ok == (← (← claim.getObjVal? "passed").getBool?)) "I1 verdict mismatch"
    return s!"K3 consistent, I1={ok}, CaCE={effectNum b}/{unit*n}"
  requireOk ((← j.getObjVal? "schema") == Json.str "cace-v1") "schema"
  let r ← j.getObjVal? "report"
  summary r
  let opts ← r.getObjVal? "options"
  let n ← countOf opts "pairs"
  let k ← countOf r "checked_pairs"
  let c ← countOf r "classes"
  let mode ← (← opts.getObjVal? "mode").getStr?
  let size ← countOf opts "batch"
  requireOk (size > 0 && (← countOf (← r.getObjVal? "batch") "calls") == (2*n+size-1)/size)
    "batch calls"
  if mode == "benchmark" then
    let requested := opts.getObjValD "check_pairs"
    let expected ← if requested == Json.null then pure (min 8 n) else requested.getNat?
    requireOk (expected == k && r.getObjValD "serial" == Json.null) "checked pairs"
  else
    requireOk ((← countOf (← r.getObjVal? "serial") "calls") == 2*n) "serial calls"
  requireOk (k > 0 && k ≤ n && (mode == "benchmark" || (mode == "compare" && n == k))) "scope"
  let serial ← readMatrix (← j.getObjVal? "serial") k c
  let batch ← readMatrix (← j.getObjVal? "batch") n c
  checkMeans batch (← r.getObjVal? "batch")
  if mode == "compare" then checkMeans serial (← r.getObjVal? "serial")
  requireOk (← compareRows serial (sample batch k) r) "I1 batch"
  for (key, err, flag) in [("compiled","compile_errors","compile_order"),
                            ("fused","fusion_errors","fusion_order")] do
    if opts.getObjValD flag != Json.null then
      let x ← readMatrix (← j.getObjVal? key) n c
      let stats ← r.getObjVal? key
      timing stats (2*n) (← countOf opts "repeat")
      checkMeans x stats
      let e ← r.getObjVal? err
      requireOk (← compareRows batch x e) key
      requireOk (← compareRows serial (sample x k) e "serial_") key
    else
      requireOk (j.getObjValD key == Json.null && r.getObjValD key == Json.null) "unexpected variant"
  let scope := if k == n then "FULL" else "PARTIAL"
  return s!"{scope} serial={k}/{n} batch CaCE={effectNum batch}/{unit*n}"

def metrics (j : Json) : Check String := do
  let cases ← j.getArr?
  requireOk (cases.size == 100) "sample count"
  for row in cases, i in [:100] do
    let a ← (← (← row.getObjVal? "red").getArr?).mapM Json.getNat?
    let b ← (← (← row.getObjVal? "green").getArr?).mapM Json.getNat?
    requireOk (a.size == i+1 && b.size == a.size) "sample length"
    let xs := a.toList.zipWith (fun x y => (Int.ofNat x, Int.ofNat y)) b.toList
    let d := CaCE.total xs
    ratio row "actual" d (100*a.size)
    ratio row "repeat" (CaCE.total (xs ++ xs)) (200*a.size)
    requireOk ((← number row "same") == 0 &&
      (← number row "reverse") == -(← number row "actual")) "symmetry"
  return "M1"

def main (args : List String) : IO Unit := do
  let brief := args.head? == some "summary"
  let m1 := args.head? == some "metrics"
  let paths := if brief || m1 then args.drop 1 else args
  if paths.isEmpty then throw (IO.userError "expected result paths")
  for path in paths do
    let data ← IO.FS.readFile path
    let check : Check String := do
      let j ← Json.parse data
      if m1 then return ← metrics j
      if brief then
        summary j
        return "SUMMARY ONLY"
      verifyFile j
    match check with
    | .ok msg => IO.println s!"{path}: {msg}"
    | .error reason => throw (IO.userError s!"REJECT {path}: {reason}")
