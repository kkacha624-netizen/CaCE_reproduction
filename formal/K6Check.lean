import K6
import Replay
open Lean Verify Replay K6

abbrev Dir := System.FilePath
def labels := ["A","B","L","C"]
def modes := ["fp32","pick0","pick6"]
def runs := [0,1].flatMap fun r => [0,1].flatMap fun t =>
  [0,1].flatMap fun c => [0,1].map fun b => s!"D{b}{c}{t}{r}"
def finals := (List.range 7).map (fun i => s!"F{i}")

def samples (ts : Json) (n : Nat) : Check (Array Nat) := do
  let values ← (← ts.getArr?).mapM Json.getNat?
  requireOk (values.size == n && values.all (· > 0)) "invalid samples"
  return values

def tune (key : String) (j : Json) : Check String := do
  requireOk (labels.contains key) "shape"
  let names := if key == "A" || key == "C" then ["flat","pair"] else ["flat","wide"]
  let rows ← (← j.getObjVal? "rows").getArr?
  requireOk (rows.size == names.length) "missing candidates"
  let mut good : List (Nat × String) := []
  for row in rows, name in names do
    requireOk (row.getObjValD "config" == .str name) "config"
    if row.getObjValD "error" != .null then continue
    let errors ← (← (← row.getObjVal? "errors").getArr?).mapM decimal
    let times ← (← row.getObjVal? "samples").getArr?
    requireOk (times.size == 2 && errors.size == 2) "both sizes"
    let med ← times.mapM fun t => do
      return ((← samples t 7).qsort (· < ·))[3]!
    if errors.all (fun e => 0 ≤ e && e*100000 ≤ ten) then
      good := good ++ [(K5.score med[0]! med[1]!,name)]
  let some (score,w) := (good.mergeSort (fun a b => a.1 ≤ b.1)).head? | throw "no eligible config"
  requireOk (K5.winner (good.map Prod.fst) == some score && j.getObjValD "winner" == .str w) "winner"
  return w

def verifyOutput (ref : Matrix) (serial evidence stats : Json) : Check (Matrix × Bool) := do
  requireOk (evidence.getObjValD "serial" == serial && evidence.getObjValD "schema" == .str "k3-v1"
    && (← countOf evidence "pairs") == 10000 && (← countOf evidence "classes") == 10) "reference"
  let y ← readMatrix (← evidence.getObjVal? "output") 10000 10
  let claim ← evidence.getObjVal? "claim"
  for key in ["max_abs","effect_error","cace","passed"] do
    requireOk ((← stats.getObjVal? key) == (← claim.getObjVal? key)) key
  let ok ← compareRows ref y claim
  ratio claim "cace" (effectNum y) (unit*10000)
  requireOk (claim.getObjValD "passed" == .bool ok) "I1"
  return (y,ok)

def counts (ref y : Matrix) (stats : Json) : Check Unit := do
  let mut ds : Array Nat := #[]
  let mut images := 0
  let mut elements := 0
  for a in ref, b in y do
    let mut row := []
    for p in a, q in b do
      let d := (Int.ofNat p-q).natAbs
      ds := ds.push d
      row := d :: row
    let k := exceeding row
    if k > 0 then images := images+1
    elements := elements+k
  requireOk ((← countOf stats "images") == images && (← countOf stats "elements") == elements) "exceedances"
  -- Many equal FP32 deltas (often zero). Bound the sorting work on ties.
  let sorted := (ds.toList.mergeSort).toArray
  let qs ← (← stats.getObjVal? "quantiles").getArr?
  requireOk (qs.size == 3) "quantiles"
  for q in qs, p in [950,990,999] do
    requireOk (agrees (← decimal q) sorted[(ds.size*p+999)/1000-1]! unit) "quantile"

def repro (dir : Dir) (ref : Matrix) (serial : Json) (tasks : List String) : IO Unit := do
  let comparison ← read (dir / "comparison.json")
  let rows ← checkIO "comparison" comparison.getArr?
  requireRows rows
  for name in modes do
    let mut base := Json.null
    let mut first := ""
    for label in tasks do
      let stem := label ++ "-" ++ name
      let stats ← read (dir / (stem ++ ".json"))
      let ev ← read (dir / (stem ++ ".evidence.json"))
      let raw := ev.getObjValD "output"
      if first.isEmpty then
        first := label
        base := raw
      let same := base == raw
      let ok ← checkIO stem do
        let (y,ok) ← verifyOutput ref serial ev stats
        counts ref y stats
        let entries := rows.filter fun r => r.getObjValD "label" == .str label && r.getObjValD "model" == .str name
        requireOk (entries.size == 1) "comparison key"
        let r := entries[0]!
        requireOk (r.getObjValD "vs" == .str first && r.getObjValD "output_equal" == .bool same &&
          r.getObjValD "passed" == .bool ok && r.getObjValD "images" == stats.getObjValD "images") "bit comparison"
        let ids := if name == "fp32" then [] else if name == "pick0" then K5.picks[0]! else K5.picks[6]!
        requireOk (stats.getObjValD "ids" == toJson ids) "layer ids"
        for k in ["benchmark","isolated","tail"], idx in [1,2,3] do
          requireOk (stats.getObjValD k == .bool (label.toList[idx]! == '1')) k
        return ok
      IO.println s!"{stem} I1={ok} bits_equal_to_{first}={same}"
where
  requireRows (rows : Array Json) : IO Unit := do
    unless rows.size == tasks.length*3 do throw (IO.userError "REJECT comparison count")

def checkRound (stats : Json) : Check (Nat × Nat) := do
  let v ← samples (← stats.getObjVal? "samples") 51
  let ts := v.qsort (· < ·)
  let s ← stats.getObjVal? "stats"
  for pct in [50,95,99] do
    requireOk ((← countOf s s!"p{pct}") == ts[K4.rankIndex 51 pct]!) "percentile"
  let total := v.toList.sum
  let outliers := (List.range 51).filter (fun i => 10*v[i]! > 11*ts[25]!)
  requireOk ((← countOf s "total") == total && s.getObjValD "outliers" == toJson outliers) "times"
  return (ts[25]!,total)

def paired (dir : Dir) (ref : Matrix) (serial : Json) (label : String) : IO Unit := do
  let cfg ← read (dir / (label ++ "-config.json"))
  let env ← read (dir / "environment.json")
  for k in ["model_sha256","input_sha256","hardware","torch","hip"] do
    checkIO label do requireOk ((← cfg.getObjVal? k) == (← env.getObjVal? k)) k
  let improved := ["F1","F4","F5","F6"].contains label
  let later := ["F2","F4","F6"].contains label
  let fuse := ["F3","F5","F6"].contains label
  for k in ["first","second","middle","late"], src in ["C","A","B","L"] do
    let early := k == "first" || k == "second"
    let key := if k == "first" && !fuse then "A" else src
    let expected ← if early && !improved then pure (Json.str "base")
      else if !early && !later then pure Json.null
      else do
        let j ← read (dir / (key ++ ".json"))
        pure (Json.str (← checkIO key (tune key j)))
    unless cfg.getObjValD k == expected && cfg.getObjValD "fused" == .bool fuse do
      throw (IO.userError s!"REJECT {label} {k}")
  let mut wins := true
  let mut target := true
  for i in [0,1] do
    let mut base := (0,0)
    for m in ["fp32","variant"] do
      let stem := s!"{label}-{i}-{m}"
      let row ← read (dir / (stem ++ ".round.json"))
      let ev ← read (dir / (stem ++ ".evidence.json"))
      let (ok,t) ← checkIO stem do
        requireOk (row.getObjValD "label" == .str label && row.getObjValD "method" == .str m &&
          (← countOf row "cycle") == i) "identity"
        let (_,ok) ← verifyOutput ref serial ev row
        return (ok,← checkRound row)
      if m == "fp32" then
        unless ok do throw (IO.userError "REJECT FP32")
        base := t
      else
        wins := wins && ok && t.1 < base.1 && t.2 < base.2
        target := target && ok && t.1 < 200000000
  IO.println s!"{label} paired improvement + I1={wins}, both below 200ms + I1={target}"

def main (args : List String) : IO Unit := do
  if let ["tune",k,file] := args then
    let w ← checkIO k (tune k (← read file))
    IO.println w
    return
  let [mode,path] := args | throw (IO.userError "all | partial DIR or tune KEY FILE")
  let dir : Dir := path
  let status ← read (dir / "status.json")
  let done ← checkIO "status" (fromJson? (status.getObjValD "done") : Check (List String))
  let expected := ["reference"] ++ labels ++ finals ++ runs
  unless done.contains "reference" && done.eraseDups == done && done.all expected.contains do
    throw (IO.userError "REJECT status")
  unless mode == "partial" || (mode == "all" && done.length == expected.length &&
      status.getObjValD "failed" == .arr #[] && status.getObjValD "skipped" == .arr #[]) do
    throw (IO.userError "REJECT incomplete K6")
  let serial ← read (dir / "serial.evidence.json")
  let ref ← checkIO "serial" (readMatrix serial 10000 10)
  for k in labels.filter done.contains do
    let w ← checkIO k (tune k (← read (dir / (k ++ ".json"))))
    IO.println s!"{k} winner={w}"
  for label in finals.filter done.contains do paired dir ref serial label
  let ds := done.filter runs.contains
  unless ds.isEmpty do repro dir ref serial ds
  IO.println s!"K6 {mode} checks OK. Micro errors: reported scalars."
