import K4
import Replay
open Lean Replay K4 Verify

def timeStats (row : Json) (n : Nat) : Check Nat := do
  let ts ← (← (← row.getObjVal? "samples").getArr?).mapM Json.getNat?
  requireOk (ts.size == n && ts.all (· > 0)) "timing count"
  let sorted := ts.qsort (· < ·)
  let mid := sorted[rankIndex n 50]!
  if n == 51 then
    let s ← row.getObjVal? "stats"
    for pct in [50,95,99] do
      requireOk ((← countOf s s!"p{pct}") == sorted[rankIndex n pct]!) "percentile"
    requireOk ((← countOf s "total") == ts.toList.sum) "duration"
    let bad := (List.range n).filter (fun i => 10*ts[i]! > 11*mid)
    requireOk (s.getObjValD "outliers" == toJson bad) "outliers"
    if row.getObjValD "event_ms" != .null then
      let events ← (← row.getObjVal? "event_ms").getArr?
      let snapshots ← (← row.getObjVal? "counters").getArr?
      requireOk (events.size == n && snapshots.size == n+1) "diagnostics"
      for event in events do requireOk ((← decimal event) ≥ 0) "negative event"
  return mid

def parsePoint (row : Json) : Check Point := do
  let ids ← (← (← row.getObjVal? "ids").getArr?).mapM Json.getNat?
  let t ← timeStats row 3
  let p ← number row "max_abs"
  let e ← number row "effect_error"
  let valid := decide (100000*p ≤ ten ∧ 100000*e ≤ ten)
  requireOk ((← countOf row "ns") == t && p ≥ 0 && e ≥ 0 &&
    row.getObjValD "passed" == .bool valid) "invalid timing or I1"
  return ⟨ids.toList, t, p, e, valid⟩

def decisions (j : Json) : Check Unit := do
  let rows ← (← j.getObjVal? "rows").getArr?
  requireOk (52 ≤ rows.size && rows.size ≤ 116) "history length"
  let ps ← rows.mapM parsePoint
  let seed := [[]] ++ (List.range 34).map (fun i => [i]) ++
    (List.range 17).map (fun i => [2*i,2*i+1])
  let mut seen := (ps.extract 0 52).toList
  requireOk (seen.map Point.ids == seed && ps[0]!.passed) "seed"
  let singles := (seen.filter fun p => p.passed && p.ids.length == 1).mergeSort
    (fun a b => a.prob ≤ b.prob)
  let pairs := ranked (seen.filter fun p => p.passed && p.ids.length == 2)
  let moves := singles.take 4 ++ pairs.take 4
  for _ in [:2] do
    let parents := keep 4 seen
    for a in parents do
      for b in moves do
        if b.ids.any a.ids.contains then continue
        let ids := (a.ids ++ b.ids).mergeSort
        if seen.any (fun x => x.ids == ids) then continue
        let some next := ps[seen.length]? | throw "missing trial"
        requireOk (next.ids == ids) s!"candidate {seen.length}"
        seen := seen ++ [next]
  requireOk (seen.length == ps.size) "unexpected trials"
  requireOk (j.getObjValD "selected" == toJson ((keep 8 seen).map Point.ids)) "shortlist"

def history (dir : System.FilePath) : IO Unit := do
  let j ← read (dir / "beam.json")
  checkIO "beam" (decisions j)
  let rows ← checkIO "rows" (j.getObjVal? "rows" >>= Json.getArr?)
  let root := dir / "trials"
  let ref ← checkIO "reference" (readMatrix (← read (root / "serial.evidence.json")) 10000 10)
  for row in rows, i in [:rows.size] do
    let data ← read (root / s!"{i}.evidence.json")
    checkIO s!"trial {i}" do
      requireOk (data.getObjValD "trial" == row) "metadata"
      let point ← parsePoint row
      let layers := point.ids.map fun id => s!"{35+id/2}.path.{3*(id%2)}"
      requireOk (row.getObjValD "layers" == toJson layers) "layer names"
      let x ← readMatrix (← data.getObjVal? "output") 10000 10
      let ok ← compareRows ref x row
      ratio row "cace" (effectNum x) (unit*10000)
      requireOk (row.getObjValD "passed" == .bool ok) "exact I1"
  IO.println s!"K4 history OK: {rows.size}"

def paired (dir : System.FilePath) (label : String) (ids : List Nat) : IO Unit := do
  let cfg ← read (dir / (label ++ "-config.json"))
  let env ← read (dir / "environment.json")
  let layers := ids.map fun id => s!"{35+id/2}.path.{3*(id%2)}"
  checkIO label do
    for key in ["model_sha256","input_sha256","hardware","torch","hip"] do
      requireOk ((← cfg.getObjVal? key) == (← env.getObjVal? key)) key
    requireOk (cfg.getObjValD "layers" == toJson layers) "layer set"
    requireOk (cfg.getObjValD "benchmark" == .bool (label != "fusion")) "benchmark"
    requireOk (cfg.getObjValD "find" == (if label == "fusion" then .null else .str "NORMAL")) "find"
  let mut wins := true
  let mut totals := true
  for cycle in [0,1] do
    let mut base := 0
    let mut baseTotal := 0
    for method in ["fp32","variant"] do
      let stem := s!"{label}-{cycle}-{method}"
      let row ← read (dir / (stem ++ ".round.json"))
      let data ← read (dir / (stem ++ ".evidence.json"))
      let (t,total,ok) ← checkIO stem do
        requireOk (row.getObjValD "label" == .str label && row.getObjValD "method" == .str method &&
          (← countOf row "cycle") == cycle) "round identity"
        requireOk (data.getObjValD "schema" == .str "k3-v1") "evidence"
        let _ ← verifyFile data
        let claim ← data.getObjVal? "claim"
        for key in ["max_abs","effect_error","cace","passed"] do
          requireOk ((← row.getObjVal? key) == (← claim.getObjVal? key)) key
        let t ← timeStats row 51
        return (t, ← countOf (← row.getObjVal? "stats") "total", ← (← row.getObjVal? "passed").getBool?)
      if method == "fp32" then
        unless ok do throw (IO.userError "REJECT fp32")
        base := t
        baseTotal := total
      else
        wins := wins && improves base t ok
        totals := totals && improves baseTotal total ok
  IO.println s!"{label}: both medians + I1={wins}, both totals + I1={totals}"

def campaign (dir : System.FilePath) : IO Unit := do
  let status ← read (dir / "status.json")
  let beam ← read (dir / "beam.json")
  checkIO "beam" (decisions beam)
  let picks ← checkIO "selected" (fromJson? (beam.getObjValD "selected") : Check (List (List Nat)))
  for (key, ids) in [("block45",[20,21]), ("block44",[18,19]), ("fusion",[])] do
    paired dir key ids
  for ids in picks, i in [:picks.length] do
    unless ids == [18,19] || ids == [20,21] do paired dir s!"pick{i}" ids
  for size in [4096,3616] do
    for cycle in [0,1] do
      for method in ["library","64","128"] do
        let stem := s!"micro{size}-{cycle}-{method}"
        let row ← read (dir / (stem ++ ".round.json"))
        checkIO stem do
          let _ ← timeStats row 51
          let err ← number row "max_abs"
          requireOk (err ≥ 0 && row.getObjValD "passed" == .bool (decide (err*100000 ≤ ten))) "micro error"
  unless status.getObjValD "failed" == .arr #[] do throw (IO.userError "REJECT incomplete campaign")
  IO.println "Rounds OK. Micro errors are reported scalars only."

def main (args : List String) : IO Unit := do
  match args with
  | ["campaign", dir] => campaign dir
  | ["history", dir] => history dir
  | ["decisions", path] => checkIO path (decisions (← read path))
  | "times" :: paths => do
    if paths.isEmpty then throw (IO.userError "no rounds")
    for path in paths do
      let median ← checkIO path (timeStats (← read path) 51)
      IO.println s!"{path} median_ns={median}"
  | _ => throw (IO.userError "history DIR | decisions beam.json | times ROUND...")
