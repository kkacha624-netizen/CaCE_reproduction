import K5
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

def history (dir : System.FilePath) (k5 := false) : IO Unit := do
  let j ← read (dir / "beam.json")
  unless k5 do checkIO "beam" (decisions j)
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
  IO.println s!"history OK: {rows.size}"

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

def tuning (j : Json) : Check (List Nat) := do
  let rows ← j.getArr?
  requireOk (rows.size == K5.grid.length) "grid length"
  let mut good : List (Nat × List Nat) := []
  for row in rows, cfg in K5.grid do
    requireOk (row.getObjValD "config" == toJson cfg) "grid order"
    if row.getObjValD "error" != .null then continue
    let errs ← (← (← row.getObjVal? "errors").getArr?).mapM decimal
    let ts ← (← row.getObjVal? "samples").getArr?
    requireOk (ts.size == 2 && errs.size == 2) "both sizes"
    let med ← ts.mapM fun x => timeStats (Json.mkObj [("samples",x)]) 7
    if errs.all (fun e => 0 ≤ e && e*100000 ≤ ten) then
      good := good ++ [(K5.score med[0]! med[1]!,cfg)]
  let some best := K5.winner (good.map Prod.fst) | throw "no valid config"
  let some (_,cfg) := good.find? (fun r => r.1 == best) | throw "missing winner"
  return cfg

def checkTune (dir : System.FilePath) : IO Json := do
  let cfg ← checkIO "tuning" (tuning (← read (dir / "grid.json")))
  unless (← read (dir / "winner.json")) == toJson cfg do throw (IO.userError "REJECT wrong winner")
  IO.println s!"tuning OK {cfg}"
  return toJson cfg

def checkFive (dir : System.FilePath) : IO Unit := do
  let cfg ← checkTune dir
  let status ← read (dir / "status.json")
  let done ← checkIO "tasks" (fromJson? (status.getObjValD "done") : Check (List String))
  for mode in [0,1] do
    for size in [4096,3616] do
      for cycle in [0,1] do
        for method in ["library","compiled","direct"] do
          let label := s!"A{mode}b{size}"
          let stem := s!"{label}-{cycle}-{method}"
          let row ← read (dir / (stem ++ ".round.json"))
          checkIO stem do
            requireOk (row.getObjValD "label" == .str label && row.getObjValD "method" == .str method &&
              (← countOf row "cycle") == cycle) "micro identity"
            let _ ← timeStats row 51
            let e ← number row "max_abs"
            requireOk (e ≥ 0 && row.getObjValD "passed" == .bool (decide (e*100000 ≤ ten))) "micro error"
  let p := K5.picks
  let seeds := [("C2",p[0]!),("C3",p[6]!),("E1",p[1]!),("E2",p[2]!),("E3",p[3]!),("E4",p[4]!)]
  let mut good : List (Nat × List Nat) := []
  for (label,ids) in seeds do
    let mut ok := true
    let mut ns := 0
    for i in [0,1] do
      let row ← read (dir / s!"{label}-{i}-variant.round.json")
      ok := ok && row.getObjValD "passed" == .bool true
      ns := ns + (← checkIO label (timeStats row 51))
    if ok then good := good ++ [(ns,ids)]
  let parents := ((good.mergeSort (fun a b => a.1 ≤ b.1)).take 2).map Prod.snd
  let beam ← read (dir / "beam.json")
  let picks ← checkIO "feedback" do
    requireOk (!parents.isEmpty && beam.getObjValD "parents" == toJson parents) "parents"
    let rows ← (← beam.getObjVal? "rows").getArr?
    let ps := (← rows.mapM parsePoint).toList
    requireOk (ps.map Point.ids == K5.moves parents) "moves"
    let ids := (keep 4 ps).map Point.ids
    requireOk (beam.getObjValD "selected" == toJson ids) "frontier"
    return ids
  let cases := seeds ++ [("B1",[]),("B2",[]),("B3",[]),("B4",[]),("C1",[]),
    ("C4",p[0]!),("C5",p[6]!),("C6",[]),("C7",p[0]!),("C8",p[6]!)] ++
    (List.range picks.length).map (fun i => (s!"D{i}",picks[i]!))
  for (label,ids) in cases do
    let data ← read (dir / (label ++ "-config.json"))
    let n := if label == "B1" then 1 else if label == "B2" then 2 else
      if label == "B3" then 16 else if label == "B4" || (label.startsWith "C" &&
        label != "C2" && label != "C3") then 32 else 0
    checkIO label do
      requireOk ((← countOf data "prefix") == n && data.getObjValD "config" ==
        (if n == 0 then .null else cfg)) "prefix/config"
      requireOk (data.getObjValD "compiled" == .bool (!label.startsWith "B") &&
        data.getObjValD "fusion" == .bool (["C6","C7","C8"].contains label)) "mode"
    paired dir label ids
  for i in [1,2,3,4] do
    let j ← read (dir / s!"E{i}-probe.json")
    checkIO "probe" do
      let layers ← (← j.getObjVal? "layers").getArr?
      let offset ← countOf j "offset"
      let n ← countOf j "count"
      requireOk (layers.size == 49 && offset%4096 == 0 && offset < 20000 &&
        n == min 4096 (20000-offset)) "probe shape"
      let checks ← j.getObjVal? "checks"
      let mut exactMatch := true
      for mode in ["fp","bf","fp_c","bf_c"] do
        let e ← number (← checks.getObjVal? mode) "max_abs"
        requireOk (e ≥ 0) "delta"
        exactMatch := exactMatch && e == 0
      requireOk (j.getObjValD "exact" == .bool exactMatch) "probe mismatch"
      for row in layers, k in [:49] do
        requireOk ((← countOf row "block") == k+3) "block"
        for key in ["fp-vs-bf","fp_c-vs-bf_c","fp-vs-fp_c","bf-vs-bf_c"] do
          let d ← row.getObjVal? key
          requireOk ((← countOf d "worst") < n && (← number d "max_abs") ≥ 0 &&
            (← number d "mean_abs") ≥ 0) "probe stats"
  let expected := ["reference","tune","A0","A1","beam","probeE1","probeE2","probeE3","probeE4"] ++
    cases.map Prod.fst
  unless done.length == expected.length && expected.all done.contains &&
      status.getObjValD "failed" == .arr #[] && status.getObjValD "skipped" == .arr #[] do
    throw (IO.userError "incomplete K5")
  history dir true
  IO.println "K5 OK. Micro and probe errors are reported scalars."


def main (args : List String) : IO Unit := do
  match args with
  | ["k5", dir] => checkFive dir
  | ["tune", dir] => discard (checkTune dir)
  | ["campaign", dir] => campaign dir
  | ["history", dir] => history dir
  | ["decisions", path] => checkIO path (decisions (← read path))
  | "times" :: paths => do
    if paths.isEmpty then throw (IO.userError "no rounds")
    for path in paths do
      let median ← checkIO path (timeStats (← read path) 51)
      IO.println s!"{path} median_ns={median}"
  | _ => throw (IO.userError "k5 DIR | tune DIR | campaign DIR | history DIR | decisions beam.json | times ROUND...")
