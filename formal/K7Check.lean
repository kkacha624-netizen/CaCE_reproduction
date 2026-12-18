import K7
import Replay
import Profile
open Lean Replay Verify K7
abbrev Dir := System.FilePath

def checkSum (y : Matrix) (claim : Json) : Check Unit := do
  let some v := decode64 (← countOf claim "value") | throw "invalid binary64"
  requireOk (close64 v (effectNum y) (y.size/2)) "REJECT GPU reduction"
  if claim.getObjValD "aggregate" != .null then
    ratio claim "aggregate" v (2^1074 : Nat)

def verify (dir : Dir) (tag key : String) (ref : Matrix) (reduce := false) :
    IO (Bool × Int × Json) := do
  let data ← read (dir / (tag ++ ".evidence.json"))
  checkIO tag do
    let claim ← data.getObjVal? "claim"
    requireOk (claim.getObjValD "reference" == .str key) "wrong reference"
    let raw ← data.getObjVal? "output"
    let y ← readMatrix raw (ref.size/2) ref[0]!.size
    let ok ← compareRows ref y claim
    let v := effectNum y
    ratio claim "cace" v (unit*(ref.size/2))
    requireOk (claim.getObjValD "passed" == .bool ok) "I1"
    if reduce then checkSum y claim
    return (ok,v,raw)

def times (j : Json) (n : Nat) : Check (Nat × Nat) := do
  let ts ← (← (← j.getObjVal? "samples").getArr?).mapM Json.getNat?
  requireOk (ts.size == n && ts.all (· > 0)) "sample count"
  let sorted := ts.qsort (· < ·)
  let p := sorted[n/2]!
  let total := ts.toList.sum
  if n == 51 then
    let stats ← j.getObjVal? "stats"
    for pct in [50,95,99] do
      requireOk ((← countOf stats s!"p{pct}") == sorted[K4.rankIndex n pct]!) "percentile"
    let bad := (List.range n).filter fun i => 10*ts[i]! > 11*p
    requireOk (stats.getObjValD "outliers" == toJson bad && (← countOf stats "total") == total) "summary"
  return (p,total)

def profile (dir : Dir) (name : String) (raw : Json) : IO Unit := do
  let j ← read (dir / (name ++ ".profile.json"))
  let trace ← read (dir / (name ++ ".trace.json"))
  let captured ← read (dir / (name ++ ".capture.json"))
  let valid ← checkIO name do
    let report ← Profile.aggregate trace false
    let metrics ← j.getObjVal? "metrics"
    Profile.compareReport report metrics
    let n ← countOf j "count"
    let b ← countOf j "busy_ns"
    let e ← countOf j "event_ns"
    let events ← (← (← (← j.getObjVal? "events").getObjVal? "event_ms").getArr?).mapM decimal
    requireOk (events.size == 5 && events.all (· > 0)) "GPU events"
    requireOk (((events.qsort (· < ·))[2]! - e*10^94).natAbs ≤ 10^94) "GPU median"
    requireOk (n == ((countOf report "kernels").toOption.getD 0)) "kernel count"
    if n > 0 then
      requireOk (((← number metrics "busy_ms") - b*10^94).natAbs ≤ 10^94) "busy"
    else requireOk (b == 0) "missing"
    let ok := coverage n b e
    requireOk (j.getObjValD "coverage" == .bool ok && j.getObjValD "same" == .bool (raw == captured)) "probe"
    return ok && raw == captured
  IO.println s!"{name} trace screen + identical output={valid}"

def checkBars (dir : Dir) : IO Unit := do
  for seed in [42,43] do
    let mut prior : Option (Int × Int) := none
    for i in [0,1,2] do
      let tag := s!"C{seed}-{i}"
      let ref ← checkIO tag (readMatrix (← read (dir / (tag ++ ".ref.json"))) 256 2)
      let cfg ← read (dir / (tag ++ "-config.json"))
      let expected := [[230,26],[128,128],[26,230]]
      unless cfg.getObjValD "red_counts" == toJson expected[i]! &&
          cfg.getObjValD "seed" == toJson seed do throw (IO.userError "REJECT BARS")
      for m in ["eager","compiled"] do
        let j ← read (dir / s!"{tag}-{m}.json")
        for phase in ["first","warm"] do
          let stem := s!"{tag}-{m}-{phase}"
          let data ← read (dir / (stem ++ ".evidence.json"))
          let t ← checkIO stem do
            for k in ["input_sha256","model_sha256","seed","red_counts","red"] do
              requireOk ((← (← data.getObjVal? "claim").getObjVal? k) == (← cfg.getObjVal? k)) k
            times (← j.getObjVal? phase) (if phase == "first" then 1 else 11)
          let (ok,x,_) ← verify dir stem tag ref
          let a := effectNum ref
          let sign := decide ((x-a).natAbs < a.natAbs)
          IO.println s!"{stem} I1={ok} sign certified={sign} ns={t.1}"
          if m == "compiled" && phase == "warm" then
            if let some (b,y) := prior then
              let cert := decide ((x-a).natAbs+(y-b).natAbs < (a-b).natAbs)
              IO.println s!"{tag} vs previous order certified={cert}"
            prior := some (a,x)

def reference (dir : Dir) (key : String) : IO Matrix := do
  checkIO key (readMatrix (← read (dir / (key ++ ".ref.json"))) 10000 10)

def campaign (dir : Dir) (mode : String) : IO Unit := do
  let j ← read (dir / "status.json")
  let done ← checkIO "done" (fromJson? (j.getObjValD "done") : Check (List String))
  let runs := ["A0","A1","A2","A3","A4"]
  let ds := ["D0","D1","D2","D3"]
  let wanted := ["reference","B","C","E","F"] ++ runs ++ ds ++
    (if j.getObjValD "checkpoint" == .str "requested" then ["CM"] else [])
  unless done.contains "reference" && done.eraseDups == done && done.all wanted.contains &&
    (mode == "partial" || (mode == "all" && done.length == wanted.length &&
      j.getObjValD "failed" == .arr #[] && j.getObjValD "skipped" == .arr #[])) do
    throw (IO.userError "REJECT incomplete K7")
  let ref ← reference dir "serial"
  let env ← read (dir / "environment.json")
  for label in done.filter (fun k => k != "C" && k != "reference" && k != "CM") do
    let cfg ← read (dir / (label ++ "-config.json"))
    checkIO label do
      for k in ["input_sha256","model_sha256","hardware","torch","hip"] do
        requireOk ((← cfg.getObjVal? k) == (← env.getObjVal? k)) k
      let cache := if ["A2","A3","D2","D3"].contains label then label else "shared"
      requireOk (cfg.getObjValD "cache" == .str cache &&
        cfg.getObjValD "benchmark" == .bool (!["D0","D2"].contains label)) "config"
  if done.contains "C" then checkBars dir
  let mut flags := []
  let mut first := Json.null
  let mut same := true
  for label in (runs ++ ["B","E","CM"]).filter done.contains do
    let key := if label == "CM" then "CM" else "serial"
    let base ← if key == "CM" then reference dir key else pure ref
    let methods := if label == "B" then ["host","gpu","block","pinned","overlap","resident_cpu","resident_gpu","resident_block"]
      else if label == "E" then ["F3","both"] else if label == "CM" then ["fp32","F3"]
      else ["fp32","F0","F3"]
    let initial ← read (dir / (label ++ "-initial.json"))
    for cycle in [0,1] do
      let mut control := (0,0)
      let mut eligible := true
      for method in methods do
        let tag := s!"{label}-{cycle}-{method}"
        let row ← read (dir / (tag ++ ".round.json"))
        let t ← checkIO tag do
          let _ ← times (← initial.getObjVal? method) 1
          requireOk (row.getObjValD "stem" == .str tag) "round"
          times row 51
        let (ok,_,raw) ← verify dir tag key base (label == "B")
        if method == methods.head! then
          control := t
          eligible := ok
        let win := eligible && ok && t.1 < control.1 && t.2 < control.2
        IO.println s!"{tag} I1={ok} p50_ns={t.1} faster than control={win} <200ms={ok && t.1 < 200000000} <190ms={ok && t.1 < 190000000}"
        if runs.contains label && method == "F3" then
          if first == .null then first := raw
          same := same && raw == first
          flags := (win && t.1 < 200000000) :: flags
        if label == "E" && cycle == 1 then profile dir ("E-" ++ method) raw
  IO.println s!"F3 all five paired wins + I1 + below 200ms={flags.length == 10 && allPass flags}, saved bits equal={flags.length == 10 && same}"
  for label in ds.filter done.contains do
    for m in ["fp32","pick0","pick6"] do
      let stem := label ++ "-" ++ m
      let (ok,_,raw) ← verify dir stem "serial" ref
      IO.println s!"{stem} I1={ok}"
      profile dir stem raw
  if done.contains "F" then
    let changed ← reference dir "changed"
    unless changed != ref do throw (IO.userError "REJECT unchanged reference")
    for p in ["cold","resize","swap","restore"] do
      let stats ← read (dir / s!"F-{p}.json")
      for k in ["first","warm"] do
        let t ← checkIO p do
          requireOk ((← countOf stats "batch") == (if p == "resize" then 2048 else 4096)) "batch"
          times (← stats.getObjVal? k) (if k == "first" then 1 else 11)
        let (ok,_,_) ← verify dir s!"F-{p}-{k}" (if p == "swap" then "changed" else "serial")
          (if p == "swap" then changed else ref)
        IO.println s!"F-{p}-{k} I1={ok} ns={t.1}"
  IO.println s!"K7 {mode} records consistent"

def main (args : List String) : IO Unit := do
  match args with
  | ["sum",file] =>
    let j ← read file
    checkIO "sum" do checkSum (← readMatrix (← j.getObjVal? "bits") 10000 10) j
  | [mode,dir] => campaign dir mode
  | _ => throw (IO.userError "all DIR | partial DIR | sum FILE")
