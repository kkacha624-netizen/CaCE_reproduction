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

def reference (dir : Dir) (key : String) : IO Matrix := do
  checkIO key (readMatrix (← read (dir / (key ++ ".ref.json"))) 10000 10)

def barsStudy (dir : Dir) (seeds : List Nat) (expected : List (List Nat)) (pairs : Nat)
    (moments := false) : IO Unit := do
  let mut values : List (Nat × String × Int) := []
  for seed in seeds do
    let mut prior : List (String × Int × Int) := []
    for i in (List.range expected.length) do
      let tag := s!"C{seed}-{i}"
      let ref ← checkIO tag (readMatrix (← read (dir / (tag ++ ".ref.json"))) pairs 2)
      let cfg ← read (dir / (tag ++ "-config.json"))
      values := (i,"serial",effectNum ref) :: values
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
          if phase == "warm" then values := (i,m,x) :: values
          let a := effectNum ref
          let sign := decide ((x-a).natAbs < a.natAbs)
          IO.println s!"{stem} I1={ok} sign certified={sign} ns={t.1}"
          for (key,b,y) in prior do
            if key == m ++ phase then
              let cert := decide ((x-a).natAbs+(y-b).natAbs < (a-b).natAbs)
              IO.println s!"{stem} order={compare a b == compare x y} certified={cert}"
          prior := (m ++ phase,a,x) :: prior
  if moments then
    let rows ← checkIO "F" (← read (dir / "F.json")).getArr?
    unless rows.size == 3*expected.length do throw (IO.userError "F rows")
    for i in [:expected.length] do
      for m in ["serial","eager","compiled"], k in [:3] do
        let xs := (values.filter (fun v => v.1 == i && v.2.1 == m)).map (·.2.2)
        let n := xs.length
        let d := unit*pairs
        let row := rows[i*3+k]!
        checkIO "F moments" do
          requireOk (n == seeds.length && n > 1 && row.getObjValD "mode" == .str m) "method"
          ratio row "red" (9-2*(i:Int)) 10
          ratio row "mean" xs.sum (n*d)
          ratio row "variance" ((n:Int)*(xs.map fun x => x*x).sum-xs.sum*xs.sum) (n*(n-1)*d*d)

def family (extended : Bool) (name : String) : String := Id.run do
  let has := fun s => (name.toLower.splitOn s).length > 1
  if has "transpose" then return "transpose"
  if has "asmconv" then return "AsmConv"
  if has "igemm" then return if has "bf16" then "iGEMM-bf16" else "iGEMM"
  if has "_zn2ck" || has "ck::" then return "CK"
  if extended && (has "_conv.kd" || has "_k9tile" || has "_k9post") then return "custom"
  if ["_linear","_residual","_pair"].any has && !has "fused" then return "custom"
  return "other"

def probe (dir : Dir) (tag : String) (raw : Json) (extended := false) : IO Unit := do
  profile dir tag raw
  let p ← read (dir / (tag ++ ".profile.json"))
  let j ← read (dir / (tag ++ ".groups.json"))
  checkIO tag do
    let valid := p.getObjValD "coverage" == .bool true && p.getObjValD "same" == .bool true
    requireOk (j.getObjValD "usable" == .bool valid) "trace validity"
    let metrics ← p.getObjVal? "metrics"
    let names ← Profile.items ((metrics.getObjVal? "kernel_breakdown").toOption.getD (Json.mkObj []))
    let groups ← Profile.items (← j.getObjVal? "groups")
    let mut total : Int := 0
    for (key,g) in groups do
      let mut n := 0
      let mut t : Int := 0
      for (k,v) in names do
        if family extended k == key then
          n := n + (← countOf v "calls")
          t := t + (← number v "ms")
      requireOk (n > 0 && n == (← countOf g "calls") &&
        (t - (← number g "ms")).natAbs ≤ 10^94) "kernel group"
      total := total + t
    requireOk (names.all (fun x => groups.any (fun y => family extended x.1 == y.1)) &&
      (total - (← number j "total_kernel_ms")).natAbs ≤ 10^94) "group coverage"
