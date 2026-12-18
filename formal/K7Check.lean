import RoundChecks
open Lean Replay Verify K7
def checkBars (dir : Dir) := barsStudy dir [42,43] [[230,26],[128,128],[26,230]] 256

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
