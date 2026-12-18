import RoundChecks
import K8
open Lean Replay Verify

def family (name : String) : String := Id.run do
  let has := fun s => (name.toLower.splitOn s).length > 1
  if has "transpose" then return "transpose"
  if has "asmconv" then return "AsmConv"
  if has "igemm" then return if has "bf16" then "iGEMM-bf16" else "iGEMM"
  if has "_zn2ck" || has "ck::" then return "CK"
  if ["_linear","_residual","_pair"].any has && !has "fused" then return "custom"
  return "other"

def probe (dir : Dir) (tag : String) (raw : Json) : IO Unit := do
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
        if family k == key then
          n := n + (← countOf v "calls")
          t := t + (← number v "ms")
      requireOk (n > 0 && n == (← countOf g "calls") &&
        (t - (← number g "ms")).natAbs ≤ 10^94) "kernel group"
      total := total + t
    requireOk (names.all (fun x => groups.any (fun y => family x.1 == y.1)) &&
      (total - (← number j "total_kernel_ms")).natAbs ≤ 10^94) "group coverage"

def flags (label : String) : Json := Id.run do
  let mut xs := []
  unless ["B0","B1","D0"].contains label do xs := [("MIOPEN_FIND_MODE", .str "NORMAL")]
  if ["B2","B3"].contains label then xs := ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM", .str "0") :: xs
  if label == "B3" then
    xs := [("MIOPEN_DEBUG_CONV_WINOGRAD", .str "1"),("MIOPEN_DEBUG_CONV_DIRECT", .str "0")] ++ xs
  if ["D1","D2"].contains label then
    xs := ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS", .str (if label == "D1" then "1" else "0")) :: xs
  return Json.mkObj xs

def batches (ref : Matrix) (raw : Json) : Check (List Nat) := do
  let y ← readMatrix raw 10000 10
  let mut counts := #[0,0,0,0,0]
  for i in [:20000] do
    let mut ds := []
    for a in ref[i]!, b in y[i]! do
      ds := (Int.ofNat a - b).natAbs :: ds
    counts := counts.modify (i/4096) (· + K6.exceeding ds)
  return counts.toList

def main (args : List String) : IO Unit := do
  let [mode,path] := args | throw (IO.userError "all|partial DIR")
  let dir : Dir := path
  let j ← read (dir / "status.json")
  let done ← checkIO "done" (fromJson? (j.getObjValD "done") : Check (List String))
  let runs := ["A0","A1","A2","A3","A4","A5"]
  let wanted := ["reference","B0","B1","B2","B3","C","D0","D1","D2","E","F","G"] ++ runs ++
    (if j.getObjValD "checkpoint" == .str "requested" then ["CM"] else [])
  unless done.contains "reference" && done.eraseDups == done && done.all wanted.contains &&
    (mode == "partial" || (mode == "all" && done.length == wanted.length &&
      j.getObjValD "failed" == .arr #[] && j.getObjValD "skipped" == .arr #[])) do
    throw (IO.userError "REJECT incomplete K8")
  let base ← reference dir "serial"
  let env ← read (dir / "environment.json")
  let mut repeatScores : List (String × Nat) := []
  for label in done do
    if label == "reference" then continue
    if label == "F" then
      barsStudy dir (List.range' 42 10) [[230,26],[179,77],[128,128],[77,179],[26,230]] 1024 true
      continue
    let cfg ← read (dir / (label ++ "-config.json"))
    checkIO label do
      let cache := if ["A0","A1","A2","C","E"].contains label then "shared" else label
      requireOk (cfg.getObjValD "benchmark" == .bool (!["B0","D0"].contains label) &&
        cfg.getObjValD "flags" == flags label && cfg.getObjValD "cache" == .str cache) "settings"
      for k in ["input_sha256","model_sha256","hardware","torch","hip"] do
        if label != "CM" || k != "model_sha256" then
          requireOk ((← cfg.getObjVal? k) == (← env.getObjVal? k)) k
    if label.startsWith "D" then
      for m in ["fp32","pick0","pick6"] do
        let mut prior := Json.null
        for size in ["natural","padded"] do
          let tag := s!"{label}-{m}-{size}"
          let (ok,_,raw) ← verify dir tag "serial" base
          let t ← checkIO tag (times (← read (dir / (tag ++ ".timing.json"))) 5)
          let counts ← checkIO tag (batches base raw)
          IO.println s!"{tag} I1={ok} ns={t.1} excess={counts}"
          if size == "padded" then IO.println s!"padding bit equality={prior == raw}"
          prior := raw
          probe dir tag raw
      continue
    let key := if label == "CM" then "CM" else "serial"
    let ref ← if key == "CM" then reference dir key else pure base
    let methods := match label with
      | "C" => ["C0","C1","C2","C3","C4","C5","C6"]
      | "E" => ["E0","E1","E2","E3"]
      | "CM" => ["fp32","F3","both","gpu"]
      | _ => ["F3","both"]
    let first ← read (dir / (label ++ "-initial.json"))
    let mut scores := []
    for m in methods do
      let cold ← checkIO m do times (← first.getObjVal? m) 1
      let mut valid := true
      let mut slow := 0
      for c in [0,1] do
        let tag := s!"{label}-{c}-{m}"
        let gpu := ["C0","C1","C2","C3","C4","C5","C6","gpu"].contains m
        let (ok,v,raw) ← verify dir tag key ref gpu
        let t ← checkIO tag (times (← read (dir / (tag ++ ".round.json"))) 51)
        valid := valid && ok && compare v 0 == compare (effectNum ref) 0
        slow := max slow t.1
        if c == 1 && label != "C" && label != "CM" then probe dir s!"{label}-{m}" raw
      let target := if ["C0","C1","C2","C3","C4"].contains m then 195000000 else 190000000
      IO.println s!"{label}-{m} first={cold.1} worst_p50={slow} eligible={valid} target={valid && slow < target}"
      if valid then
        if runs.contains label then repeatScores := (m,slow) :: repeatScores
        if label != "C" || target == 190000000 then scores := slow :: scores
    unless scores.isEmpty do IO.println s!"{label} best eligible resident ns={K8.winner scores}"
  for m in ["F3","both"] do
    let xs := (repeatScores.filter (·.1 == m)).map Prod.snd
    IO.println s!"{m} eligible A={xs.length}/6 all under 190ms={K8.repeatPass xs}"
  IO.println s!"K8 {mode} records consistent"
