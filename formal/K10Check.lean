import RoundChecks
import K10
open Lean Replay Verify K10

def methods (k : String) :=
  if k.startsWith "A" then ["both","linear","C4","C5"]
  else if k == "B" then ["B0","B1","B2","B3","B4","B5"]
  else if k == "C" then ["linear","tuned"]
  else if k.startsWith "D" then ["linear","pick6","post6","pick0"]
  else if k == "E" then ["linear","preheat"]
  else if k == "CM" then ["fp32","C4","C5"]
  else []

def summary10 (tag : String) (xs : List Nat) (ok : Bool) : IO (Bool × Bool) := do
  let a := xs.toArray.qsort (· < ·)
  let q := fun p => a[K4.rankIndex a.size p]!
  let goal := pass xs (q 50) (q 95) (q 99) ok false
  let stretch := pass xs (q 50) (q 95) (q 99) ok true
  IO.println s!"{tag} n={a.size} p50/95/99/max ns={q 50}/{q 95}/{q 99}/{q 100} <180={a.size-bad xs 180000000} >=190={bad xs 190000000} accuracy={ok} required={goal} stretch={stretch}"
  return (goal,stretch)

def distribution10 (raw : Json) (ref : Matrix) : Check (Array Nat) := do
  let y ← readMatrix raw 10000 10
  let mut bins := #[0,0,0,0]
  for a in ref, b in y do
    for x in a, z in b do
      let d := (Int.ofNat x-z).natAbs
      bins := bins.modify (bin d) (· + 1)
  return bins

def expected10 (dir : Dir) (m : String) : IO Nat := do
  if m == "B1" || m == "post6" then return 315
  if m == "B3" then return 235
  if m == "B4" then return 240
  if m != "B5" then return 160
  let j ← read (dir / "B-search.json")
  let mut n := 160
  for i in [19:52] do
    if (j.getObjValD (toString i)).getObjValD "winner" == .str "post" then n := n+5
  return n

def allCustom (dir : Dir) (name : String) : IO Nat := do
  let trace ← read (dir / s!"{name}.trace.json")
  checkIO name do
    let mut n := 0
    for event in (← (← trace.getObjVal? "traceEvents").getArr?) do
      if event.getObjValD "cat" == .str "kernel" then
        let key ← (← event.getObjVal? "name").getStr?
        if family true key == "custom" then n := n+1
    return n

def checkF (dir : Dir) (base : Matrix) (complete : Bool) : IO Unit := do
  if !complete && !(← (dir / "changed.ref.json").pathExists) then return
  let changed ← reference dir "changed"
  unless changed != base do throw (IO.userError "unchanged reference")
  let reordered := (base.extract 0 10000).reverse ++ (base.extract 10000 20000).reverse
  unless effectNum reordered == effectNum base do throw (IO.userError "paired sum")
  for stage in ["initial","swap","restore","reorder"] do
    if !complete && !(← (dir / s!"F-{stage}.json").pathExists) then continue
    let stats ← read (dir / s!"F-{stage}.json")
    let key := if stage == "swap" then "changed" else if stage == "reorder" then "reordered" else "serial"
    let ref := if stage == "swap" then changed else if stage == "reorder" then reordered else base
    for phase in ["first","warm"] do
      let tag := s!"F-{stage}-{phase}"
      let t ← checkIO tag do times (← stats.getObjVal? phase) (if phase == "first" then 1 else 11)
      let (ok,v,_) ← verify dir tag key ref true
      IO.println s!"{tag} I1={ok} sign={compare v 0 == compare (effectNum ref) 0} ns={t.1}"

def config10 (k : String) (cfg env : Json) : Check Unit := do
  for field in ["input_sha256","model_sha256","hardware","torch","hip"] do
    requireOk ((← cfg.getObjVal? field) == (← env.getObjVal? field)) field
  let policy := if ["A2","A3","D0"].contains k then "B0"
    else if ["A4","A5"].contains k then "B2" else "normal"
  let cache := if ["A1","A3","A5","D0","D1","F","CM"].contains k then k else "shared"
  let mut flags := []
  if policy != "B0" then flags := [("MIOPEN_FIND_MODE",Json.str "NORMAL")]
  if policy == "B2" then flags := ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM",.str "0") :: flags
  requireOk (cfg.getObjValD "policy" == .str policy && cfg.getObjValD "cache" == .str cache &&
    cfg.getObjValD "flags" == Json.mkObj flags && cfg.getObjValD "benchmark" == .bool (policy != "B0")) "settings"

def main (args : List String) : IO Unit := do
  let [mode,path] := args | throw (IO.userError "all|partial DIR")
  let dir : Dir := path
  let j ← read (dir / "status.json")
  let done ← checkIO "done" (fromJson? (j.getObjValD "done") : Check (List String))
  let wanted := ["reference","A0","A1","A2","A3","A4","A5","B","C","D0","D1","E","F"] ++
    (if j.getObjValD "checkpoint" == .str "requested" then ["CM"] else [])
  unless done.contains "reference" && done.eraseDups == done && done.all wanted.contains &&
    (mode == "partial" || (mode == "all" && done.length == wanted.length &&
      j.getObjValD "failed" == .arr #[] && j.getObjValD "skipped" == .arr #[])) do
    throw (IO.userError "REJECT incomplete K10")
  let base ← reference dir "serial"
  let env ← read (dir / "environment.json")
  let mut pool : List (String × Bool × Bool × Bool × List Nat) := []
  for k in wanted.tail do
    let complete := done.contains k
    let cp := dir / s!"{k}-config.json"
    if !complete && !(← cp.pathExists) then continue
    checkIO k (config10 k (← read cp) env)
    if k == "F" then
      checkF dir base complete
      continue
    if complete && (k == "B" || k == "C") then micro dir k true
    if complete && k == "E" then idle9 dir base true
    let key := if k == "CM" then "CM" else "serial"
    let ref ← if key == "CM" then reference dir key else pure base
    for m in methods k do
      let mut xs := []
      let mut ok := true
      for c in [0,1] do
        let tag := s!"{k}-{c}-{m}"
        let rp := dir / s!"{tag}.round.json"
        let ep := dir / s!"{tag}.evidence.json"
        if !complete && (!(← rp.pathExists) || !(← ep.pathExists)) then
          IO.println s!"{tag} missing pair"
          continue
        let row ← read rp
        let ts ← checkIO tag do
          requireOk (row.getObjValD "stem" == .str tag) "stem"
          let _ ← times row 51
          if m == "preheat" then
            let _ ← times (← row.getObjVal? "pre") 1
          else requireOk (row.getObjValD "pre" == .null) "unexpected preheat"
          samples row
        let (valid,v,raw) ← verify dir tag key ref (m == "C4" || m == "C5")
        ok := ok && valid && compare v 0 == compare (effectNum ref) 0
        xs := xs ++ ts
        IO.println s!"{tag} first={ts.head!} first_max={ts.all (· ≤ ts.head!)}"
        if k.startsWith "D" then
          let bins ← checkIO tag (distribution10 raw ref)
          IO.println s!"{tag} abs bins 1e-7/1e-6/1e-5/above={bins}"
        if complete && c == 1 && k != "CM" && !["C4","C5","preheat"].contains m &&
            (!k.startsWith "A" || m == "linear") then
          for i in [:if k == "E" then 3 else 1] do
            let name := s!"{k}-{m}-{i}"
            probe dir name raw true
            let g ← read (dir / s!"{name}.groups.json")
            let n ← expected10 dir m
            let calls := ((g.getObjValD "groups").getObjValD "custom").getObjValD "calls"
            IO.println s!"{name} custom={calls}/{n} exact={calls == toJson n}"
            if k == "E" || calls != toJson n then
              let total ← allCustom dir name
              IO.println s!"{name} full trace custom={total} full count matches={total == n}"
      if xs.isEmpty then continue
      if !complete then
        IO.println s!"RECOVERED {k}-{m} n={xs.length} accuracy={ok} <180={xs.length-bad xs 180000000} >=190={bad xs 190000000} excluded"
        continue
      let first ← read (dir / s!"{k}-initial.json")
      let cold ← checkIO m do times (← first.getObjVal? m) 1
      IO.println s!"{k}-{m} first call ns={cold.1}"
      let (a,b) ← summary10 s!"{k}-{m}" xs ok
      if k.startsWith "A" then pool := (m,ok,a,b,xs) :: pool
  for m in methods "A0" do
    let rows := pool.filter (·.1 == m)
    if rows.length != 6 then
      IO.println s!"{m} complete processes={rows.length}/6 no pooled decision"
      continue
    let (a,b) ← summary10 s!"pooled-{m}" (rows.flatMap (·.2.2.2.2)) (rows.all (·.2.1))
    IO.println s!"{m} all processes and pooled required={a && rows.all (·.2.2.1)} stretch={b && rows.all (·.2.2.2.1)}"
  IO.println s!"K10 {mode} records consistent"
