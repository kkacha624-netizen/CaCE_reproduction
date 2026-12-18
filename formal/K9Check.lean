import RoundChecks
import K9
open Lean Replay Verify K9

def samples (j : Json) : Check (List Nat) := do
  return (← (← (← j.getObjVal? "samples").getArr?).mapM Json.getNat?).toList

def report9 (label : String) (xs : List Nat) (valid : Bool) : IO Bool := do
  let a := xs.toArray.qsort (· < ·)
  let n := a.size
  if n == 0 then throw (IO.userError "empty")
  let q := fun p => a[K4.rankIndex n p]!
  let good := valid && goal (q 50) (q 95) (q 99) (misses xs) n
  IO.println s!"{label} n={n} p50/95/99/max ns={q 50}/{q 95}/{q 99}/{q 100} >=190ms={misses xs} accuracy={valid} goal={good}"
  return good

def micro (dir : Dir) (label : String) : IO Unit := do
  let j ← read (dir / s!"{label}-search.json")
  let layers := if label == "B" then [0,1] else List.range' 19 33
  for i in layers do
    let key := toString i
    let obj := j.getObjValD key
    let options := if label == "B" then ["base","linear64","linear128","wide","tile","inside"]
      else if i == 19 || i == 35 then ["base","fold"] else ["base","fold","post","custom"]
    let best ← checkIO key do
      let mut best := ""
      let mut cost := 0
      for m in options do
        let row ← obj.getObjVal? m
        let mut score := 0
        let mut ok := true
        for n in ["4096","3616"] do
          let r ← row.getObjVal? n
          let t ← times r 11
          let err ← number r "error"
          requireOk (err ≥ 0) "error"
          ok := ok && err ≤ 10^95
          score := score + (if n == "4096" then 4 else 1)*t.1
        if ok && (best == "" || score < cost) then
          best := m
          cost := score
      requireOk (best != "" && obj.getObjValD "winner" == .str best) "winner"
      return best
    IO.println s!"{label} layer={i} winner={best}"

def idle9 (dir : Dir) (ref : Matrix) : IO Unit := do
  let blocks ← read (dir / "E-blocks.json")
  for i in [3:52] do
    let mut total := 0
    for n in [4096,3616] do
      let t ← checkIO "E block" do times (← blocks.getObjVal? s!"{i}-{n}") 11
      total := total + t.1 * (if n == 4096 then 4 else 1)
    IO.println s!"E isolated block={i} weighted_ns={total}"
  let rows ← checkIO "idle" (← read (dir / "E-idle.json")).getArr?
  unless rows.size == 18 do throw (IO.userError "idle count")
  let mut i := 0
  for rep in [0,1,2] do
    for delay in [0,50,500] do
      for warm in [0,1] do
        let tag := s!"idle-{rep}-{delay}-{warm}"
        let row := rows[i]!
        i := i+1
        let ts ← checkIO tag do
          requireOk (row.getObjValD "tag" == .str tag) "idle order"
          let _ ← times row 5
          samples row
        let (ok,_,_) ← verify dir tag "serial" ref
        IO.println s!"{tag} I1={ok} first={ts.head!} rest={ts.tail}"

def expectedCalls (dir : Dir) (m : String) : IO Nat := do
  if m == "post" then return 160+31*5
  if m == "custom" then return 160+31*15
  if m != "mixed" then return 160
  let j ← read (dir / "C-search.json")
  let mut n := 160
  for i in [19:52] do
    let w := (j.getObjValD (toString i)).getObjValD "winner"
    n := n + (if w == .str "custom" then 15 else if w == .str "post" then 5 else 0)
  return n

def layers9 (dir : Dir) (label : String) : IO Unit := do
  for i in [2,16,17,18,19] do
    for shape in ["full","tail","pad"] do
      let key := s!"{label}-{i}-{shape}"
      let trace ← read (dir / s!"{key}.trace.json")
      let row ← read (dir / s!"{key}.json")
      if shape == "pad" then
        let tail ← read (dir / s!"{label}-{i}-tail.json")
        unless row.getObjValD "input_sha256" == tail.getObjValD "input_sha256" do
          throw (IO.userError "tail mismatch")
      checkIO key do
        requireOk (row.getObjValD "same" == .bool true) "profile output changed"
        let expected := s!"{35+i/2}.path.{i%2*3}"
        requireOk (row.getObjValD "layer" == .str expected) "layer index"
        let report ← Profile.aggregate trace true
        Profile.compareReport report (← row.getObjVal? "metrics")
        for m in ["fp32","bf16"] do
          let _ ← times (← row.getObjVal? m) 11
        let e ← number row "error"
        requireOk (e ≥ 0) "error"
        let a ← (← row.getObjVal? "reference").getArr?
        let b ← (← row.getObjVal? "out").getArr?
        requireOk (a.size == 64 && b.size == 64) "activation sample"
        for x in a, y in b do
          let some v := K7.decode64 (← x.getNat?) | throw "activation"
          let some w := K7.decode64 (← y.getNat?) | throw "activation"
          requireOk ((v-w).natAbs*10^100 ≤ (e+10^88)*2^1074) "sample max"

def methods9 (k : String) :=
  if k.startsWith "A" then ["both","C4","C5"]
  else if k == "B" then ["both","tuned"]
  else if k == "C" then ["both","fold","post","custom","mixed"]
  else if k.startsWith "D" then ["both","pick6"]
  else if k == "E" then ["F3","both"]
  else ["fp32","C4","C5"]

set_option exponentiation.threshold 2048 in
def main (args : List String) : IO Unit := do
  let [mode,path] := args | throw (IO.userError "all|partial DIR")
  let dir : Dir := path
  let j ← read (dir / "status.json")
  let done ← checkIO "done" (fromJson? (j.getObjValD "done") : Check (List String))
  let wanted := ["reference","A0","A1","A2","A3","A4","A5","B","C","D0","D1","D2","E","F"] ++
    (if j.getObjValD "checkpoint" == .str "requested" then ["CM"] else [])
  unless done.contains "reference" && done.eraseDups == done && done.all wanted.contains &&
    (mode == "partial" || (mode == "all" && done.length == wanted.length &&
      j.getObjValD "failed" == .arr #[] && j.getObjValD "skipped" == .arr #[])) do
    throw (IO.userError "REJECT incomplete K9")
  let base ← reference dir "serial"
  let env ← read (dir / "environment.json")
  let mut pool : List (String × Bool × Bool × List Nat) := []
  let mut hashes : List Json := []
  for k in done do
    if k == "reference" then continue
    let cfg ← read (dir / s!"{k}-config.json")
    checkIO k do
      for field in ["input_sha256","model_sha256","hardware","torch","hip"] do
        requireOk ((← cfg.getObjVal? field) == (← env.getObjVal? field)) field
      let policy := if ["A2","A3"].contains k then "B0" else if ["A4","A5"].contains k then "B2"
        else if k.startsWith "D" then k else "normal"
      requireOk (cfg.getObjValD "policy" == .str policy) "policy"
      let cache := if ["A0","A2","A4","F","E","B","C"].contains k then "shared" else k
      let mut flags := []
      if policy != "B0" && policy != "D0" then flags := [("MIOPEN_FIND_MODE",Json.str "NORMAL")]
      if policy == "B2" then flags := ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM",.str "0") :: flags
      if k == "D1" || k == "D2" then
        flags := ("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS",.str (if k == "D1" then "1" else "0")) :: flags
      requireOk (cfg.getObjValD "cache" == .str cache && cfg.getObjValD "flags" == Json.mkObj flags &&
        cfg.getObjValD "benchmark" == .bool (policy != "B0" && policy != "D0")) "settings"
    if k == "E" then idle9 dir base
    if k == "B" || k == "C" then micro dir k
    if k.startsWith "D" then
      layers9 dir k
      let mut current := []
      for i in [2,16,17,18,19] do
        for shape in ["full","tail"] do
          let row ← read (dir / s!"{k}-{i}-{shape}.json")
          current := (← checkIO k (row.getObjVal? "input_sha256")) :: current
      unless hashes.isEmpty || current == hashes do throw (IO.userError "activation mismatch")
      hashes := current
    if k == "F" then
      let changed ← reference dir "changed"
      unless changed != base do throw (IO.userError "unchanged reference")
      for stage in ["initial","swap","restore"] do
        let stats ← read (dir / s!"F-{stage}.json")
        for phase in ["first","warm"] do
          let tag := s!"F-{stage}-{phase}"
          let t ← checkIO tag do times (← stats.getObjVal? phase) (if phase == "first" then 1 else 11)
          let (ok,_,_) ← verify dir tag (if stage == "swap" then "changed" else "serial")
            (if stage == "swap" then changed else base) true
          IO.println s!"{tag} I1={ok} ns={t.1}"
      continue
    let key := if k == "CM" then "CM" else "serial"
    let ref ← if key == "CM" then reference dir key else pure base
    let initial ← read (dir / s!"{k}-initial.json")
    let mut control := 0
    for m in methods9 k do
      let first ← checkIO m do times (← initial.getObjVal? m) 1
      let mut xs := []
      let mut valid := true
      for cycle in [0,1] do
        let tag := s!"{k}-{cycle}-{m}"
        let row ← read (dir / s!"{tag}.round.json")
        let _ ← checkIO tag (times row 51)
        let ts ← checkIO tag (samples row)
        let (ok,v,raw) ← verify dir tag key ref (m == "C4" || m == "C5")
        valid := valid && ok && compare v 0 == compare (effectNum ref) 0
        IO.println s!"{tag} first={ts.head!} rest_p50={(ts.tail.toArray.qsort (· < ·))[24]!} first_max={ts.all (· ≤ ts.head!)}"
        xs := xs ++ ts
        if cycle == 1 && k != "CM" && m != "C4" && m != "C5" then
          probe dir s!"{k}-{m}" raw true
          let g ← read (dir / s!"{k}-{m}.groups.json")
          let calls := ((g.getObjValD "groups").getObjValD "custom").getObjValD "calls"
          let expected ← expectedCalls dir m
          IO.println s!"{k}-{m} custom calls={calls} expected={expected} exact={calls == toJson expected}"
      let p := (xs.toArray.qsort (· < ·))[50]!
      if control == 0 then control := p
      IO.println s!"{k}-{m} startup={first.1} delta_ns={(control:Int)-p} speedup={control}/{p} under180={valid && p < 180000000}"
      let good ← report9 s!"{k}-{m}" xs valid
      if k.startsWith "A" then pool := (m,good,valid,xs) :: pool
  for m in ["both","C4","C5"] do
    let rows := pool.filter (·.1 == m)
    if rows.length == 6 then
      let good ← report9 s!"all-{m}" (rows.flatMap (·.2.2.2)) (rows.all (·.2.2.1))
      IO.println s!"{m} all processes and pooled pass={good && rows.all (·.2.1)}"
  IO.println s!"K9 {mode} records consistent"
