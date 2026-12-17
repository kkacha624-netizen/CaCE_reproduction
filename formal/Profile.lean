import Checks
open Lean Verify
namespace Profile

-- Times are exact decimal microseconds scaled by 10^100 until final output.
structure Event where
  name : String
  start : Int
  dur : Int
  stream : Nat

def ms (t : Int) := Json.num ⟨(t + 10^93*5) / 10^94, 9⟩

def aggregate (trace : Json) (isolated : Bool) : Check Json := do
  let events ← (← trace.getObjVal? "traceEvents").getArr?
  let mut cpu : Std.HashMap String Event := {}
  let mut regions := #[]
  let mut allK := #[]
  let mut conv := 0
  let mut sizes : List Nat := []
  for j in events do
    let cat := j.getObjValD "cat"
    if cat == .str "cpu_op" && j.getObjValD "name" == .str "aten::conv2d" then
      conv := conv + 1
      let dims := (j.getObjValD "args").getObjValD "Input Dims"
      let dim := dims.getArrVal? 0 >>= (fun a => a.getArrVal? 0) >>= Json.getNat?
      if let .ok n := dim then
        if !sizes.contains n then sizes := n :: sizes
    if cat != .str "kernel" && cat != .str "user_annotation" &&
        cat != .str "gpu_user_annotation" then continue
    let name ← (← j.getObjVal? "name").getStr?
    let ts ← number j "ts"
    let dur ← number j "dur"
    requireOk (dur ≥ 0) "negative duration"
    if cat == .str "kernel" then
      let stream ← countOf (← j.getObjVal? "args") "stream"
      allK := allK.push (Event.mk name ts dur stream)
    else if cat == .str "user_annotation" then
      cpu := cpu.insert name ⟨name,ts,dur,0⟩
    else if name == "predict" then
      regions := regions.push (Event.mk name ts dur 0)
  let mut status := "isolated"
  let mut ks := allK
  let mut predict := Json.null
  if !isolated then
    let host := cpu["predict"]?
    let some p := host.orElse (fun _ => if regions.size == 1 then regions[0]? else none)
      | throw "missing or ambiguous predict"
    let last := if host.isSome then (cpu["sync"]?).getD p else p
    let stop := last.start + last.dur
    requireOk (stop ≥ p.start) "invalid window"
    status := if host.isSome then "host_window" else "gpu_region"
    predict := ms (stop-p.start)
    ks := allK.filter fun k => p.start ≤ k.start && k.start < stop
  let mut fields := [("conv_calls", toJson conv), ("conv_sizes", toJson (sizes.mergeSort)),
                     ("predict_ms", predict)]
  for key in ["transfer","predict","sync","readback","contrast"] do
    if let some e := cpu[key]? then fields := ("cpu_" ++ key ++ "_ms", ms e.dur) :: fields
  let ordered := ks.qsort (fun a b => a.start < b.start)
  let some head := ordered[0]? | return Json.mkObj ([
      ("gpu_status", .str "missing"), ("kernels", .null), ("predict_ms", .null)] ++
      fields.filter (fun f => f.1 != "predict_ms"))
  let mut stop := head.start
  let mut busy := 0
  let mut gaps := 0
  let mut longest := 0
  let mut streams : List Nat := []
  let mut groups : Std.HashMap String (Nat × Int) := {}
  for k in ordered do
    let right := k.start + k.dur
    let gap := idle stop k.start
    gaps := gaps + gap
    longest := max longest gap
    busy := busy + extra stop k.start right
    stop := max stop right
    if !streams.contains k.stream then streams := k.stream :: streams
    let (count, t) := groups.getD k.name (0,0)
    groups := groups.insert k.name (count+1,t+k.dur)
  requireOk (busy + gaps == stop - head.start) "span"
  let breakdown := Json.mkObj (groups.toList.map fun (name,n,t) =>
    (name, Json.mkObj [("calls",toJson n), ("ms",ms t)]))
  for (key, pattern) in [("kernels",""),("AsmConv","AsmConv"),("BatchNorm","MIOpenBatchNorm")] do
    let group := ordered.filter fun k => pattern.isEmpty || (k.name.splitOn pattern).length > 1
    fields := (key, toJson group.size) ::
      (key ++ "_ms", ms (group.foldl (fun t k => t+k.dur) 0)) :: fields
  return Json.mkObj ([("gpu_status", .str status), ("streams", toJson streams.length),
    ("busy_ms",ms busy), ("gaps_ms",ms gaps), ("longest_gap_ms",ms longest),
    ("kernel_breakdown",breakdown)] ++ fields)

def closeMs (a b : Json) (key : String) (tol : Nat) : Check Unit := do
  let x ← decimal a
  let y ← decimal b
  requireOk (y ≥ 0 && (x-y).natAbs ≤ tol) key

def items (j : Json) : Check (List (String × Json)) := do
  return (← j.getObj?).fold (fun xs k v => (k,v) :: xs) []

def compareReport (computed reported : Json) : Check Unit := do
  let count := (countOf computed "kernels").toOption.getD 0
  for (key,value) in (← items computed) do
    let actual ← reported.getObjVal? key
    if key == "kernel_breakdown" then
      let expected ← items value
      requireOk (expected.length == (← items actual).length) key
      for (name,row) in expected do
        let stored ← actual.getObjVal? name
        requireOk ((← countOf row "calls") == (← countOf stored "calls")) name
        closeMs (← row.getObjVal? "ms") (← stored.getObjVal? "ms") name (10^92)
    else if key.endsWith "_ms" && value != .null then
      -- Legacy binary64 ts+dur loses up to a few ns per event on long-running hosts.
      let tol := if ["busy_ms","gaps_ms"].contains key then (count+1)*2*10^94
                 else if ["longest_gap_ms","predict_ms"].contains key then 4*10^94 else 10^92
      closeMs value actual key tol
    else requireOk (actual == value) key

def pipeline (j : Json) : Check Json := do
  let times ← (← (← j.getObjVal? "event_ms").getArr?).mapM decimal
  let runs ← (← j.getObjVal? "pipeline_s").getArr?
  requireOk (times.size == 5 && times.all (· > 0) && runs.size == 15) "sample counts"
  let keys := ["transfer","predict","readback","contrast"]
  for run in runs do
    let parts ← keys.mapM (number run)
    requireOk (parts.all (· ≥ 0)) "negative stage"
    near parts.sum (← number run "total") "pipeline total"
  let mut fields := [("event_ms", ms (1000 * (times.qsort (· < ·))[2]!))]
  for key in keys ++ ["total"] do
    let samples ← runs.mapM (fun r => number r key)
    fields := (key ++ "_ms", ms (1000000 * (samples.qsort (· < ·))[7]!)) :: fields
  return Json.mkObj fields

end Profile
