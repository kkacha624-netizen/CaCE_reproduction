import Checks
open Lean Verify

def main (args : List String) : IO Unit := do
  let brief := args.head? == some "summary"
  let m1 := args.head? == some "metrics"
  let paths := if brief || m1 then args.drop 1 else args
  if paths.isEmpty then throw (IO.userError "expected result paths")
  for path in paths do
    let data ← IO.FS.readFile path
    let check : Check String := do
      let j ← Json.parse data
      if m1 then return ← metrics j
      if brief then
        summary j
        return "SUMMARY ONLY"
      verifyFile j
    match check with
    | .ok msg => IO.println s!"{path}: {msg}"
    | .error reason => throw (IO.userError s!"REJECT {path}: {reason}")
