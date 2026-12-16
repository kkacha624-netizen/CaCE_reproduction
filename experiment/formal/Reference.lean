import CaCE

def rows (s : Nat) : List String → Option (List CaCE.Row)
  | [] => some []
  | a :: b :: rest => do
    let x ← a.toNat?
    let y ← b.toNat?
    guard (x ≤ s && y ≤ s)
    return (Int.ofNat x, Int.ofNat y) :: (← rows s rest)
  | _ => none

def main (args : List String) : IO Unit := do
  let scale :: data := args | throw (IO.userError "missing scale")
  let some s := scale.toNat? | throw (IO.userError "bad scale")
  let some xs := rows s data | throw (IO.userError "bad pairs")
  if s == 0 || xs.isEmpty then throw (IO.userError "zero denominator")
  IO.println s!"{CaCE.total xs}/{xs.length * s}"
