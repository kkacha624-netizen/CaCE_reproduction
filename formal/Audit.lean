import Replay
import Profile

open Lean Replay

def main (args : List String) : IO Unit := do
  match args with
  | ["history", dir] => verifyHistory dir true
  | ["decisions", dir] => verifyHistory dir false
  | "pipeline" :: paths => do
    if paths.isEmpty then throw (IO.userError "missing profile files")
    for path in paths do
      let stats ← checkIO path (Profile.pipeline (← read path))
      let file : System.FilePath := path
      let name := file.fileName.getD ""
      if name.startsWith "profile-4096-" then
        let companion := file.withFileName ((name.drop 13).dropRight 5 ++ "-profile.json")
        if ← companion.pathExists then
          checkIO path (Profile.compareReport stats (← read companion))
      IO.println stats.compress
  | mode :: paths => do
    unless ["profile","aggregate"].contains mode && !paths.isEmpty do
      throw (IO.userError "expected profile/aggregate TRACE... or history/decisions DIR")
    for path in paths do
      let isolated := path.endsWith ".isolated.json"
      let result ← checkIO path (Profile.aggregate (← read path) isolated)
      if mode == "aggregate" then
        IO.println result.compress
      else
        let ending := if isolated then ".isolated.json" else ".trace.json"
        unless path.endsWith ending do throw (IO.userError "REJECT trace suffix")
        let summary ← read (path.dropRight ending.length ++ ".json")
        let field := if isolated then "isolated" else "trace"
        checkIO path (Profile.compareReport result (summary.getObjValD field))
        IO.println s!"{path}: {result.getObjValD "gpu_status"} kernels={result.getObjValD "kernels"} busy_ms={result.getObjValD "busy_ms"}"
  | _ => throw (IO.userError "missing arguments")
