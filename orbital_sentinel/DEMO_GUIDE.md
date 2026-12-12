# Demo guide for the jury

## Before the day

1. Run `run_demo.bat` once with internet so packages install. Check the self-check shows READY.
2. Print `tools/rack_mat_A4.png` at 100 percent. Tape it flat. Keep all four black markers in view.
3. Use a webcam on a stand looking down at the mat. Good, even light. Avoid strong shadows over the markers.
4. Rehearse the full 5 step sequence at least five times with the real props. Keep the recording from the best run (`output/session_*.mp4`) as a fallback.

## Props (stand-ins for BAS tools)

| BAS tool | Use this | Detected as (COCO) | Alternatives |
|---|---|---|---|
| sample vial | water bottle | bottle | vase |
| sample container | mug or small bowl | cup | bowl |
| pipette | spoon or scissors | spoon, scissors | knife, toothbrush |
| sensor probe | TV remote or phone | remote, cell phone | mouse |

Pick props that are clearly visible and not held in a tight fist. Keep the tool visible between the thumb and fingers.

## Five minute script

1. (30 s) State the problem and that everything runs offline on one CPU.
2. (30 s) Show the mat and the GUI. Point to the Next Step card and the status chips.
3. (90 s) Do the protocol correctly. Each step turns green after about one second of holding the correct tool in its zone, and the voice announces the next step.
4. (60 s) Restart with Reset sequence. Deliberately do step 4 first. The system flags "out of sequence" by voice and in the log, and does not advance.
5. (30 s) Show a wrong tool in a zone. It flags "wrong tool".
6. (30 s) Click Export report and open the HTML. Show auto versus manual counts.
7. (60 s) Open the base station window (second laptop, or the Open base station view button). Untick Link up, complete a step, tick it again: the queued result arrives. Point at the bytes counters: results are a few kilobytes, a low-profile video of the same session is far larger.
8. (30 s) Toggle Motion heat and drag the 3D rack view to rotate it.
9. (30 s) Optional: the low-bandwidth video stream (`--stream-profile low`).

## If something goes wrong

* Hand or tool not detected: raise light, move the prop into the open, hold it still for one second.
* Markers not locked (chip says "not seen"): the system still works in camera space, but zones assume the mat is in view. Re-seat the mat.
* No audio: the alert still appears in the log with a text fallback. Check the self-check Voice line.
* Camera fails: `python main.py --video output/session_best.mp4` replays your recorded run through the same GUI and decision code. Say plainly that it is a replay.
* Last resort: the Confirm step (manual) button. Say it is an operator override, it is logged as manual.

## Likely questions and honest answers

* **What is the accuracy?** We have not measured it and do not claim one. It needs an annotated BAS dataset, which is the next phase. What we verified: the decision logic with 85 automated tests, the detector on real images, and the full pipeline on scripted hands and replayed video. Rehearse live with your own props before presenting.
* **Why are tools everyday props?** The model is pretrained COCO. The protocol maps classes to BAS tools, so a fine-tuned model replaces the mapping without code changes.
* **Does it need the internet?** No. Models are bundled. The first install of packages needs internet once.
* **Why not 3D pose relative to the rack?** Four ArUco markers give a 2D rack frame today. 3D needs training data we do not have yet.
* **Why is the link settings panel called simulated?** Because delay and bandwidth are values we choose. No official figure for the real station link is published, so we do not claim one.
* **Does the heat map show temperature or microbes?** No. It shows movement. A normal camera cannot measure heat. Microbial detection needs a dedicated biological sensor, which is future work.
* **Is the 3D view real 3D tracking?** No. It is a 3D drawing of the 2D position found with the four markers.
* **Where is the data?** On the device only, in `output/`. No keys, no accounts, no network calls.
