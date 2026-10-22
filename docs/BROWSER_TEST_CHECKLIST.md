# Manual browser test checklist

**Status: not yet executed.** Browser automation was unavailable in Phase 9/10 (the Claude-in-Chrome extension reported
"not connected" and `list_connected_browsers` returned no browsers), so the UI has been type-checked, linted, unit-tested
(13 vitest tests of SSE parsing, reducers and chart maths) and built, but **never inspected in a browser**. Do not describe the
UI as validated until this list has been completed and the table at the bottom filled in.

Setup: `scripts\dev.ps1` then open **http://localhost:5173** (use `localhost`; Vite binds the IPv6 loopback, so
`http://127.0.0.1:5173` does not answer). Open DevTools (F12) and keep **Console** and **Network** visible throughout. Test in Chrome
or Edge at 1440 px wide first, then at 1280 px and 1024 px (the layout targets 1280 px and up).
Ollama running (`ollama serve`) for the full path; repeat the first workflow once with Ollama stopped.

## A. Analyse page
1. Header shows backend **online**; LLM badge matches Ollama state (stop Ollama and reload: badge must say offline, no crash).
2. Sample gallery: only **Harbour** is selectable; the other six slots are greyed out with a hint. Click Harbour.
3. Map shows the harbour image upright, zoomable, no tile seams. Suggested questions appear.
4. Ask "How many ships are in the harbour?". Expected: plan appears in the trace, tool row goes running -> ok, answer streams token by token,
   boxes appear on the map, badge "every number came from a tool". First answer can take about a minute (cold models).
5. Click a box: popup shows class, confidence, size. Count of boxes on the map equals the number in the answer.
6. Layers panel: toggle the boxes off/on, change opacity, legend entry matches. Boxes must sit on the ships (zoom to a corner and check alignment).
7. Trace panel: router (llm/fallback and why), model name, version, **pretrained** badge, latency bars, limitations, raw metrics.
8. **Stop** button during an answer: stream ends cleanly, UI is usable, no console error.
9. Ask a question with no answer ("What is the weather tomorrow?"): friendly "cannot be answered" message, no tools run.
10. Upload: drag a valid PNG/JPG; progress/feedback shown. Upload a `.txt`, a corrupt `.tif`, and a file above the size limit: each shows a clear error toast/message and no stack trace or file path.
11. Georeferenced image: upload a GeoTIFF (for example one fetched in the Live tab). It should appear on a real map with OpenStreetMap tiles (internet needed for tiles only). A rotated GeoTIFF must show in image coordinates.
12. Before-image slot: add a second image, ask "What changed?", check the swipe slider moves between the two.
13. Kill the backend mid-answer: UI shows an error state, not an infinite spinner.

## B. History
1. Previous conversations listed newest first with image name and turn count. Reopen one: question, answer, boxes and trace come back.
2. **PDF report**: downloads, opens, shows question, answer, evidence image with boxes, tool table. Check it is not blank and not cropped.
3. Delete a conversation: it disappears and the image remains available.
4. Empty state (fresh database): friendly empty message.

## C. Model status
1. Table lists YOLO, Florence-2, SegFormer, change net, flood net with device and **pretrained** weights column; LLM row matches Ollama.
2. The page loads in about a second. **Load all models now**: spinner/progress, then loaded = yes; memory stays within the laptop budget (watch Task Manager).

## D. Evaluation
1. Charts for router accuracy and latency render from `evaluation/results/`. The new file `pipeline_reliability.json` appears or is at least ignored without error.
2. With `evaluation/results/` empty: friendly empty state with the commands to run.

## E. About
1. Architecture diagram renders; the "Project" section has no placeholder brackets. Add team/guide names if required by your institution.

## F. Live (internet required)
1. Offline (disable network): any search shows the "probably offline" message; the rest of the app keeps working.
2. Online: choose Sentinel-2, **Draw box on map** (about 2 x 2 km), set dates, cloud slider. **List scenes**: thumbnails and dates appear.
3. **Latest image**: downloads (about 20 s first time), shows the image; repeating is instant (cache). **Analyse this image** opens it in Analyse.
4. A box larger than 20 x 20 km shows the "too large" message.
5. **Compare latest with this date** runs change detection and opens a before/after view.
6. Sentinel-1: fetch, then ask "Which areas are flooded?".

## G. Watch areas
1. **Watch this area** creates an entry with status and no baseline; **Check now** sets the baseline; header badge shows alerts only when a rule fired.
2. Pause, reset baseline, delete work; alerts can be dismissed.
3. Leave the app open past the next 30-minute poll and confirm the log shows a scheduler pass (the 24 h behaviour itself is only unit-tested).

## H. Responsive and accessibility
1. At 1280 and 1024 px panels do not overlap and nothing is cut off; below 1024 px record what breaks (not a stated target).
2. Tab through the page: focus ring is visible; buttons have text or labels.
3. Dark/light theme tokens: no unreadable text.

## Result log (fill in)

| Page / step | Date | Pass / fail | Console errors | Failed network requests | Notes |
|---|---|---|---|---|---|
| A. Analyse | | | | | |
| B. History | | | | | |
| C. Model status | | | | | |
| D. Evaluation | | | | | |
| E. About | | | | | |
| F. Live | | | | | |
| G. Watch | | | | | |
| H. Responsive | | | | | |
