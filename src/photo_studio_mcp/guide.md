# Photo studio guide

For natural-looking edits of event, group and indoor photos. The aim is a picture that looks
like a better camera took it, not one that looks edited.

## Flow

1. **Keep the originals.** This server only creates new files (`name_enhanced.jpg`,
   `name_cropped.jpg`, `name_preview.jpg`, then `-2`, `-3`, ...).
2. **Analyse** with `analyze_photo`. Read the warnings before promising anything.
3. **Edit** with `edit_photo`, or `edit_photos` for a set from the same occasion. Use the same
   settings across a set so it looks consistent.
4. **Look.** View the preview (every result also names its `preview` file), then open the saved
   file and zoom in on faces, hands, text, screens, bright lamps and the edges around people.
   If you cannot see images, say so and ask the user to check.
5. **Retune** one or two settings at a time. Model results are cached, so a rerun is quick.
6. **Show the user** before anything replaces an original or gets shared.

## What the enhancement does

The picture is de-JPEGed, denoised and (below 2400 px on the long side) doubled. Areas such as
walls, people, floor and screens are found, and each is treated differently: white balance and
exposure are measured from walls and ceiling, people and skin get a gentle lift, plain walls
and skin are not crunched with clarity, strong blue furnishings are calmed, and screens and
lettering keep their original pixels. People keep mostly original pixels.

## Settings

Pass as `settings={"name": value}`. Start from the defaults.

| setting | default | range | use it when |
|---|---|---|---|
| wall_target | 0.77 | 0.4 to 0.95 | walls look too dull (up) or washed out (down) |
| max_gain | 1.9 | 1 to 4 | limits how far a dark picture is brightened |
| person_lift | 0.16 | -0.3 to 0.6 | people are too dark or too bright |
| skin_lift | 0.10 | -0.3 to 0.5 | faces specifically |
| ceiling | -0.06 | -0.5 to 0.3 | ceiling draws the eye |
| floor | -0.08 | -0.5 to 0.3 | floor draws the eye |
| wb | 0.9 | 0 to 1 | lower it to keep a warm evening mood |
| chair_sat | 0.80 | 0 to 1.5 | blue chairs or tables shout |
| floor_sat | 0.82 | 0 to 1.5 | blue carpet shouts |
| vibrance | 0.14 | -0.5 to 0.6 | colours look flat or too rich |
| clarity | 0.28 | 0 to 1 | fabric and objects look flat or gritty |
| sharpen | 0.55 | 0 to 2 | lower it if you see halos or grain |
| contrast | 0.38 | -0.5 to 1 | flat or harsh tones |
| vignette | 0.10 | 0 to 0.6 | corner darkening |
| warmth | 0.010 | -0.05 to 0.05 | warmer or cooler highlights |

## Faces

Each face at least 16 px high is super-resolved (not generatively restored) and blended into
the picture. A face recogniser compares the result with the original; the strongest blend that
still reads as the same person is used, and if none does the face is left as it was. The report
lists height, blend weight and similarity for each face. Faces under 40 px are sharpened
progressively less, because they hold too little detail and would look waxy. Faces over 400 px high are left alone.

**Do not invent faces.** Never follow up with GFPGAN, CodeFormer, a generative "enhance" or an
image model that redraws people: they produce a plausible stranger. A slightly soft real face
is better than a sharp wrong one. The recogniser score is a safety net, not proof: look.

## Text and screens

Leave on-screen text, slides, posters and signs as they are. Never retype, redraw or
"clean up" lettering. After editing, check that it reads exactly as in the original.

## Crop rules

- Every detected face stays inside, with about half a face height of room.
- A lit screen is never cut further than the camera already cut it.
- At least 45% of the picture is kept.
- Preferences: eyes near the upper third, the main person near a third line (groups centred),
  modest headroom, less bare ceiling and floor, no edges slicing through people.
- A small roll (0.4 to 4 degrees) is straightened when the straight lines agree on it.
- If nothing is clearly better, the full frame is kept.

The rules only know about faces and broad areas. Check that the crop did not remove something
that matters to the user: an object being handed over, a banner, a hand gesture. If it did, use
`enhance_photo`, or `edit_photo` with `crop=false` or another aspect.

## Limits

- Detail that the camera or a messaging app threw away cannot come back. Faces under about
  40 px will not become truly sharp; ask for the original file.
- Motion blur and missed focus are not repaired.
- Faces that the detector misses (turned away, heavily covered) are not protected by the crop
  rules.
- Blown highlights stay blown.
- Output is JPEG; camera metadata is not copied.
